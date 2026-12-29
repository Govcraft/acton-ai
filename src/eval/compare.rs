//! One run against an earlier one, case by case.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::chance;
use super::error::{EvalError, EvalErrorKind, EvalFile};
use super::results::{
    rate, read_layout, AnsweredTrials, CaseResult, DatasetInfo, EvalResults, TrialError,
    TrialOutcome, TrialResult,
};
use super::stats::{mean, standard_error, TOLERANCE};
use crate::record::AnsweredBy;

/// The z value for a two-sided 95% interval.
const Z_95: f64 = 1.96;

/// An earlier run, as far as a comparison looks at it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[non_exhaustive]
pub struct Baseline {
    /// What the run is called in a [`Comparison`]: its results file.
    #[serde(skip)]
    pub name: String,
    /// The dataset it ran.
    pub dataset: DatasetInfo,
    /// The cases it ran.
    pub cases: Vec<BaselineCase>,
    /// Who answered in the place of the model it was addressed to, as
    /// [`EvalResults::stand_ins`] has it.
    #[serde(skip)]
    pub stand_ins: Vec<AnsweredTrials>,
}

/// One case of an earlier run.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[non_exhaustive]
pub struct BaselineCase {
    /// The case's ID in its dataset.
    pub id: String,
    /// How often it passed, from 0 to 1.
    pub pass_rate: f64,
    /// Whether each of its trials passed, in the order they were numbered.
    /// Empty when the file does not say.
    #[serde(skip)]
    pub trials_passed: Vec<bool>,
    /// Whether each of them says nothing about its answer: the provider
    /// failed, say, or the grader could not judge.
    #[serde(skip)]
    pub trials_excused: Vec<bool>,
}

impl BaselineCase {
    /// How many of its judged trials passed, from 0 to 1. `None` when none
    /// was judged. A file that lists no trials doesn't say which were not.
    fn judged_rate(&self) -> Option<f64> {
        if self.trials_passed.is_empty() || !self.trials_excused.contains(&true) {
            return Some(self.pass_rate);
        }
        let trials = self.trials_passed.iter().zip(&self.trials_excused);
        let judged = trials.filter(|(_, excused)| !**excused);
        let (right, judged) = judged.fold((0, 0), |(right, judged), (passed, _)| {
            (right + usize::from(*passed), judged + 1)
        });
        (judged > 0).then(|| rate(right, judged))
    }
}

impl Baseline {
    /// Reads the `results.json` of an earlier run. Only what a comparison
    /// needs has to be in it.
    ///
    /// This reads the file on the calling thread. In an actor or a task,
    /// call it through `tokio::task::spawn_blocking`.
    ///
    /// # Errors
    ///
    /// When the file cannot be read, holds no results, has another layout
    /// than this version reads, or is of a run that was
    /// [interrupted](EvalErrorKind::Interrupted) or
    /// [reached a spending cap](EvalErrorKind::ReachedACap).
    pub fn read(path: &Path) -> Result<Self, EvalError> {
        #[derive(Deserialize)]
        struct Saved {
            #[serde(default)]
            interrupted: bool,
            #[serde(default)]
            provider: serde_json::Value,
            dataset: DatasetInfo,
            cases: Vec<SavedCase>,
        }
        #[derive(Deserialize)]
        struct SavedCase {
            #[serde(flatten)]
            case: BaselineCase,
            #[serde(default)]
            trials: Vec<SavedTrial>,
        }
        #[derive(Deserialize)]
        struct SavedTrial {
            #[serde(default)]
            trial: usize,
            #[serde(default)]
            passed: Option<bool>,
            #[serde(default)]
            error: Option<TrialError>,
            #[serde(default)]
            answered_by: Vec<AnsweredBy>,
        }

        let saved: Saved = read_layout(EvalFile::Baseline, path)?;
        let refused = |kind| Err(EvalError::new(EvalFile::Baseline, path, kind));
        if saved.interrupted {
            return refused(EvalErrorKind::Interrupted);
        }
        let mut errors = saved
            .cases
            .iter()
            .flat_map(|case| &case.trials)
            .filter_map(|trial| trial.error.as_ref());
        if errors.any(TrialError::is_of_a_cap) {
            return refused(EvalErrorKind::ReachedACap);
        }
        let trials = saved.cases.iter().flat_map(|case| &case.trials);
        let answered = AnsweredTrials::count(trials.map(|it| it.answered_by.as_slice()));
        Ok(Self {
            name: path.display().to_string(),
            stand_ins: AnsweredTrials::of_others(&answered, &saved.provider),
            dataset: saved.dataset,
            cases: saved
                .cases
                .into_iter()
                .map(|mut saved| {
                    saved.trials.sort_by_key(|trial| trial.trial);
                    let passed: Option<_> = saved.trials.iter().map(|trial| trial.passed).collect();
                    BaselineCase {
                        trials_passed: passed.unwrap_or_default(),
                        trials_excused: saved
                            .trials
                            .iter()
                            .map(|trial| {
                                let error = trial.error.as_ref();
                                trial.passed != Some(true)
                                    && error.is_some_and(TrialError::says_nothing)
                            })
                            .collect(),
                        ..saved.case
                    }
                })
                .collect(),
        })
    }

    /// `results` as what a later run is compared with, under `name`. `None`
    /// when they are of a run that was
    /// [interrupted](EvalResults::interrupted) or that
    /// [reached a spending cap](EvalErrorKind::ReachedACap), which is no
    /// measure for another.
    #[must_use]
    pub fn of(name: impl Into<String>, results: &EvalResults) -> Option<Self> {
        let mut trials = results.cases.iter().flat_map(|case| &case.trials);
        let at_a_cap =
            trials.any(|trial| trial.error.as_ref().is_some_and(TrialError::is_of_a_cap));
        (!results.interrupted && !at_a_cap).then(|| Self {
            name: name.into(),
            stand_ins: results.stand_ins(),
            dataset: results.dataset.clone(),
            cases: results
                .cases
                .iter()
                .map(|case| BaselineCase {
                    id: case.id.clone(),
                    pass_rate: case.pass_rate,
                    trials_passed: case.trials.iter().map(|trial| trial.passed).collect(),
                    trials_excused: case
                        .trials
                        .iter()
                        .map(|trial| trial.outcome() == TrialOutcome::NotJudged)
                        .collect(),
                })
                .collect(),
        })
    }

    /// Whether the earlier run has any of the cases called `ids`. Without
    /// one there is nothing to compare.
    pub fn shares_a_case<'a>(&self, ids: impl IntoIterator<Item = &'a str>) -> bool {
        ids.into_iter()
            .any(|id| self.cases.iter().any(|before| before.id == id))
    }
}

/// This run against an earlier one, over the cases both ran.
///
/// Answers that could not be judged are left out, so an outage in either run
/// does not read as a change. A [`Bar`](super::Bar) counts them as failed:
/// [`for_the_bar`](Self::for_the_bar) has what it goes by.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Comparison {
    /// The earlier run's results file.
    pub baseline: String,
    /// How many cases both runs have.
    pub shared_cases: usize,
    /// How many of those have a judged answer in both runs, when not all do.
    /// [`compared_cases`](Self::compared_cases) has the number either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judged_cases: Option<usize>,
    /// The earlier run's pass rate over the
    /// [compared cases](Self::compared_cases), of the trials that could be
    /// judged. 0 when there is no such case.
    pub baseline_pass_rate: f64,
    /// This run's pass rate over the same.
    pub pass_rate: f64,
    /// `pass_rate` less `baseline_pass_rate`. Negative is worse.
    pub change: f64,
    /// The rates with every trial that could not be judged counted as
    /// failed, when they are others than those above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counted_as_failed: Option<CountedChange>,
    /// The standard error of `change`, from the case-by-case differences.
    /// Absent with fewer than two compared cases.
    pub change_stderr: Option<f64>,
    /// A 95% interval for `change`, made from `change_stderr`. With few
    /// cases it is narrower than it should be, so it does not say whether
    /// the change is more than chance. [`is_shown`](Self::is_shown) does.
    pub change_interval_95: Option<[f64; 2]>,
    /// How often two equally good runs would differ by as much as this or
    /// more, from 0 to 1. It comes from an exact test over the shared cases,
    /// which holds for a handful of them too. Trials that could not be judged
    /// count for the weaker run here, so an outage never shows that a run is
    /// worse.
    ///
    /// `None` in files written before version 0.45, and when the baseline
    /// does not say which trials passed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub change_by_chance: Option<f64>,
    /// How many trials of each case `change_by_chance` goes by, when a run
    /// had more. The test holds only for equally many, so it takes the first
    /// ones of the other run, whatever came of them. `change` is over all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trials_compared: Option<usize>,
    /// Cases whose pass rate fell, largest fall first.
    pub regressed: Vec<CaseChange>,
    /// Cases whose pass rate rose, largest rise first.
    pub improved: Vec<CaseChange>,
    /// Cases the earlier run has and this one does not.
    pub only_in_baseline: Vec<String>,
    /// Cases this run has and the earlier one does not.
    pub only_in_this_run: Vec<String>,
    /// Whether the two runs read different dataset files.
    pub dataset_changed: bool,
    /// Who answered in the earlier run in the place of the model it was
    /// addressed to. The rates compare what answered, not what the runs were
    /// addressed to. [`EvalResults::stand_ins`] has those of this run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub baseline_stand_ins: Vec<AnsweredTrials>,
}

/// The pass rates of two runs over all of the cases both have, with every
/// trial that could not be judged counted as failed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CountedChange {
    /// The earlier run's rate, from 0 to 1.
    pub baseline_pass_rate: f64,
    /// This run's rate.
    pub pass_rate: f64,
    /// `pass_rate` less `baseline_pass_rate`. Negative is worse.
    pub change: f64,
}

/// One case's pass rate in both runs, of the trials that could be judged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CaseChange {
    /// The case's ID in the dataset.
    pub id: String,
    /// Its rate in the earlier run.
    pub baseline: f64,
    /// Its rate in this run.
    pub now: f64,
}

impl CountedChange {
    /// Of the rates of each case, then and now.
    fn over(cases: &[(f64, f64)]) -> Self {
        let all = |rate: fn(&(f64, f64)) -> f64| mean(&cases.iter().map(rate).collect::<Vec<_>>());
        Self {
            baseline_pass_rate: all(|(then, _)| *then),
            pass_rate: all(|(_, now)| *now),
            change: all(|(then, now)| now - then),
        }
    }

    fn is_like(&self, other: &Self) -> bool {
        let close = |one: f64, other: f64| (one - other).abs() <= TOLERANCE;
        close(self.baseline_pass_rate, other.baseline_pass_rate)
            && close(self.pass_rate, other.pass_rate)
            && close(self.change, other.change)
    }
}

impl Comparison {
    /// Whether one run is shown to be better than the other: two equally
    /// good ones would differ by this much in at most 5 of 100 times.
    ///
    /// It takes six cases at the least, all changed the same way. `false`
    /// does not mean that the runs are equally good.
    #[must_use]
    pub fn is_shown(&self) -> bool {
        self.change_by_chance.is_some_and(chance::is_ruled_out)
    }

    /// How many cases the rates, their change and the lists of cases that got
    /// worse or better go by: those with a judged answer in both runs. With
    /// none of them nothing is compared, and the change is 0.
    ///
    /// Up to version 0.44 a file has the rates over all
    /// [`shared_cases`](Self::shared_cases), with what could not be judged
    /// counted as failed.
    #[must_use]
    pub fn compared_cases(&self) -> usize {
        self.judged_cases.unwrap_or(self.shared_cases)
    }

    /// The rates and the change that a [`Bar`](super::Bar) goes by, which
    /// counts every trial that could not be judged as failed.
    #[must_use]
    pub fn for_the_bar(&self) -> CountedChange {
        self.counted_as_failed.unwrap_or(CountedChange {
            baseline_pass_rate: self.baseline_pass_rate,
            pass_rate: self.pass_rate,
            change: self.change,
        })
    }

    /// Compares `cases` with `baseline`. `None` when the two runs share no
    /// case, which leaves nothing to compare.
    pub(super) fn between(
        baseline: &Baseline,
        dataset: &DatasetInfo,
        cases: &[CaseResult],
    ) -> Option<Self> {
        let before: BTreeMap<&str, &BaselineCase> = baseline
            .cases
            .iter()
            .map(|case| (case.id.as_str(), case))
            .collect();
        let now: BTreeSet<&str> = cases.iter().map(|case| case.id.as_str()).collect();

        // In this run's dataset order, so the lists read like the dataset.
        let both: Vec<(&BaselineCase, &CaseResult)> = cases
            .iter()
            .filter_map(|case| Some((*before.get(case.id.as_str())?, case)))
            .collect();
        if both.is_empty() {
            return None;
        }
        // A case that only one run has an answer for says nothing of the
        // change. The bar counts it all the same.
        let compared: Vec<CaseChange> = both
            .iter()
            .filter_map(|(before, now)| {
                Some(CaseChange {
                    id: now.id.clone(),
                    baseline: before.judged_rate()?,
                    now: now.judged_rate()?,
                })
            })
            .collect();
        let counted: Vec<(f64, f64)> = both
            .iter()
            .map(|(before, now)| (before.pass_rate, now.pass_rate))
            .collect();
        let counted = CountedChange::over(&counted);
        let rates: Vec<(f64, f64)> = compared.iter().map(|it| (it.baseline, it.now)).collect();
        let rates = CountedChange::over(&rates);
        let differences: Vec<f64> = compared.iter().map(|it| it.now - it.baseline).collect();
        let change = rates.change;
        let change_stderr = standard_error(&differences);
        let by_chance = ByChance::of(baseline, cases, change);

        let moved = |worse: bool| {
            let mut moved: Vec<CaseChange> = compared
                .iter()
                .filter(|case| {
                    let difference = case.now - case.baseline;
                    if worse {
                        difference < -TOLERANCE
                    } else {
                        difference > TOLERANCE
                    }
                })
                .cloned()
                .collect();
            moved.sort_by(|a, b| {
                let size = |case: &CaseChange| (case.now - case.baseline).abs();
                size(b).total_cmp(&size(a))
            });
            moved
        };

        Some(Self {
            baseline: baseline.name.clone(),
            shared_cases: both.len(),
            judged_cases: Some(compared.len()).filter(|judged| *judged < both.len()),
            baseline_pass_rate: rates.baseline_pass_rate,
            pass_rate: rates.pass_rate,
            change,
            counted_as_failed: Some(counted).filter(|counted| !counted.is_like(&rates)),
            change_stderr,
            change_interval_95: change_stderr
                .map(|error| [change - Z_95 * error, change + Z_95 * error]),
            change_by_chance: by_chance.map(|it| it.chance),
            trials_compared: by_chance.and_then(|it| it.trials),
            regressed: moved(true),
            improved: moved(false),
            only_in_baseline: baseline
                .cases
                .iter()
                .filter(|case| !now.contains(case.id.as_str()))
                .map(|case| case.id.clone())
                .collect(),
            only_in_this_run: cases
                .iter()
                .filter(|case| !before.contains_key(case.id.as_str()))
                .map(|case| case.id.clone())
                .collect(),
            dataset_changed: baseline.dataset.blake3 != dataset.blake3,
            baseline_stand_ins: baseline.stand_ins.clone(),
        })
    }
}

/// How often chance alone would make as large a change.
#[derive(Debug, Clone, Copy)]
struct ByChance {
    chance: f64,
    /// How many trials of each case it goes by, when a run had more.
    trials: Option<usize>,
}

impl ByChance {
    /// Of a `change` between `baseline` and `cases`. `None` when nobody can
    /// say, because the baseline does not list its trials.
    fn of(baseline: &Baseline, cases: &[CaseResult], change: f64) -> Option<Self> {
        let before: BTreeMap<&str, &BaselineCase> = baseline
            .cases
            .iter()
            .map(|case| (case.id.as_str(), case))
            .collect();
        let shared: Vec<(&BaselineCase, &[TrialResult])> = cases
            .iter()
            .filter_map(|case| Some((*before.get(case.id.as_str())?, case.trials.as_slice())))
            .collect();
        let counts = || {
            let both = shared
                .iter()
                .map(|(before, now)| [before.trials_passed.len(), now.len()]);
            both.flatten()
        };
        let fewest = counts().min().filter(|fewest| *fewest > 0)?;
        let trials = counts().any(|count| count > fewest).then_some(fewest);

        // The first of each, by their number and not by what came of them.
        // The weaker run gets those that say nothing about its answers.
        let fell = change < 0.0;
        let pairs: Vec<(usize, usize)> = shared
            .iter()
            .map(|(before, now)| {
                let excused = before.trials_excused.iter().copied();
                let excused = excused.chain(std::iter::repeat(false));
                let before = before.trials_passed[..fewest].iter().zip(excused);
                let before = before.filter(|(passed, excused)| **passed || (*excused && !fell));
                let now = now[..fewest].iter().filter(|trial| {
                    trial.passed || (trial.outcome() == TrialOutcome::NotJudged && fell)
                });
                (before.count(), now.count())
            })
            .collect();
        let sum_before: usize = pairs.iter().map(|(before, _)| before).sum();
        let sum_now: usize = pairs.iter().map(|(_, now)| now).sum();
        // With trials left out or excused, the others can point the other
        // way than the change over all of them, or no way at all. They don't
        // show that change then.
        let shows_it =
            (change > 0.0 && sum_now > sum_before) || (change < 0.0 && sum_now < sum_before);
        let chance = if shows_it {
            chance::of_a_change_like(&pairs)
        } else {
            1.0
        };
        Some(Self { chance, trials })
    }
}
