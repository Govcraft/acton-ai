//! One run against an earlier one, case by case.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::chance;
use super::error::{EvalError, EvalErrorKind, EvalFile};
use super::results::{read_layout, CaseResult, DatasetInfo, EvalResults, TrialError, TrialResult};
use super::stats::{mean, standard_error, TOLERANCE};
use super::verdict::is_excused;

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
    /// Whether each of them says nothing about its answer, because the
    /// provider failed or the grader could not judge.
    #[serde(skip)]
    pub trials_excused: Vec<bool>,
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
        Ok(Self {
            name: path.display().to_string(),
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
                            .map(|trial| is_excused(trial.error.as_ref()))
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
                        .map(|trial| is_excused(trial.error.as_ref()))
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Comparison {
    /// The earlier run's results file.
    pub baseline: String,
    /// How many cases both runs have.
    pub shared_cases: usize,
    /// The earlier run's pass rate over the shared cases.
    pub baseline_pass_rate: f64,
    /// This run's pass rate over the shared cases.
    pub pass_rate: f64,
    /// `pass_rate` less `baseline_pass_rate`. Negative is worse.
    pub change: f64,
    /// The standard error of `change`, from the case-by-case differences.
    /// Absent with fewer than two shared cases.
    pub change_stderr: Option<f64>,
    /// A 95% interval for `change`, made from `change_stderr`. With few
    /// cases it is narrower than it should be, so it does not say whether
    /// the change is more than chance. [`is_shown`](Self::is_shown) does.
    pub change_interval_95: Option<[f64; 2]>,
    /// How often two equally good runs would differ by as much as this or
    /// more, from 0 to 1. It comes from an exact test over the shared cases,
    /// which holds for a handful of them too. Trials that failed at the
    /// provider or could not be judged count for the weaker run here, so an
    /// outage never shows that a run is worse.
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
}

/// One case's pass rate in both runs.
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

    /// Compares `cases` with `baseline`. `None` when the two runs share no
    /// case, which leaves nothing to compare.
    pub(super) fn between(
        baseline: &Baseline,
        dataset: &DatasetInfo,
        cases: &[CaseResult],
    ) -> Option<Self> {
        let before: BTreeMap<&str, f64> = baseline
            .cases
            .iter()
            .map(|case| (case.id.as_str(), case.pass_rate))
            .collect();
        let now: BTreeMap<&str, f64> = cases
            .iter()
            .map(|case| (case.id.as_str(), case.pass_rate))
            .collect();

        // In this run's dataset order, so the lists read like the dataset.
        let shared: Vec<CaseChange> = cases
            .iter()
            .filter_map(|case| {
                before.get(case.id.as_str()).map(|baseline| CaseChange {
                    id: case.id.clone(),
                    baseline: *baseline,
                    now: case.pass_rate,
                })
            })
            .collect();
        if shared.is_empty() {
            return None;
        }
        let differences: Vec<f64> = shared.iter().map(|case| case.now - case.baseline).collect();
        let change = mean(&differences);
        let change_stderr = standard_error(&differences);
        let by_chance = ByChance::of(baseline, cases, change);

        let moved = |worse: bool| {
            let mut moved: Vec<CaseChange> = shared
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
            shared_cases: shared.len(),
            baseline_pass_rate: mean(&shared.iter().map(|case| case.baseline).collect::<Vec<_>>()),
            pass_rate: mean(&shared.iter().map(|case| case.now).collect::<Vec<_>>()),
            change,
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
                .filter(|case| !now.contains_key(case.id.as_str()))
                .map(|case| case.id.clone())
                .collect(),
            only_in_this_run: cases
                .iter()
                .filter(|case| !before.contains_key(case.id.as_str()))
                .map(|case| case.id.clone())
                .collect(),
            dataset_changed: baseline.dataset.blake3 != dataset.blake3,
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
                let now = now[..fewest]
                    .iter()
                    .filter(|trial| trial.passed || (is_excused(trial.error.as_ref()) && fell));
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
