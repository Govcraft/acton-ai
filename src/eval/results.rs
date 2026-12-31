//! What an evaluation found: every trial and the numbers they add up to.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::compare::{Baseline, Comparison};
use super::error::{EvalError, EvalErrorKind, EvalFile};
use super::failure::{without_a_broken_grader, TrialFailure};
use super::lineup::LineupResults;
use super::stats::{mean, standard_error};
use super::verdict::{Bar, Judged, Verdict};
use crate::again::rate::wilson;
use crate::again::PassRate;
use crate::error::FailureClass;
use crate::record::AnsweredBy;
use crate::types::EvalId;

/// The layout of `results.json` that this version writes and reads.
pub const RESULTS_LAYOUT: u32 = 1;

/// One run of one case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TrialResult {
    /// Which run of its case this was, counted from 1.
    pub trial: usize,
    /// Whether the run finished and its answer met every check.
    pub passed: bool,
    /// Why the answer did not pass, a sentence for each check it did not
    /// meet and one from the grader.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<TrialFailure>,
    /// Why the run did not finish or its answer could not be judged. It
    /// has an answer in the second case.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<TrialError>,
    /// The answer, as `run-job` would have printed it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer: Option<String>,
    /// The run's record, relative to the results file. None for a trial that
    /// was [not sent](Self::not_sent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<String>,
    /// How long the run took.
    pub duration_ms: u64,
    /// Uncached input tokens, over every request of the run. Input served
    /// from or written to a prompt cache is counted in the two fields below
    /// instead, as the run record counts it.
    pub input_tokens: u64,
    /// Input tokens the provider served from its prompt cache.
    #[serde(default)]
    pub cache_read_tokens: u64,
    /// Input tokens the provider wrote to its prompt cache.
    #[serde(default)]
    pub cache_creation_tokens: u64,
    /// Tokens received.
    pub output_tokens: u64,
    /// What the run cost, when every request could be priced.
    pub cost_microusd: Option<u64>,
    /// What the run cost at the least, when [`unreported`](Self::unreported)
    /// requests keep the whole from being known and others could be priced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_least_microusd: Option<u64>,
    /// How many of its requests used more tokens than the counts above say,
    /// as far as anybody can tell: they broke off, or their provider
    /// reported none. A spending cap counts them by estimate, or at the most
    /// they can have cost.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unreported: usize,
    /// The tools the model called, in the order the calls finished.
    #[serde(default)]
    pub tool_calls: Vec<String>,
    /// Whether the model was never asked. The provider had failed several
    /// times in a row and was left alone, or no connection to it could be
    /// made and the trial was not made again. Nothing was sent then and
    /// nothing paid. [`error`](Self::error) is the failure that this began
    /// with, which can be that of an earlier trial. Such a trial is not
    /// judged, and it has no [`record`](Self::record).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub not_sent: bool,
    /// Whether a part of the case's earlier conversation was left out or
    /// summed up, because it did not fit the model's window.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub history_shortened: bool,
    /// Whether the answer ended at its token limit. It is checked like any
    /// other.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cut_off: bool,
    /// Who answered, each once, in the order they first did. In a chain of
    /// providers that need not be the one the job was addressed to, and it
    /// can be several. Empty when nobody did, and in a file from before
    /// version 0.45, which does not say.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub answered_by: Vec<AnsweredBy>,
}

/// Trials that a provider and model answered.
///
/// ```no_run
/// use acton_ai::eval::EvalResults;
/// use std::path::Path;
///
/// let results = EvalResults::read(Path::new("eval/results.json"))?;
/// for other in results.stand_ins() {
///     println!("{} of {} trials: '{}'", other.trials, other.of, other.by.provider);
/// }
/// # Ok::<(), acton_ai::eval::EvalError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AnsweredTrials {
    /// Who answered.
    #[serde(flatten)]
    pub by: AnsweredBy,
    /// How many trials it answered, or a part of them.
    pub trials: usize,
    /// How many of those another one answered a part of as well.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub in_part: usize,
    /// How many trials anyone answered.
    pub of: usize,
}

impl AnsweredTrials {
    /// Counts them, given who answered each trial, in the order they first
    /// did.
    pub(super) fn count<'a>(trials: impl Iterator<Item = &'a [AnsweredBy]>) -> Vec<Self> {
        let mut counts: Vec<Self> = Vec::new();
        let mut of = 0;
        for answered_by in trials.filter(|it| !it.is_empty()) {
            of += 1;
            for by in answered_by {
                let at = counts.iter().position(|it| it.by == *by);
                let at = at.unwrap_or_else(|| {
                    counts.push(Self {
                        by: by.clone(),
                        trials: 0,
                        in_part: 0,
                        of: 0,
                    });
                    counts.len() - 1
                });
                counts[at].trials += 1;
                counts[at].in_part += usize::from(answered_by.len() > 1);
            }
        }
        for count in &mut counts {
            count.of = of;
        }
        counts
    }

    /// Those of `counts` that are not of `addressed`, the provider and model
    /// of a results file.
    pub(super) fn of_others(counts: &[Self], addressed: &serde_json::Value) -> Vec<Self> {
        let (Some(provider), Some(model)) =
            (addressed["name"].as_str(), addressed["model"].as_str())
        else {
            return Vec::new();
        };
        let others = counts.iter();
        let others = others.filter(|it| it.by.provider != provider || it.by.model != model);
        others.cloned().collect()
    }
}

/// How a finished trial counts. See [`TrialResult::outcome`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TrialOutcome {
    /// Its answer met every check.
    Right,
    /// Its answer did not, or the model ended without one.
    Wrong,
    /// Nothing is known of the answer: something other than the model
    /// ended the trial, or the grader could not tell.
    NotJudged,
}

/// How many answers were right, of those that could be judged.
///
/// A pass rate counts every trial, so one that a provider's outage ended
/// lowers it. These counts keep such trials apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct Answers {
    /// How many were right.
    pub right: usize,
    /// How many were right or wrong.
    pub judged: usize,
    /// How many trials could not be judged. They are not in `judged`.
    pub not_judged: usize,
}

impl Answers {
    /// Counts these trials.
    pub fn of<'a>(trials: impl IntoIterator<Item = &'a TrialResult>) -> Self {
        let mut answers = Self::default();
        for trial in trials {
            match trial.outcome() {
                TrialOutcome::Right => {
                    answers.right += 1;
                    answers.judged += 1;
                }
                TrialOutcome::Wrong => answers.judged += 1,
                TrialOutcome::NotJudged => answers.not_judged += 1,
            }
        }
        answers
    }
}

/// The failures that are the model's doing: it said nothing, used up its
/// rounds, or went in circles.
const THE_MODELS_DOING: [FailureClass; 3] = [
    FailureClass::NoAnswer,
    FailureClass::LimitReached,
    FailureClass::NoProgress,
];

/// Why a run did not finish, or was not judged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TrialError {
    /// The failure's class, as a failed `run-job --json` names it, or
    /// `grader` when the grader could not judge the answer.
    pub kind: String,
    /// What went wrong.
    pub message: String,
    /// How often in a row the evaluation had waited for the provider when it
    /// gave this trial up. Zero when it did not wait.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub waits: usize,
}

impl TrialError {
    /// A failure of this class, as `run-job --json` names it.
    pub(super) fn of(class: FailureClass, message: String) -> Self {
        Self {
            kind: class.name().to_string(),
            message,
            waits: 0,
        }
    }

    /// Whether the model ended the trial, by what it did or did not do.
    fn is_the_models_doing(&self) -> bool {
        let named = |class: &FailureClass| class.name() == self.kind;
        THE_MODELS_DOING.iter().any(named) && !self.is_of_a_cap()
    }

    /// Whether a trial that ended so says nothing about its answer.
    pub(super) fn says_nothing(&self) -> bool {
        !self.is_the_models_doing()
    }

    /// Whether the trial was refused a request at a spending cap.
    ///
    /// Up to version 0.44 an evaluation went on after a cap, and every trial
    /// from there on failed this way without having been tried. The kind does
    /// not tell: one is `limit_reached` for a run's tool rounds too, and
    /// `runtime` for a cap in dollars. What every refusal at a cap says does.
    pub(super) fn is_of_a_cap(&self) -> bool {
        self.message
            .contains("the request was refused before it was sent")
    }
}

impl TrialResult {
    /// Trial `number` of its case, with nothing known of it yet.
    pub(super) const fn began(number: usize) -> Self {
        Self {
            trial: number,
            passed: false,
            failures: Vec::new(),
            error: None,
            answer: None,
            record: None,
            duration_ms: 0,
            input_tokens: 0,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
            output_tokens: 0,
            cost_microusd: None,
            at_least_microusd: None,
            unreported: 0,
            tool_calls: Vec::new(),
            not_sent: false,
            history_shortened: false,
            cut_off: false,
            answered_by: Vec::new(),
        }
    }

    /// The same for a trial that was never sent. It cost nothing, which is
    /// known whatever the model's price, and it has no record.
    pub(super) fn never_sent(mut self) -> Self {
        self.not_sent = true;
        self.record = None;
        self.cost_microusd = Some(0);
        self
    }

    /// Whether the provider answered any of its requests.
    pub(super) fn was_served(&self) -> bool {
        self.outcome() != TrialOutcome::NotJudged
            || self.answer.is_some()
            || self.output_tokens > 0
            || !self.tool_calls.is_empty()
    }

    /// How the trial counts.
    ///
    /// A model that said nothing, used up its rounds or went in circles has
    /// not answered, which is wrong. Any other [`error`](Self::error) says
    /// nothing about the answer: a provider that was down, a missing
    /// sign-in, a grader that could not tell.
    ///
    /// [`Summary::pass_rate`] and a [`Bar`] go by [`passed`](Self::passed)
    /// alone, so there a trial that was not judged counts as not passed.
    /// [`Summary::rate_of_judged`] leaves those out.
    #[must_use]
    pub fn outcome(&self) -> TrialOutcome {
        match &self.error {
            _ if self.passed => TrialOutcome::Right,
            Some(error) if error.says_nothing() => TrialOutcome::NotJudged,
            _ => TrialOutcome::Wrong,
        }
    }

    /// Where the trial's [record](crate::record::RunRecord) lies, when
    /// `results_file` is where the results were read from.
    ///
    /// `None` when none was kept, and when the name leads out of the
    /// results' folder: a results file someone sent is not to choose what
    /// is opened.
    #[must_use]
    pub fn record_beside(&self, results_file: &Path) -> Option<PathBuf> {
        beside(results_file, self.record.as_ref()?)
    }
}

/// Where `name`, which `file` names, lies. `None` when that is not in the
/// folder of `file`.
pub(super) fn beside(file: &Path, name: &str) -> Option<PathBuf> {
    let name = Path::new(name);
    let inside = name
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir));
    // Put together again with the system's own separator, for the person who
    // reads the path.
    inside.then(|| file.with_file_name(name.components().collect::<PathBuf>()))
}

/// A finished trial and the case it belongs to, by position in the dataset.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Scored {
    pub(crate) case: usize,
    pub(crate) result: TrialResult,
}

/// Every trial of one case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CaseResult {
    /// The case's ID in its dataset.
    pub id: String,
    /// How many trials passed.
    pub passed: usize,
    /// `passed` over the number of trials.
    pub pass_rate: f64,
    /// Its trials, in the order they were numbered.
    pub trials: Vec<TrialResult>,
}

impl CaseResult {
    /// The case called `id`, with `trials` put in the order of their
    /// numbers and counted.
    pub(super) fn of(id: String, mut trials: Vec<TrialResult>) -> Self {
        trials.sort_by_key(|trial| trial.trial);
        let passed = trials.iter().filter(|trial| trial.passed).count();
        Self {
            id,
            passed,
            pass_rate: rate(passed, trials.len()),
            trials,
        }
    }

    /// How many of its answers were right, of those that could be judged.
    #[must_use]
    pub fn answers(&self) -> Answers {
        Answers::of(&self.trials)
    }

    /// How many of its judged trials passed, from 0 to 1. `None` when none
    /// was judged.
    pub(super) fn judged_rate(&self) -> Option<f64> {
        let Answers { right, judged, .. } = self.answers();
        (judged > 0).then(|| rate(right, judged))
    }
}

/// Groups finished trials under their cases, in dataset order.
pub(crate) fn by_case(ids: &[String], scored: Vec<Scored>) -> Vec<CaseResult> {
    let mut trials: BTreeMap<usize, Vec<TrialResult>> = BTreeMap::new();
    for Scored { case, result } in scored {
        trials.entry(case).or_default().push(result);
    }
    ids.iter()
        .enumerate()
        .map(|(index, id)| CaseResult::of(id.clone(), trials.remove(&index).unwrap_or_default()))
        .collect()
}

/// `passed` of `of` trials as a fraction. A case with none has passed none.
pub(super) fn rate(passed: usize, of: usize) -> f64 {
    PassRate::of(passed, of).map_or(0.0, |rate| rate.rate)
}

/// The whole evaluation in a few numbers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Summary {
    /// How many cases ran.
    pub cases: usize,
    /// How many trials ran, over every case.
    pub trials: usize,
    /// How many of the trials passed.
    pub passed: usize,
    /// Trials whose run did not finish or whose answer could not be judged.
    /// They are counted as not passed.
    pub errors: usize,
    /// Trials that say nothing about the answer, as
    /// [`TrialResult::outcome`] tells them apart. They are among `errors`.
    /// Zero in a file from before version 0.45, whatever its trials say:
    /// [`EvalResults::answers`] counts those.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub not_judged: usize,
    /// How many of those were [never sent](TrialResult::not_sent).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub not_sent: usize,
    /// Trials that were not sent all of their case's earlier conversation.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub history_shortened: usize,
    /// Trials whose answer ended at its token limit.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cut_off: usize,
    /// The mean of the cases' pass rates. A [`Bar`] goes by it, and a trial
    /// that was not judged counts as not passed:
    /// [`rate_of_judged`](Self::rate_of_judged) leaves those out.
    pub pass_rate: f64,
    /// The mean of the cases' pass rates over their judged trials alone,
    /// when some were not judged. A case without a judged trial is in none
    /// of it. Absent when all were judged, or none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judged_rate: Option<f64>,
    /// How many cases `judged_rate` is the mean of.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub judged_cases: usize,
    /// The standard error of `pass_rate`, taking each case as one
    /// observation. Absent with fewer than two cases. It is zero when the
    /// cases all have the same rate, which is not certainty:
    /// [`interval`](Self::interval) says how far a rate can be trusted.
    pub pass_rate_stderr: Option<f64>,
    /// Uncached input tokens over every trial.
    pub input_tokens: u64,
    /// Input tokens served from a prompt cache over every trial.
    #[serde(default)]
    pub cache_read_tokens: u64,
    /// Input tokens written to a prompt cache over every trial.
    #[serde(default)]
    pub cache_creation_tokens: u64,
    /// Tokens received over every trial.
    pub output_tokens: u64,
    /// What every trial cost together. Absent when any could not be priced.
    pub cost_usd: Option<f64>,
    /// What they cost at the least, when it is not known in full because of
    /// [`unreported`](Self::unreported) requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_least_usd: Option<f64>,
    /// How many requests used more tokens than the counts above say, over
    /// every trial. With any, those counts are a least:
    /// [`TrialResult::unreported`].
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unreported: usize,
    /// How long one trial took, over every trial. A provider that was down
    /// fails fast: [`time_of_judged`](Self::time_of_judged) leaves such
    /// trials out.
    pub duration_ms: Spread,
    /// How long one judged trial took, when some were not judged. Absent
    /// when all were judged, or none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judged_duration_ms: Option<Spread>,
    /// Who answered how many of the trials. Empty in a file from before
    /// version 0.45.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub answered_by: Vec<AnsweredTrials>,
}

/// Where a set of durations sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Spread {
    /// The mean, in milliseconds.
    pub mean: u64,
    /// The median, in milliseconds.
    pub p50: u64,
    /// Nineteen of twenty were no longer than this, in milliseconds.
    pub p95: u64,
}

impl Summary {
    /// Adds up `cases`.
    pub(super) fn of(cases: &[CaseResult]) -> Self {
        let trials = || cases.iter().flat_map(|case| case.trials.iter());
        let rates: Vec<f64> = cases.iter().map(|case| case.pass_rate).collect();
        let cost = trials()
            .map(|trial| trial.cost_microusd)
            .sum::<Option<u64>>()
            .filter(|_| trials().next().is_some());
        let unreported = trials().map(|trial| trial.unreported).sum();
        let known = trials().filter_map(|trial| trial.cost_microusd.or(trial.at_least_microusd));
        let known = known.reduce(u64::saturating_add).filter(|known| *known > 0);
        let at_least = known.filter(|_| cost.is_none() && unreported > 0);
        let durations = trials().map(|trial| trial.duration_ms).collect();
        let summary = Self {
            cases: cases.len(),
            trials: trials().count(),
            passed: trials().filter(|trial| trial.passed).count(),
            errors: trials().filter(|trial| trial.error.is_some()).count(),
            not_judged: 0,
            not_sent: trials().filter(|trial| trial.not_sent).count(),
            history_shortened: trials().filter(|trial| trial.history_shortened).count(),
            cut_off: trials().filter(|trial| trial.cut_off).count(),
            pass_rate: mean(&rates),
            judged_rate: None,
            judged_cases: 0,
            pass_rate_stderr: standard_error(&rates),
            input_tokens: trials().map(|trial| trial.input_tokens).sum(),
            cache_read_tokens: trials().map(|trial| trial.cache_read_tokens).sum(),
            cache_creation_tokens: trials().map(|trial| trial.cache_creation_tokens).sum(),
            output_tokens: trials().map(|trial| trial.output_tokens).sum(),
            cost_usd: cost.map(crate::accounting::pricing::microusd_to_usd),
            at_least_usd: at_least.map(crate::accounting::pricing::microusd_to_usd),
            unreported,
            duration_ms: Spread::of(durations),
            judged_duration_ms: None,
            answered_by: AnsweredTrials::count(trials().map(|it| it.answered_by.as_slice())),
        };
        summary.with_judged(cases)
    }

    /// The same with what `cases` say of the trials that could not be judged.
    /// A file from before version 0.45 does not count them in its summary.
    pub(super) fn with_judged(self, cases: &[CaseResult]) -> Self {
        let not_judged = cases.iter().map(|case| case.answers().not_judged).sum();
        let judged: Vec<f64> = match not_judged {
            0 => Vec::new(),
            _ => cases.iter().filter_map(CaseResult::judged_rate).collect(),
        };
        let trials = cases.iter().flat_map(|case| &case.trials);
        let times = trials
            .filter(|trial| trial.outcome() != TrialOutcome::NotJudged)
            .map(|trial| trial.duration_ms)
            .collect();
        Self {
            not_judged,
            judged_rate: (!judged.is_empty()).then(|| mean(&judged)),
            judged_cases: judged.len(),
            judged_duration_ms: (!judged.is_empty()).then(|| Spread::of(times)),
            ..self
        }
    }
}

impl Summary {
    /// How many answers were right, of those that could be judged.
    #[must_use]
    pub const fn answers(&self) -> Answers {
        Answers {
            right: self.passed,
            judged: self.trials.saturating_sub(self.not_judged),
            not_judged: self.not_judged,
        }
    }

    /// The pass rate over the trials that could be judged, from 0 to 1: the
    /// mean over the cases that have one. An outage does not lower it, so it
    /// is the rate to tell how good a model is by. `None` when nothing was
    /// judged.
    #[must_use]
    pub fn rate_of_judged(&self) -> Option<f64> {
        match self.answers() {
            Answers { judged: 0, .. } => None,
            Answers { not_judged: 0, .. } => Some(self.pass_rate),
            _ => self.judged_rate,
        }
    }

    /// How long one trial took that could be judged. `None` when nothing was
    /// judged.
    #[must_use]
    pub fn time_of_judged(&self) -> Option<Spread> {
        match self.answers() {
            Answers { judged: 0, .. } => None,
            Answers { not_judged: 0, .. } => Some(self.duration_ms),
            // A file without it says how long all of them took.
            _ => Some(self.judged_duration_ms.unwrap_or(self.duration_ms)),
        }
    }

    /// How far [`rate_of_judged`](Self::rate_of_judged) can be trusted: the
    /// 95% Wilson interval. It is wide with few cases, and never a point.
    ///
    /// Cases are the independent observations when there are several, so
    /// more trials of the same few cases do not make the rate look more
    /// certain. With one case its trials are, and the interval says nothing
    /// about other cases. `None` when nothing was judged.
    #[must_use]
    pub fn interval(&self) -> Option<RateInterval> {
        let cases = match self.not_judged {
            0 => self.cases,
            _ => self.judged_cases,
        };
        let observed = if cases > 1 {
            cases
        } else {
            self.answers().judged
        };
        let (low, high) = wilson(self.rate_of_judged()?, observed);
        Some(RateInterval { low, high })
    }
}

/// Where a true rate lies, about 95 times in 100.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RateInterval {
    /// The least it may be, from 0 to 1.
    pub low: f64,
    /// The most it may be, from 0 to 1.
    pub high: f64,
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

impl Spread {
    fn of(mut times: Vec<u64>) -> Self {
        times.sort_unstable();
        let sorted = times.as_slice();
        let Some(count) = u64::try_from(sorted.len()).ok().filter(|count| *count > 0) else {
            return Self {
                mean: 0,
                p50: 0,
                p95: 0,
            };
        };
        Self {
            mean: sorted.iter().sum::<u64>() / count,
            p50: percentile(sorted, 50),
            p95: percentile(sorted, 95),
        }
    }
}

/// The value `percent` of the way up `sorted`, by nearest rank.
fn percentile(sorted: &[u64], percent: usize) -> u64 {
    let rank = (sorted.len() * percent).div_ceil(100).max(1);
    sorted.get(rank - 1).copied().unwrap_or_default()
}

/// The dataset an evaluation ran.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DatasetInfo {
    /// The file, as it was named on the command line.
    pub path: String,
    /// A BLAKE3 digest of the file, so two runs can be told to have used
    /// the same cases.
    pub blake3: String,
    /// How many cases it held.
    pub cases: usize,
}

/// Everything one evaluation found. This is `results.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EvalResults {
    /// The layout of the file, [`RESULTS_LAYOUT`] when this version wrote it.
    #[serde(rename = "schemaVersion")]
    pub schema_version: u32,
    /// The evaluation. Files written before version 0.45 have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<EvalId>,
    /// The version of acton-ai that ran it.
    pub acton_ai_version: String,
    /// The job that was evaluated.
    pub job: String,
    /// When the first trial started, RFC 3339 in UTC.
    pub started_at: String,
    /// How long the whole evaluation took.
    pub duration_ms: u64,
    /// Set when the evaluation ended before every trial was done: a person
    /// stopped it, or a spending cap was reached.
    /// Only the trials that finished are here, and the cases they belong to.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub interrupted: bool,
    /// The dataset it ran.
    pub dataset: DatasetInfo,
    /// How many times each case ran.
    pub trials_per_case: usize,
    /// How many trials ran at once.
    pub concurrency: usize,
    /// The provider and model the job was addressed to.
    pub provider: serde_json::Value,
    /// The sampling settings the job and the command line asked for.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub sampling: serde_json::Value,
    /// The grader, when one judged the answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grader: Option<String>,
    /// The whole in a few numbers.
    pub summary: Summary,
    /// The comparison with an earlier run, when there was one to compare with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison: Option<Comparison>,
    /// Whether the bar was met.
    pub verdict: Verdict,
    /// Every case with its trials, in the dataset's order.
    pub cases: Vec<CaseResult>,
}

/// How an evaluation was run, for its results to say.
pub(crate) struct RanAs {
    pub(crate) id: EvalId,
    pub(crate) job: String,
    pub(crate) started_at: String,
    pub(crate) duration_ms: u64,
    pub(crate) dataset: DatasetInfo,
    pub(crate) trials_per_case: usize,
    pub(crate) concurrency: usize,
    pub(crate) provider: serde_json::Value,
    pub(crate) sampling: serde_json::Value,
    pub(crate) grader: Option<String>,
    /// The failure that named the spending cap, when one ended it.
    pub(crate) capped: Option<String>,
}

impl EvalResults {
    /// Adds up `cases` and holds them against `bar`. With fewer trials than
    /// were planned the evaluation was ended early, and the cases that have
    /// none are left out: nothing known would read as failed.
    pub(crate) fn of(
        ran: RanAs,
        mut cases: Vec<CaseResult>,
        bar: Bar,
        baseline: Option<&Baseline>,
    ) -> Self {
        cases = without_a_broken_grader(cases);
        let done: usize = cases.iter().map(|case| case.trials.len()).sum();
        let planned = ran.dataset.cases.saturating_mul(ran.trials_per_case);
        let interrupted = done < planned;
        // Held against the bar with every case there was to be: the ones
        // that never ran might have passed.
        let capped = ran.capped.filter(|_| interrupted).map(|cap| {
            let baseline = baseline.map(|baseline| (baseline, &ran.dataset));
            Judged::capped(&cases, ran.trials_per_case, bar, baseline, cap)
        });
        if interrupted {
            cases.retain(|case| !case.trials.is_empty());
        }
        let Judged {
            summary,
            comparison,
            verdict,
        } = match capped {
            Some(judged) => judged,
            None if interrupted => Judged::interrupted(&cases, planned),
            None => Judged::of(&ran.dataset, &cases, bar, baseline),
        };
        Self {
            schema_version: RESULTS_LAYOUT,
            id: Some(ran.id),
            acton_ai_version: env!("CARGO_PKG_VERSION").to_string(),
            job: ran.job,
            started_at: ran.started_at,
            duration_ms: ran.duration_ms,
            interrupted,
            dataset: ran.dataset,
            trials_per_case: ran.trials_per_case,
            concurrency: ran.concurrency,
            provider: ran.provider,
            sampling: ran.sampling,
            grader: ran.grader,
            summary,
            comparison,
            verdict,
            cases,
        }
    }

    /// Reads the `results.json` of an earlier run, whichever version of
    /// this layout wrote it. Counts that an older version did not keep are
    /// zero.
    ///
    /// This reads the file on the calling thread. In an actor or a task,
    /// call it through `tokio::task::spawn_blocking`.
    ///
    /// # Errors
    ///
    /// When the file cannot be read, holds no results, or has
    /// [another layout](EvalErrorKind::OtherLayout).
    pub fn read(path: &Path) -> Result<Self, EvalError> {
        read_layout(EvalFile::Results, path)
    }

    /// How many answers were right, of those that could be judged, counted
    /// from the trials themselves.
    #[must_use]
    pub fn answers(&self) -> Answers {
        Answers::of(self.cases.iter().flat_map(|case| &case.trials))
    }

    /// Who answered though the job was addressed to another
    /// [`provider`](Self::provider): the next ones of its chain, or the
    /// fallback model of its own. The rates are then not of the model that
    /// the results name, or not of it alone.
    #[must_use]
    pub fn stand_ins(&self) -> Vec<AnsweredTrials> {
        AnsweredTrials::of_others(&self.summary.answered_by, &self.provider)
    }

    /// Compares these results with an earlier run, over the cases both ran.
    /// `None` when they share no case, and when this run was
    /// [interrupted](Self::interrupted): a part of the cases says nothing
    /// about all of them.
    #[must_use]
    pub fn compared_with(&self, baseline: &Baseline) -> Option<Comparison> {
        if self.interrupted {
            return None;
        }
        Comparison::between(baseline, &self.dataset, &self.cases)
    }

    /// Holds these results against another bar than the one they were run
    /// with. `baseline` is what [`Bar::max_drop`] is measured from.
    ///
    /// A run that was [interrupted](Self::interrupted) is undecided,
    /// whatever the bar.
    #[must_use]
    pub fn held_to(&self, bar: Bar, baseline: Option<&Baseline>) -> Verdict {
        if self.interrupted {
            let planned = self.dataset.cases.saturating_mul(self.trials_per_case);
            return Judged::interrupted(&self.cases, planned).verdict;
        }
        Judged::of(&self.dataset, &self.cases, bar, baseline).verdict
    }
}

/// Reads a file of results as `T`. The layout is looked at first, so that a
/// file of a later layout is named as that, whatever else is in it.
pub(super) fn read_layout<T: DeserializeOwned>(
    file: EvalFile,
    path: &Path,
) -> Result<T, EvalError> {
    #[derive(Deserialize)]
    struct Layout {
        #[serde(rename = "schemaVersion")]
        schema_version: u32,
    }
    let wrong = |kind| EvalError::new(file, path, kind);
    let not_results = |error: serde_json::Error| {
        wrong(EvalErrorKind::NotResults {
            why: error.to_string(),
        })
    };
    let text = std::fs::read_to_string(path).map_err(|error| {
        wrong(EvalErrorKind::NotRead {
            why: error.to_string(),
        })
    })?;
    let layout: Layout = serde_json::from_str(&text).map_err(not_results)?;
    if layout.schema_version != file.layout() {
        return Err(wrong(EvalErrorKind::OtherLayout {
            found: layout.schema_version,
        }));
    }
    serde_json::from_str(&text).map_err(|error| {
        let lineup = serde_json::from_str::<LineupResults>(&text).ok();
        match lineup.filter(|_| !matches!(file, EvalFile::Lineup)) {
            None => not_results(error),
            Some(lineup) => {
                let results = lineup.finished.iter();
                wrong(EvalErrorKind::IsALineup {
                    results: results.filter_map(|it| it.file_beside(path)).collect(),
                })
            }
        }
    })
}
