//! What an evaluation found: every trial, the rates they add up to, how
//! those compare with an earlier run, and whether the bar was met.
//!
//! Everything here is arithmetic on finished trials. Nothing runs a model.

use crate::again::{rate, Doubt};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The layout version of `results.json`.
pub(super) const RESULTS_SCHEMA_VERSION: u32 = 1;

/// How far a rate may sit past a bar and still count as on it. Rates are
/// sums of fractions, so two that should be equal can differ in the last
/// bits.
const TOLERANCE: f64 = 1e-9;

/// The z value for a two-sided 95% interval.
const Z_95: f64 = 1.96;

/// One run of one case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct TrialResult {
    /// Which run of its case this was, counted from 1.
    pub(super) trial: usize,
    /// Whether the run finished and its answer met every check.
    pub(super) passed: bool,
    /// Each check the answer did not meet.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) failures: Vec<String>,
    /// Why the run did not finish, when it did not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) error: Option<TrialError>,
    /// The answer, as `run-job` would have printed it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) answer: Option<String>,
    /// The run's record, relative to the results file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) record: Option<String>,
    /// How long the run took.
    pub(super) duration_ms: u64,
    /// Uncached input tokens, over every request of the run. Input served
    /// from or written to a prompt cache is counted in the two fields below
    /// instead, as the run record counts it.
    pub(super) input_tokens: u64,
    /// Input tokens the provider served from its prompt cache.
    #[serde(default)]
    pub(super) cache_read_tokens: u64,
    /// Input tokens the provider wrote to its prompt cache.
    #[serde(default)]
    pub(super) cache_creation_tokens: u64,
    /// Tokens received.
    pub(super) output_tokens: u64,
    /// What the run cost, when every request could be priced.
    pub(super) cost_microusd: Option<u64>,
    /// The tools the model called, in the order the calls finished.
    #[serde(default)]
    pub(super) tool_calls: Vec<String>,
    /// Whether a part of the case's earlier conversation was left out or
    /// summed up, because it did not fit the model's window.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) history_shortened: bool,
    /// Whether the answer ended at its token limit. It is checked like any
    /// other.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) cut_off: bool,
}

/// Why a run did not finish.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TrialError {
    /// The failure's class, as a failed `run-job --json` names it.
    pub(super) kind: String,
    /// What went wrong.
    pub(super) message: String,
}

/// A finished trial and the case it belongs to, by position in the dataset.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Scored {
    pub(super) case: usize,
    pub(super) result: TrialResult,
}

/// Every trial of one case.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct CaseResult {
    pub(super) id: String,
    /// How many trials passed.
    pub(super) passed: usize,
    /// `passed` over the number of trials.
    pub(super) pass_rate: f64,
    pub(super) trials: Vec<TrialResult>,
}

/// Groups finished trials under their cases, in dataset order, each case's
/// trials in the order they were numbered.
pub(super) fn by_case(ids: &[String], scored: Vec<Scored>) -> Vec<CaseResult> {
    let mut trials: BTreeMap<usize, Vec<TrialResult>> = BTreeMap::new();
    for Scored { case, result } in scored {
        trials.entry(case).or_default().push(result);
    }
    ids.iter()
        .enumerate()
        .map(|(index, id)| {
            let mut trials = trials.remove(&index).unwrap_or_default();
            trials.sort_by_key(|trial| trial.trial);
            let passed = trials.iter().filter(|trial| trial.passed).count();
            CaseResult {
                id: id.clone(),
                passed,
                pass_rate: rate(passed, trials.len()),
                trials,
            }
        })
        .collect()
}

/// The whole evaluation in a few numbers.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct Summary {
    pub(super) cases: usize,
    pub(super) trials: usize,
    pub(super) passed: usize,
    /// Trials whose run did not finish. They are counted as not passed.
    pub(super) errors: usize,
    /// Trials that were not sent all of their case's earlier conversation.
    #[serde(skip_serializing_if = "is_zero")]
    pub(super) history_shortened: usize,
    /// Trials whose answer ended at its token limit.
    #[serde(skip_serializing_if = "is_zero")]
    pub(super) cut_off: usize,
    /// The mean of the cases' pass rates.
    pub(super) pass_rate: f64,
    /// The standard error of `pass_rate`, taking each case as one
    /// observation. Absent with fewer than two cases.
    pub(super) pass_rate_stderr: Option<f64>,
    /// Uncached input tokens over every trial.
    pub(super) input_tokens: u64,
    /// Input tokens served from a prompt cache over every trial.
    pub(super) cache_read_tokens: u64,
    /// Input tokens written to a prompt cache over every trial.
    pub(super) cache_creation_tokens: u64,
    pub(super) output_tokens: u64,
    /// What every trial cost together. Absent when any could not be priced.
    pub(super) cost_usd: Option<f64>,
    /// How long one trial took.
    pub(super) duration_ms: Spread,
}

/// Where a set of durations sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(super) struct Spread {
    pub(super) mean: u64,
    pub(super) p50: u64,
    pub(super) p95: u64,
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
        let mut durations: Vec<u64> = trials().map(|trial| trial.duration_ms).collect();
        durations.sort_unstable();
        Self {
            cases: cases.len(),
            trials: trials().count(),
            passed: trials().filter(|trial| trial.passed).count(),
            errors: trials().filter(|trial| trial.error.is_some()).count(),
            history_shortened: trials().filter(|trial| trial.history_shortened).count(),
            cut_off: trials().filter(|trial| trial.cut_off).count(),
            pass_rate: mean(&rates),
            pass_rate_stderr: standard_error(&rates),
            input_tokens: trials().map(|trial| trial.input_tokens).sum(),
            cache_read_tokens: trials().map(|trial| trial.cache_read_tokens).sum(),
            cache_creation_tokens: trials().map(|trial| trial.cache_creation_tokens).sum(),
            output_tokens: trials().map(|trial| trial.output_tokens).sum(),
            cost_usd: cost.map(crate::accounting::pricing::microusd_to_usd),
            duration_ms: Spread::of(&durations),
        }
    }
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

impl Spread {
    /// Summarises `sorted`, which is in rising order.
    fn of(sorted: &[u64]) -> Self {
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

/// An earlier run's `results.json`, as far as a comparison reads it.
#[derive(Debug, Clone, Deserialize)]
pub(super) struct Baseline {
    #[serde(rename = "schemaVersion")]
    pub(super) schema_version: u32,
    #[serde(default)]
    pub(super) interrupted: bool,
    pub(super) dataset: DatasetInfo,
    pub(super) cases: Vec<BaselineCase>,
}

/// One case of an earlier run.
#[derive(Debug, Clone, Deserialize)]
pub(super) struct BaselineCase {
    pub(super) id: String,
    pub(super) pass_rate: f64,
}

/// The dataset an evaluation ran.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct DatasetInfo {
    /// The file, as it was named on the command line.
    pub(super) path: String,
    /// A BLAKE3 digest of the file, so two runs can be told to have used
    /// the same cases.
    pub(super) blake3: String,
    pub(super) cases: usize,
}

/// This run against an earlier one, over the cases both ran.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct Comparison {
    /// The earlier run's results file.
    pub(super) baseline: String,
    /// How many cases both runs have.
    pub(super) shared_cases: usize,
    /// The earlier run's pass rate over the shared cases.
    pub(super) baseline_pass_rate: f64,
    /// This run's pass rate over the shared cases.
    pub(super) pass_rate: f64,
    /// `pass_rate` less `baseline_pass_rate`. Negative is worse.
    pub(super) change: f64,
    /// The standard error of `change`, from the case-by-case differences.
    /// Absent with fewer than two shared cases.
    pub(super) change_stderr: Option<f64>,
    /// A 95% interval for `change`. A run is not shown to be better or
    /// worse while this holds zero.
    pub(super) change_interval_95: Option<[f64; 2]>,
    /// Cases whose pass rate fell, largest fall first.
    pub(super) regressed: Vec<CaseChange>,
    /// Cases whose pass rate rose, largest rise first.
    pub(super) improved: Vec<CaseChange>,
    /// Cases the earlier run has and this one does not.
    pub(super) only_in_baseline: Vec<String>,
    /// Cases this run has and the earlier one does not.
    pub(super) only_in_this_run: Vec<String>,
    /// Whether the two runs read different dataset files.
    pub(super) dataset_changed: bool,
}

/// One case's pass rate in both runs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct CaseChange {
    pub(super) id: String,
    pub(super) baseline: f64,
    pub(super) now: f64,
}

impl Comparison {
    /// Compares `cases` with `baseline`. `None` when the two runs share no
    /// case, which leaves nothing to compare.
    pub(super) fn between(
        path: &str,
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
            baseline: path.to_string(),
            shared_cases: shared.len(),
            baseline_pass_rate: mean(&shared.iter().map(|case| case.baseline).collect::<Vec<_>>()),
            pass_rate: mean(&shared.iter().map(|case| case.now).collect::<Vec<_>>()),
            change,
            change_stderr,
            change_interval_95: change_stderr
                .map(|error| [change - Z_95 * error, change + Z_95 * error]),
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

/// Everything one evaluation found. This is `results.json`.
#[derive(Debug, Clone, Serialize)]
pub(super) struct Results {
    #[serde(rename = "schemaVersion")]
    pub(super) schema_version: u32,
    pub(super) acton_ai_version: &'static str,
    /// The job that was evaluated.
    pub(super) job: String,
    /// When the first trial started, RFC 3339 in UTC.
    pub(super) started_at: String,
    /// How long the whole evaluation took.
    pub(super) duration_ms: u64,
    /// Set when a person ended the evaluation before every trial was done.
    /// Only the trials that finished are here, and the cases they belong to.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) interrupted: bool,
    pub(super) dataset: DatasetInfo,
    /// How many times each case ran.
    pub(super) trials_per_case: usize,
    /// How many trials ran at once.
    pub(super) concurrency: usize,
    /// The provider and model the job was addressed to.
    pub(super) provider: serde_json::Value,
    /// The sampling settings the job and the command line asked for.
    #[serde(skip_serializing_if = "serde_json::Value::is_null")]
    pub(super) sampling: serde_json::Value,
    /// The grader, when one judged the answers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) grader: Option<String>,
    pub(super) summary: Summary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) comparison: Option<Comparison>,
    pub(super) verdict: Verdict,
    pub(super) cases: Vec<CaseResult>,
}

/// The bar an evaluation has to meet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Bar {
    /// The lowest pass rate that passes, when there is one.
    pub(super) fail_under: Option<f64>,
    /// The largest fall from the baseline that passes.
    pub(super) max_drop: f64,
}

/// `cases` as they would stand had every run the provider failed passed
/// instead, and how many such runs there were. `None` when there were none.
///
/// A run that ended at the provider says nothing about the answers, so a
/// bar that only these runs put out of reach was not missed by the job.
pub(super) fn had_the_provider_held(cases: &[CaseResult]) -> Option<(Vec<CaseResult>, usize)> {
    let provider = crate::cli::error::FailureClass::Provider.name();
    let lost = |trial: &&TrialResult| {
        trial
            .error
            .as_ref()
            .is_some_and(|error| error.kind == provider)
    };
    let total: usize = cases
        .iter()
        .map(|case| case.trials.iter().filter(lost).count())
        .sum();
    if total == 0 {
        return None;
    }
    let best = cases
        .iter()
        .map(|case| {
            let passed = case.passed + case.trials.iter().filter(lost).count();
            CaseResult {
                id: case.id.clone(),
                passed,
                pass_rate: rate(passed, case.trials.len()),
                trials: case.trials.clone(),
            }
        })
        .collect();
    Some((best, total))
}

/// Whether the bar was met, and each way it was not.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct Verdict {
    pub(super) passed: bool,
    /// Set when the bar was missed and the runs the provider failed could
    /// account for all of it: had they passed, the bar would have been met.
    /// The run then shows an outage, not worse answers. Also set when the
    /// evaluation was interrupted.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) undecided: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) reasons: Vec<String>,
}

impl Verdict {
    /// Holds `summary`, and `comparison` when there is one, against `bar`.
    pub(super) fn of(summary: &Summary, comparison: Option<&Comparison>, bar: Bar) -> Self {
        let mut reasons = Vec::new();
        if let Some(floor) = bar.fail_under {
            if summary.pass_rate < floor - TOLERANCE {
                reasons.push(format!(
                    "the pass rate is {}, under the {} asked for",
                    percent(summary.pass_rate),
                    percent(floor)
                ));
            }
        }
        if let Some(comparison) = comparison {
            if -comparison.change > bar.max_drop + TOLERANCE {
                reasons.push(format!(
                    "the pass rate fell {} from the baseline ({} to {}), more than the {} \
                     allowed",
                    points(-comparison.change),
                    percent(comparison.baseline_pass_rate),
                    percent(comparison.pass_rate),
                    points(bar.max_drop)
                ));
            }
        }
        Self {
            passed: reasons.is_empty(),
            undecided: false,
            reasons,
        }
    }

    /// No verdict: the evaluation was ended with `done` of its `planned`
    /// trials finished.
    pub(super) fn interrupted(done: usize, planned: usize) -> Self {
        Self {
            passed: false,
            undecided: true,
            reasons: vec![format!(
                "it was stopped with {done} of {planned} trials finished"
            )],
        }
    }

    /// This verdict, left undecided: `lost` runs failed at the provider,
    /// and with them passing the bar would have been met.
    #[must_use]
    pub(super) fn left_undecided(mut self, lost: usize) -> Self {
        self.undecided = true;
        self.reasons.push(format!(
            "{lost} of the trials failed at the provider, and had they passed the bar would \
             have been met, so this run does not show worse answers"
        ));
        self
    }
}

/// `0.9` as `90.0%`.
pub(super) fn percent(rate: f64) -> String {
    format!("{:.1}%", rate * 100.0)
}

/// A difference between two rates: `0.05` as `5.0 points`.
pub(super) fn points(difference: f64) -> String {
    format!("{:.1} points", difference * 100.0)
}

fn rate(passed: usize, of: usize) -> f64 {
    if of == 0 {
        return 0.0;
    }
    count(passed) / count(of)
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / count(values.len())
}

/// How far a pass rate can be trusted, in words, for `eval`'s report and
/// the chat's `/again` alike. `None` when nothing can be said.
///
/// A standard error computed from the runs is zero when all of them went
/// one way, and "0.0 points" after five runs reads as certainty. So at
/// the two ends the standard error is not shown. What is shown is how far
/// from the end the true rate can still be: the Wilson 95% bound for
/// `units` independent observations that all agreed. Five passes of five
/// are consistent with a true rate of 57%.
pub(crate) fn trust(
    passed: usize,
    of: usize,
    (units, unit): (usize, &str),
    standard_error: Option<f64>,
) -> Option<String> {
    if of == 0 || units == 0 {
        return None;
    }
    let doubt = if passed == of {
        Doubt::AsLowAs(rate::as_low_as(units))
    } else if passed == 0 {
        Doubt::AsHighAs(rate::as_high_as(units))
    } else {
        Doubt::StandardError(standard_error?)
    };
    Some(doubted(doubt, (units, unit)))
}

/// The same for a doubt that is known, in the words of a report.
pub(crate) fn doubted(doubt: Doubt, (units, unit): (usize, &str)) -> String {
    match doubt {
        Doubt::StandardError(error) => format!("standard error {:.1} points", error * 100.0),
        Doubt::AsLowAs(low) => format!(
            "{units} {unit}: the true rate may be as low as {:.0}%",
            low * 100.0
        ),
        Doubt::AsHighAs(high) => format!(
            "{units} {unit}: the true rate may be as high as {:.0}%",
            high * 100.0
        ),
    }
}

/// The standard error of the mean of `values`: their sample deviation over
/// the root of how many there are. `None` with fewer than two.
fn standard_error(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let mean = mean(values);
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / count(values.len() - 1);
    Some((variance / count(values.len())).sqrt())
}

/// A count as a float. Counts here are numbers of cases and trials.
fn count(n: usize) -> f64 {
    u32::try_from(n).map_or(f64::from(u32::MAX), f64::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rate_at_either_end_says_how_far_off_it_may_be_and_not_zero_error() {
        // Between the ends, the standard error as it was computed.
        assert_eq!(
            trust(2, 4, (2, "cases"), Some(0.5)).as_deref(),
            Some("standard error 50.0 points")
        );
        assert_eq!(trust(2, 4, (1, "trials"), None), None);
        // At the ends a computed error of zero is not shown.
        assert_eq!(
            trust(24, 24, (12, "cases"), Some(0.0)).as_deref(),
            Some("12 cases: the true rate may be as low as 76%")
        );
        assert_eq!(
            trust(0, 5, (5, "runs"), Some(0.0)).as_deref(),
            Some("5 runs: the true rate may be as high as 43%")
        );
        assert_eq!(trust(0, 0, (0, "runs"), None), None);
    }

    fn trial(number: usize, passed: bool) -> TrialResult {
        TrialResult {
            trial: number,
            passed,
            failures: Vec::new(),
            error: None,
            answer: None,
            record: None,
            duration_ms: 100 * u64::try_from(number).expect("a small number"),
            input_tokens: 10,
            cache_read_tokens: 30,
            cache_creation_tokens: 3,
            output_tokens: 5,
            cost_microusd: Some(2_000),
            tool_calls: Vec::new(),
            history_shortened: false,
            cut_off: false,
        }
    }

    /// A case that passed `passed` of `of` trials.
    fn case(id: &str, passed: usize, of: usize) -> CaseResult {
        let scored = (1..=of)
            .map(|number| Scored {
                case: 0,
                result: trial(number, number <= passed),
            })
            .collect();
        by_case(&[id.to_string()], scored).remove(0)
    }

    fn baseline(cases: &[(&str, f64)]) -> Baseline {
        Baseline {
            schema_version: RESULTS_SCHEMA_VERSION,
            interrupted: false,
            dataset: dataset("same"),
            cases: cases
                .iter()
                .map(|(id, pass_rate)| BaselineCase {
                    id: (*id).to_string(),
                    pass_rate: *pass_rate,
                })
                .collect(),
        }
    }

    fn dataset(digest: &str) -> DatasetInfo {
        DatasetInfo {
            path: "cases.jsonl".to_string(),
            blake3: digest.to_string(),
            cases: 2,
        }
    }

    fn close(left: f64, right: f64) -> bool {
        (left - right).abs() < 1e-9
    }

    /// `case`, with its failed trials ended by a failure of class `kind`.
    fn failing_with(mut case: CaseResult, kind: &str) -> CaseResult {
        for trial in case.trials.iter_mut().filter(|trial| !trial.passed) {
            trial.error = Some(TrialError {
                kind: kind.to_string(),
                message: "it failed".to_string(),
            });
        }
        case
    }

    const EVERY_TRIAL: Bar = Bar {
        fail_under: Some(1.0),
        max_drop: 0.0,
    };

    #[test]
    fn runs_the_provider_failed_are_counted_as_passes_to_see_what_they_cost() {
        let cases = [failing_with(case("a", 1, 3), "provider"), case("b", 2, 2)];

        let (best, lost) = had_the_provider_held(&cases).expect("the provider failed two runs");

        assert_eq!(lost, 2);
        assert_eq!(best[0].passed, 3);
        assert!(close(best[0].pass_rate, 1.0));
        assert_eq!(best[1].passed, 2);
        // The trials themselves are left as they ran.
        assert_eq!(best[0].trials, cases[0].trials);
    }

    #[test]
    fn only_the_providers_failures_are_set_aside() {
        // A wrong answer, a run stopped at its limit and a missing
        // structured answer are all the job's own doing.
        let cases = [
            case("wrong", 0, 2),
            failing_with(case("limit", 0, 2), "limit_reached"),
            failing_with(case("silent", 0, 2), "no_answer"),
        ];

        assert_eq!(had_the_provider_held(&cases), None);
    }

    #[test]
    fn a_bar_missed_only_by_provider_failures_is_left_undecided() {
        let cases = [failing_with(case("a", 1, 3), "provider"), case("b", 2, 2)];
        let missed = Verdict::of(&Summary::of(&cases), None, EVERY_TRIAL);
        assert!(!missed.passed);
        let (best, lost) = had_the_provider_held(&cases).expect("the provider failed runs");
        assert!(Verdict::of(&Summary::of(&best), None, EVERY_TRIAL).passed);

        let verdict = missed.left_undecided(lost);

        assert!(!verdict.passed);
        assert!(verdict.undecided);
        assert_eq!(verdict.reasons.len(), 2);
        assert!(
            verdict.reasons[1].starts_with("2 of the trials failed at the provider"),
            "{:?}",
            verdict.reasons
        );
    }

    #[test]
    fn a_bar_still_missed_with_the_provider_excused_is_a_failed_evaluation() {
        // One run was lost to the provider, and another answer was wrong.
        let cases = [failing_with(case("a", 1, 2), "provider"), case("b", 1, 2)];
        let (best, _) = had_the_provider_held(&cases).expect("the provider failed a run");

        assert!(!Verdict::of(&Summary::of(&best), None, EVERY_TRIAL).passed);
    }

    #[test]
    fn an_undecided_verdict_says_so_in_the_results_and_a_decided_one_does_not() {
        let cases = [case("a", 0, 1)];
        let missed = Verdict::of(&Summary::of(&cases), None, EVERY_TRIAL);

        let decided = serde_json::to_value(&missed).expect("it serializes");
        let undecided = serde_json::to_value(missed.left_undecided(1)).expect("it serializes");

        assert_eq!(decided.get("undecided"), None);
        assert_eq!(undecided["undecided"], true);
    }

    #[test]
    fn trials_are_grouped_under_their_cases_in_dataset_order() {
        let ids = ["a".to_string(), "b".to_string()];
        let scored = vec![
            Scored {
                case: 1,
                result: trial(2, false),
            },
            Scored {
                case: 0,
                result: trial(1, true),
            },
            Scored {
                case: 1,
                result: trial(1, true),
            },
        ];

        let cases = by_case(&ids, scored);

        assert_eq!(cases[0].id, "a");
        assert_eq!(cases[0].passed, 1);
        assert!(close(cases[0].pass_rate, 1.0));
        assert_eq!(cases[1].id, "b");
        let numbers: Vec<usize> = cases[1].trials.iter().map(|trial| trial.trial).collect();
        assert_eq!(numbers, [1, 2]);
        assert!(close(cases[1].pass_rate, 0.5));
    }

    #[test]
    fn the_summary_counts_trials_and_averages_the_cases() {
        let cases = [case("a", 4, 4), case("b", 2, 4)];

        let summary = Summary::of(&cases);

        assert_eq!(summary.cases, 2);
        assert_eq!(summary.trials, 8);
        assert_eq!(summary.passed, 6);
        assert_eq!(summary.errors, 0);
        assert!(close(summary.pass_rate, 0.75));
        // Two cases at 1.0 and 0.5: deviation 0.3536, over the root of two.
        assert!(close(summary.pass_rate_stderr.expect("two cases"), 0.25));
        assert_eq!(summary.input_tokens, 80);
        assert_eq!(summary.cache_read_tokens, 240);
        assert_eq!(summary.cache_creation_tokens, 24);
        assert_eq!(summary.output_tokens, 40);
        assert!(close(
            summary.cost_usd.expect("every trial is priced"),
            0.016
        ));
        assert_eq!(
            summary.duration_ms,
            Spread {
                mean: 250,
                p50: 200,
                p95: 400
            }
        );
    }

    #[test]
    fn a_trial_keeps_the_cached_input_it_was_given() {
        let json = serde_json::to_value(trial(1, true)).expect("a trial serializes");

        assert_eq!(json["input_tokens"], 10);
        assert_eq!(json["cache_read_tokens"], 30);
        assert_eq!(json["cache_creation_tokens"], 3);
    }

    #[test]
    fn a_trial_written_before_cache_counts_reads_back_with_none_cached() {
        let older = serde_json::json!({
            "trial": 1,
            "passed": true,
            "duration_ms": 100,
            "input_tokens": 10,
            "output_tokens": 5,
            "cost_microusd": null,
        });

        let read: TrialResult = serde_json::from_value(older).expect("an older trial reads");

        assert_eq!(read.input_tokens, 10);
        assert_eq!(read.cache_read_tokens, 0);
        assert_eq!(read.cache_creation_tokens, 0);
    }

    #[test]
    fn one_case_has_no_error_bar_and_an_unpriced_trial_leaves_no_total() {
        let mut only = case("a", 1, 2);
        only.trials[1].cost_microusd = None;

        let summary = Summary::of(&[only]);

        assert_eq!(summary.pass_rate_stderr, None);
        assert_eq!(summary.cost_usd, None);
    }

    #[test]
    fn a_comparison_pairs_the_cases_both_runs_have() {
        let before = baseline(&[("a", 1.0), ("b", 1.0), ("gone", 1.0)]);
        let cases = [case("a", 4, 4), case("b", 2, 4), case("new", 0, 4)];

        let comparison = Comparison::between("old.json", &before, &dataset("other"), &cases)
            .expect("two cases are shared");

        assert_eq!(comparison.shared_cases, 2);
        assert!(close(comparison.baseline_pass_rate, 1.0));
        assert!(close(comparison.pass_rate, 0.75));
        assert!(close(comparison.change, -0.25));
        // Differences 0 and -0.5: deviation 0.3536, over the root of two.
        assert!(close(
            comparison.change_stderr.expect("two shared cases"),
            0.25
        ));
        let [low, high] = comparison.change_interval_95.expect("two shared cases");
        assert!(close(low, -0.74) && close(high, 0.24), "{low} {high}");
        assert_eq!(comparison.regressed.len(), 1);
        assert_eq!(comparison.regressed[0].id, "b");
        assert!(comparison.improved.is_empty());
        assert_eq!(comparison.only_in_baseline, ["gone"]);
        assert_eq!(comparison.only_in_this_run, ["new"]);
        assert!(comparison.dataset_changed);
    }

    #[test]
    fn runs_with_no_case_in_common_cannot_be_compared() {
        let before = baseline(&[("x", 1.0)]);

        assert_eq!(
            Comparison::between("old.json", &before, &dataset("same"), &[case("a", 1, 1)]),
            None
        );
    }

    #[test]
    fn the_bar_is_a_floor_and_a_largest_fall() {
        let cases = [case("a", 4, 4), case("b", 2, 4)];
        let summary = Summary::of(&cases);
        let before = baseline(&[("a", 1.0), ("b", 1.0)]);
        let comparison = Comparison::between("old.json", &before, &dataset("same"), &cases);
        let bar = |fail_under, max_drop| Bar {
            fail_under,
            max_drop,
        };

        // 75% meets a floor of 75% and a fall of 25 points is allowed 25.
        assert!(Verdict::of(&summary, comparison.as_ref(), bar(Some(0.75), 0.25)).passed);

        let verdict = Verdict::of(&summary, comparison.as_ref(), bar(Some(0.8), 0.1));
        assert!(!verdict.passed);
        assert_eq!(
            verdict.reasons,
            [
                "the pass rate is 75.0%, under the 80.0% asked for",
                "the pass rate fell 25.0 points from the baseline (100.0% to 75.0%), more \
                 than the 10.0 points allowed",
            ]
        );

        // With no floor and no baseline there is nothing to miss.
        assert!(Verdict::of(&summary, None, bar(None, 0.0)).passed);
    }

    #[test]
    fn a_run_that_got_better_passes_any_allowed_fall() {
        let cases = [case("a", 4, 4)];
        let before = baseline(&[("a", 0.5)]);
        let comparison = Comparison::between("old.json", &before, &dataset("same"), &cases);

        let verdict = Verdict::of(
            &Summary::of(&cases),
            comparison.as_ref(),
            Bar {
                fail_under: None,
                max_drop: 0.0,
            },
        );

        assert!(verdict.passed);
        assert_eq!(comparison.expect("one shared case").improved[0].id, "a");
    }
}
