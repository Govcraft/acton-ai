//! The evaluation as a person reads it at a terminal.

use super::results::{percent, CaseResult, Comparison, Results, Summary};
use super::trial::seconds;
use crate::accounting::pricing::Usd;
use std::fmt::Write as _;

/// How wide a failure reason may run before it is cut.
const REASON_WIDTH: usize = 100;

/// Renders `results` as the text `eval` prints without `--json`.
pub(super) fn render(results: &Results, results_file: Option<&str>) -> String {
    let mut text = String::new();
    let summary = &results.summary;
    let model = results.provider["model"]
        .as_str()
        .unwrap_or("default model");
    let provider = results.provider["name"].as_str().unwrap_or("default");
    let _ = writeln!(
        text,
        "eval {}: {} cases x {} trials on {provider} ({model})\n",
        results.job, results.dataset.cases, results.trials_per_case
    );

    let width = results
        .cases
        .iter()
        .map(|case| case.id.chars().count())
        .max()
        .unwrap_or(0)
        .min(40);
    for case in &results.cases {
        let mark = if case.passed == case.trials.len() {
            "PASS"
        } else {
            "FAIL"
        };
        let _ = write!(
            text,
            "  {mark}  {:<width$}  {}/{}",
            case.id,
            case.passed,
            case.trials.len()
        );
        if let Some(reason) = first_reason(case) {
            let _ = write!(text, "  {reason}");
        }
        text.push('\n');
    }

    if results.interrupted {
        let _ = writeln!(
            text,
            "\nStopped early. These are the trials that had finished, not a full run."
        );
    }
    let _ = write!(
        text,
        "\n{} of {} trials passed, pass rate {}",
        summary.passed,
        summary.trials,
        percent(summary.pass_rate)
    );
    // Cases are the independent observations when there are several;
    // with one case, its trials are.
    let units = if summary.cases > 1 {
        (summary.cases, "cases")
    } else {
        (summary.trials, "trials")
    };
    if let Some(trust) = super::results::trust(
        summary.passed,
        summary.trials,
        units,
        summary.pass_rate_stderr,
    ) {
        let _ = write!(text, " ({trust})");
    }
    text.push('\n');
    if summary.errors > 0 {
        let _ = writeln!(
            text,
            "{} trials did not finish and are counted as failed",
            summary.errors
        );
    }
    if summary.history_shortened > 0 {
        let _ = writeln!(
            text,
            "{} not sent all of the case's history: it did not fit the model's context window",
            match summary.history_shortened {
                1 => "1 trial was".to_string(),
                count => format!("{count} trials were"),
            }
        );
    }
    if summary.cut_off > 0 {
        let _ = writeln!(
            text,
            "{} complete: the token limit (max_tokens) was reached",
            match summary.cut_off {
                1 => "1 trial's answer is not".to_string(),
                count => format!("{count} trials' answers are not"),
            }
        );
    }
    text.push_str(&tokens(summary));
    if let Some(cost) = summary.cost_usd {
        let _ = write!(text, ", cost {}", Usd::from_dollars(cost));
    }
    let _ = writeln!(
        text,
        ", trial time {} median, {} p95",
        seconds(summary.duration_ms.p50),
        seconds(summary.duration_ms.p95)
    );

    if let Some(comparison) = &results.comparison {
        compared(&mut text, comparison);
    }
    if let Some(file) = results_file {
        let _ = writeln!(text, "results: {file}");
    }
    text
}

/// The tokens every trial used, named as `results.json` names them.
/// A prompt cache's reads and writes appear only when there were any.
fn tokens(summary: &Summary) -> String {
    let mut text = format!("tokens {} in", summary.input_tokens);
    for (count, label) in [
        (summary.cache_read_tokens, "cache read"),
        (summary.cache_creation_tokens, "cache write"),
    ] {
        if count > 0 {
            let _ = write!(text, ", {count} {label}");
        }
    }
    let _ = write!(text, ", {} out", summary.output_tokens);
    text
}

/// The first thing that went wrong in a case, with a count of the rest.
fn first_reason(case: &CaseResult) -> Option<String> {
    let mut reasons = case.trials.iter().flat_map(|trial| {
        trial
            .error
            .iter()
            .map(|error| format!("{}: {}", error.kind, error.message))
            .chain(trial.failures.iter().cloned())
    });
    let first = reasons.next()?;
    let more = reasons.count();
    let mut shown: String = first.chars().take(REASON_WIDTH).collect();
    if first.chars().count() > REASON_WIDTH {
        shown.push_str("...");
    }
    if more > 0 {
        let _ = write!(shown, " (+{more} more)");
    }
    Some(shown)
}

fn compared(text: &mut String, comparison: &Comparison) {
    let _ = write!(
        text,
        "baseline {}: {} then, {} now over {} shared cases, change {}",
        comparison.baseline,
        percent(comparison.baseline_pass_rate),
        percent(comparison.pass_rate),
        comparison.shared_cases,
        signed(comparison.change)
    );
    if let Some([low, high]) = comparison.change_interval_95 {
        let _ = write!(text, " (95% interval {} to {})", signed(low), signed(high));
    }
    text.push('\n');
    for (label, moved) in [
        ("regressed", &comparison.regressed),
        ("improved", &comparison.improved),
    ] {
        for case in moved {
            let _ = writeln!(
                text,
                "  {label}: {} {} then, {} now",
                case.id,
                percent(case.baseline),
                percent(case.now)
            );
        }
    }
    for (label, ids) in [
        ("only in the baseline", &comparison.only_in_baseline),
        ("only in this run", &comparison.only_in_this_run),
    ] {
        if !ids.is_empty() {
            let _ = writeln!(text, "  {label}: {}", ids.join(", "));
        }
    }
    if comparison.dataset_changed {
        let _ = writeln!(text, "  the dataset file has changed since the baseline");
    }
}

/// A change in a rate, with its direction: `-0.05` as `-5.0 points`.
fn signed(change: f64) -> String {
    format!("{:+.1} points", change * 100.0)
}

#[cfg(test)]
mod tests {
    use super::super::results::{
        by_case, Bar, Baseline, BaselineCase, DatasetInfo, Scored, Summary, TrialError,
        TrialResult, Verdict, RESULTS_SCHEMA_VERSION,
    };
    use super::*;
    use serde_json::json;

    fn trial(number: usize, failure: Option<&str>) -> TrialResult {
        TrialResult {
            trial: number,
            passed: failure.is_none(),
            failures: failure.into_iter().map(str::to_string).collect(),
            error: None,
            answer: Some("an answer".to_string()),
            record: None,
            duration_ms: 1200,
            input_tokens: 100,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
            output_tokens: 20,
            cost_microusd: Some(1_500),
            tool_calls: Vec::new(),
            history_shortened: false,
            cut_off: false,
        }
    }

    fn results() -> Results {
        let ids = ["refund".to_string(), "cancel".to_string()];
        let mut broken = trial(2, None);
        broken.passed = false;
        broken.error = Some(TrialError {
            kind: "provider".to_string(),
            message: "the request failed".to_string(),
        });
        let scored = vec![
            Scored {
                case: 0,
                result: trial(1, None),
            },
            Scored {
                case: 0,
                result: trial(2, None),
            },
            Scored {
                case: 1,
                result: trial(1, Some("the answer does not contain \"cancelled\"")),
            },
            Scored {
                case: 1,
                result: broken,
            },
        ];
        let cases = by_case(&ids, scored);
        let summary = Summary::of(&cases);
        let dataset = DatasetInfo {
            path: "cases.jsonl".to_string(),
            blake3: "now".to_string(),
            cases: 2,
        };
        let baseline = Baseline {
            schema_version: RESULTS_SCHEMA_VERSION,
            interrupted: false,
            dataset: DatasetInfo {
                blake3: "then".to_string(),
                ..dataset.clone()
            },
            cases: vec![
                BaselineCase {
                    id: "refund".to_string(),
                    pass_rate: 1.0,
                },
                BaselineCase {
                    id: "cancel".to_string(),
                    pass_rate: 1.0,
                },
            ],
        };
        let comparison = Comparison::between("old/results.json", &baseline, &dataset, &cases);
        let verdict = Verdict::of(
            &summary,
            comparison.as_ref(),
            Bar {
                fail_under: None,
                max_drop: 0.0,
            },
        );
        Results {
            schema_version: RESULTS_SCHEMA_VERSION,
            interrupted: false,
            acton_ai_version: "0.0.0",
            job: "support".to_string(),
            started_at: "2026-12-25T00:00:00Z".to_string(),
            duration_ms: 5000,
            dataset,
            trials_per_case: 2,
            concurrency: 1,
            provider: json!({ "name": "local", "model": "scripted" }),
            sampling: serde_json::Value::Null,
            grader: None,
            summary,
            comparison,
            verdict,
            cases,
        }
    }

    #[test]
    fn trials_that_were_not_sent_their_whole_history_are_counted() {
        let mut results = results();
        results.cases[0].trials[1].history_shortened = true;
        results.summary = Summary::of(&results.cases);
        let text = render(&results, None);
        let said = "1 trial was not sent all of the case's history";
        assert!(text.contains(said), "{text}");
    }

    #[test]
    fn trials_that_reached_their_token_limit_are_counted() {
        let mut results = results();
        for trial in &mut results.cases[0].trials {
            trial.cut_off = true;
        }
        results.summary = Summary::of(&results.cases);
        let text = render(&results, None);
        assert!(
            text.contains("2 trials' answers are not complete"),
            "{text}"
        );
    }

    #[test]
    fn the_report_reads_from_cases_to_totals_to_the_baseline() {
        let text = render(&results(), Some("out/results.json"));

        assert_eq!(
            text,
            "eval support: 2 cases x 2 trials on local (scripted)\n\
             \n\
             \x20 PASS  refund  2/2\n\
             \x20 FAIL  cancel  0/2  the answer does not contain \"cancelled\" (+1 more)\n\
             \n\
             2 of 4 trials passed, pass rate 50.0% (standard error 50.0 points)\n\
             1 trials did not finish and are counted as failed\n\
             tokens 400 in, 80 out, cost $0.0060, trial time 1.2s median, 1.2s p95\n\
             baseline old/results.json: 100.0% then, 50.0% now over 2 shared cases, change \
             -50.0 points (95% interval -148.0 points to +48.0 points)\n\
             \x20 regressed: cancel 100.0% then, 0.0% now\n\
             \x20 the dataset file has changed since the baseline\n\
             results: out/results.json\n"
        );
    }

    #[test]
    fn cached_input_is_counted_beside_uncached_input() {
        let mut summary = results().summary;
        summary.cache_read_tokens = 1_200;
        summary.cache_creation_tokens = 300;

        assert_eq!(
            tokens(&summary),
            "tokens 400 in, 1200 cache read, 300 cache write, 80 out"
        );
    }

    #[test]
    fn only_the_cache_traffic_there_was_is_named() {
        let mut summary = results().summary;
        summary.cache_read_tokens = 1_200;

        assert_eq!(tokens(&summary), "tokens 400 in, 1200 cache read, 80 out");
    }

    #[test]
    fn a_cost_under_a_ten_thousandth_of_a_dollar_is_not_shown_as_free() {
        let mut results = results();
        results.summary.cost_usd = Some(0.000_012);

        let text = render(&results, None);

        assert!(text.contains(", cost $0.000012, "), "{text}");
    }

    #[test]
    fn a_long_reason_is_cut() {
        let mut results = results();
        results.cases[1].trials[0].failures = vec!["x".repeat(300)];

        let text = render(&results, None);

        let line = text
            .lines()
            .find(|line| line.contains("cancel"))
            .expect("the case has a line");
        assert!(line.contains(&format!("{}...", "x".repeat(100))), "{line}");
        assert!(!line.contains(&"x".repeat(101)), "{line}");
    }
}
