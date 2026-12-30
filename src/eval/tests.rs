//! Tests of the numbers, the bar and the files.

use std::path::{Path, PathBuf};

use super::compare::{Baseline, BaselineCase, Comparison};
use super::results::{
    by_case, CaseResult, DatasetInfo, RanAs, Scored, Spread, Summary, TrialResult,
};
use super::verdict::Judged;
use super::*;
use crate::error::{ActonAIError, ActonAIErrorKind, FailureClass};
use crate::prelude::BudgetScope;
use crate::record::AnsweredBy;
use crate::types::EvalId;
use serde_json::json;

fn trial(number: usize, passed: bool) -> TrialResult {
    TrialResult {
        trial: number,
        passed,
        failures: Vec::new(),
        error: None,
        answer: None,
        record: None,
        not_sent: false,
        duration_ms: 100 * u64::try_from(number).expect("a small number"),
        input_tokens: 10,
        cache_read_tokens: 30,
        cache_creation_tokens: 3,
        output_tokens: 5,
        cost_microusd: Some(2_000),
        at_least_microusd: None,
        unreported: 0,
        tool_calls: Vec::new(),
        history_shortened: false,
        cut_off: false,
        answered_by: Vec::new(),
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
        name: "old.json".to_string(),
        dataset: dataset("same"),
        cases: cases
            .iter()
            .map(|(id, pass_rate)| BaselineCase {
                id: (*id).to_string(),
                pass_rate: *pass_rate,
                trials_passed: Vec::new(),
                trials_excused: Vec::new(),
            })
            .collect(),
        stand_ins: Vec::new(),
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
            waits: 0,
        });
    }
    case
}

fn judged(cases: &[CaseResult], bar: Bar, before: Option<&Baseline>) -> Judged {
    Judged::of(&dataset("same"), cases, bar, before)
}

fn verdict(cases: &[CaseResult], bar: Bar) -> Verdict {
    judged(cases, bar, None).verdict
}

fn said(verdict: &Verdict) -> Vec<String> {
    verdict.reasons.iter().map(ToString::to_string).collect()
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

    let comparison =
        Comparison::between(&before, &dataset("other"), &cases).expect("two cases are shared");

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
    // The baseline has rates and no trials, so nobody can say.
    assert_eq!(comparison.change_by_chance, None);
    assert!(!comparison.is_shown());
}

/// Compares runs of the same cases. Each case is how many of its trials
/// passed, the first ones, out of how many: in the earlier run, then now.
fn change_of(cases: &[[(usize, usize); 2]]) -> Comparison {
    let run = |at: usize| -> Vec<CaseResult> {
        let numbered = cases.iter().enumerate();
        numbered
            .map(|(id, runs)| case(&id.to_string(), runs[at].0, runs[at].1))
            .collect()
    };
    let mut before = EvalResults::read(&saved("later.json")).expect("the results read");
    before.cases = run(0);
    let before = Baseline::of("old.json", &before).expect("it ran whole");
    Comparison::between(&before, &dataset("same"), &run(1)).expect("they share cases")
}

#[test]
fn a_change_is_shown_only_when_enough_cases_changed_the_same_way() {
    // Every case got better, so the interval has no width: it leaves out
    // zero with five cases as it does with six.
    let few = change_of(&[[(0, 4), (4, 4)]; 5]);
    assert_eq!(few.change_interval_95, Some([1.0, 1.0]));
    assert_eq!(few.change_by_chance, Some(0.0625));
    assert!(!few.is_shown());
    let enough = change_of(&[[(0, 4), (4, 4)]; 6]);
    assert_eq!(enough.change_by_chance, Some(0.03125));
    assert_eq!(enough.trials_compared, None);
    assert!(enough.is_shown());
    assert!(!change_of(&[[(4, 4), (4, 4)]; 6]).is_shown());

    // Files written before 0.45 have no such field and claim nothing.
    let mut older = serde_json::to_value(enough).expect("it serializes");
    let fields = older.as_object_mut().expect("an object");
    fields.remove("change_by_chance").expect("it was there");
    let older: Comparison = serde_json::from_value(older).expect("it reads");
    assert_eq!(older.change_by_chance, None);
    assert!(!older.is_shown());
}

#[test]
fn an_outage_is_never_shown_as_a_change() {
    let compared = |before: &[CaseResult], now: &[CaseResult]| {
        let mut run = EvalResults::read(&saved("later.json")).expect("the results read");
        run.cases = before.to_vec();
        let before = Baseline::of("old.json", &run).expect("it ran whole");
        Comparison::between(&before, &dataset("same"), now).expect("they share cases")
    };
    let cases = |passed: usize| -> Vec<CaseResult> {
        (0..6).map(|id| case(&id.to_string(), passed, 4)).collect()
    };
    let failing = |passed: usize, kind: &str| -> Vec<CaseResult> {
        let cases = cases(passed).into_iter();
        cases.map(|case| failing_with(case, kind)).collect()
    };

    // One of four passed and the others were not judged, at one time or the
    // other. The change goes by the one, and the bar by all four.
    for kind in ["provider", "grader", "sign_in_required"] {
        let down_now = compared(&cases(4), &failing(1, kind));
        assert!(close(down_now.change, 0.0));
        assert!(close(down_now.for_the_bar().change, -0.75));
        assert_eq!(down_now.compared_cases(), 6);
        assert!(down_now.regressed.is_empty());
        assert_eq!(down_now.change_by_chance, Some(1.0));
        let down_before = compared(&failing(1, kind), &cases(4));
        assert!(close(down_before.change, 0.0));
        assert!(close(down_before.for_the_bar().change, 0.75));
        assert_eq!(down_before.change_by_chance, Some(1.0));
        // Failures of the run that did better don't help the other one.
        assert!(compared(&failing(2, kind), &cases(0)).is_shown());
        assert!(!compared(&failing(2, kind), &cases(2)).is_shown());
    }
    // A model that said nothing was wrong.
    let silent = compared(&cases(4), &failing(1, "no_answer"));
    assert!(silent.is_shown());
    assert_eq!(silent.counted_as_failed, None);
    assert!(compared(&cases(4), &cases(1)).is_shown());
}

#[test]
fn a_case_judged_in_one_run_only_is_not_compared_and_the_bar_counts_it() {
    let down = || failing_with(case("b", 0, 2), "provider");
    let before = |cases: Vec<CaseResult>| {
        let mut run = EvalResults::read(&saved("later.json")).expect("the results read");
        run.cases = cases;
        Baseline::of("old.json", &run).expect("it ran whole")
    };
    let steady = before(vec![case("a", 1, 2), case("b", 2, 2)]);
    let now = [case("a", 1, 2), down()];

    let held = judged(&now, Bar::default().max_drop(0.1), Some(&steady));

    let comparison = held.comparison.expect("they share cases");
    assert_eq!(
        (comparison.shared_cases, comparison.compared_cases()),
        (2, 1)
    );
    assert_eq!((comparison.pass_rate, comparison.change), (0.5, 0.0));
    // What passes is what passed before: 75% then and 25% now.
    let counted = comparison.for_the_bar();
    assert!(close(counted.baseline_pass_rate, 0.75) && close(counted.pass_rate, 0.25));
    assert!(!held.verdict.passed);
    assert!(held.verdict.undecided);
    assert!(said(&held.verdict)[0].contains("fell 50.0 points from the baseline (75.0% to 25.0%)"));

    // Nothing is left when the runs were down for different cases.
    let before = before(vec![down(), case("a", 2, 2)]);
    let now = [failing_with(case("a", 0, 2), "provider"), case("b", 2, 2)];
    let nothing = Comparison::between(&before, &dataset("same"), &now).expect("they share cases");
    assert_eq!((nothing.shared_cases, nothing.compared_cases()), (2, 0));
    assert_eq!((nothing.change, nothing.change_stderr), (0.0, None));
    assert!(!nothing.is_shown());
}

#[test]
fn a_file_says_how_many_cases_are_compared_only_when_not_all_are() {
    let whole = change_of(&[[(1, 1), (0, 1)]; 2]);
    let whole = serde_json::to_value(&whole).expect("it serializes");
    assert_eq!(whole.get("judged_cases"), None);
    assert_eq!(whole.get("counted_as_failed"), None);
    let read: Comparison = serde_json::from_value(whole).expect("it reads");
    assert_eq!(read.compared_cases(), 2);
    assert!(close(read.for_the_bar().change, -1.0));
}

#[test]
fn runs_with_other_numbers_of_trials_are_held_to_as_many_of_each() {
    // One trial that passed says as much as ten of which nine did: the
    // first of them passed too. Over all trials every case got worse.
    let one_against_ten = change_of(&[[(1, 1), (9, 10)]; 12]);
    assert!(one_against_ten.change < 0.0);
    assert_eq!(one_against_ten.change_by_chance, Some(1.0));
    assert_eq!(one_against_ten.trials_compared, Some(1));
    assert!(!one_against_ten.is_shown());

    // Where the first trials differ as well, they show it.
    assert!(change_of(&[[(1, 1), (0, 10)]; 6]).is_shown());
    assert!(change_of(&[[(0, 10), (1, 1)]; 6]).is_shown());

    // Eight cases got better in their first two trials and worse over all
    // five. The first two don't show that they got worse.
    let turned = change_of(&[[(1, 2), (2, 5)]; 8]);
    assert!(turned.change < 0.0);
    assert_eq!(turned.change_by_chance, Some(1.0));
}

#[test]
fn a_baseline_file_says_which_trials_passed_when_it_lists_them() {
    let listed = Baseline::read(&saved("earlier.json")).expect("the baseline reads");
    let whole = EvalResults::read(&saved("earlier.json")).expect("the results read");
    let name = listed.name.clone();
    assert_eq!(Some(listed), Baseline::of(name, &whole));

    let read = |trials: &str| {
        let (_dir, path) = written(&format!(
            r#"{{"schemaVersion": 1, "dataset": {{"path": "c", "blake3": "x", "cases": 1}},
                "cases": [{{"id": "a", "pass_rate": 0.5, "trials": {trials}}}]}}"#
        ));
        let mut read = Baseline::read(&path).expect("the baseline reads");
        read.cases.remove(0).trials_passed
    };
    assert_eq!(read(r#"[{"trial": 1}]"#), Vec::<bool>::new());
    // In the order of their numbers, whatever the order in the file.
    let turned = r#"[{"trial": 2, "passed": false}, {"trial": 1, "passed": true}]"#;
    assert_eq!(read(turned), [true, false]);
}

#[test]
fn runs_with_no_case_in_common_cannot_be_compared() {
    let before = baseline(&[("x", 1.0)]);

    assert_eq!(
        Comparison::between(&before, &dataset("same"), &[case("a", 1, 1)]),
        None
    );
}

#[test]
fn a_bar_missed_only_by_provider_failures_is_left_undecided() {
    let cases = [failing_with(case("a", 1, 3), "provider"), case("b", 2, 2)];

    let judged = judged(&cases, Bar::every_trial(), None);

    // The trials themselves are counted as they ran.
    assert_eq!(judged.summary.passed, 3);
    assert_eq!(judged.summary.errors, 2);
    assert!(!judged.verdict.passed);
    assert!(judged.verdict.undecided);
    assert_eq!(
        judged.verdict.reasons[1],
        Missed::NotTheAnswers {
            provider: 2,
            not_sent: 0,
            grader: 0
        }
    );
}

#[test]
fn a_verdict_counts_what_could_not_be_judged_and_what_was_not_sent() {
    let mut down = failing_with(case("a", 1, 4), "provider");
    down.trials[3].not_sent = true;
    let reasons = |cases: &[CaseResult]| said(&judged(cases, Bar::every_trial(), None).verdict);

    assert_eq!(
        reasons(&[down.clone(), case("b", 2, 2)]),
        [
            "3 of 6 trials could not be judged, and every trial has to pass",
            "2 trials failed at the provider, 1 trial was not sent, and had they passed the bar \
             would have been met, so this run does not show worse answers",
        ]
    );
    assert_eq!(
        reasons(&[failing_with(case("a", 0, 1), "provider")]),
        ["the only trial could not be judged: it failed"]
    );
    assert_eq!(
        reasons(&[down, case("b", 1, 2)]),
        ["1 of 6 trials failed, 3 could not be judged, and every trial has to pass"]
    );
}

/// A trial with an answer that a shell's `code` failed.
fn exited(number: usize, code: i32) -> TrialResult {
    TrialResult {
        answer: Some("an answer".to_string()),
        failures: vec![TrialFailure::Grader(GraderFailure::Exited {
            code,
            said: None,
        })],
        ..trial(number, false)
    }
}

/// The results of one case with `trials`, held to every one passing.
fn results_of(trials: Vec<TrialResult>) -> EvalResults {
    let ran = RanAs {
        id: EvalId::new(),
        job: "support".to_string(),
        started_at: "2026-12-27T00:00:00Z".to_string(),
        duration_ms: 1,
        dataset: DatasetInfo {
            cases: 1,
            ..dataset("same")
        },
        trials_per_case: trials.len(),
        concurrency: 1,
        provider: serde_json::Value::Null,
        sampling: serde_json::Value::Null,
        grader: Some("judge".to_string()),
        capped: None,
    };
    let cases = vec![CaseResult::of("a".to_string(), trials)];
    EvalResults::of(ran, cases, Bar::every_trial(), None)
}

#[test]
fn a_grader_that_ran_for_no_answer_is_not_a_worse_model() {
    let results = results_of(vec![exited(1, 127), exited(2, 126)]);

    assert!(results.verdict.undecided, "{:?}", results.verdict);
    assert_eq!(results.summary.errors, 2);
    let trial = &results.cases[0].trials[0];
    let error = trial.error.as_ref().expect("it was not judged");
    assert_eq!(error.kind, "grader");
    assert!(trial.failures.is_empty());
    // There is nothing to hold against the bar, so nothing is said of it.
    let [why] = said(&results.verdict).try_into().expect("one reason");
    let nothing = format!("none of 2 trials could be judged: {}", error.message);
    assert_eq!(why, nothing);
}

fn by(provider: &str, model: &str) -> AnsweredBy {
    let by = json!({ "provider": provider, "model": model });
    serde_json::from_value(by).expect("it reads")
}

/// Trials that these answered, of a job addressed to `first` with `m`.
fn answered(trials: &[&[(&str, &str)]]) -> EvalResults {
    let trials = trials.iter().enumerate().map(|(at, them)| TrialResult {
        answered_by: them.iter().map(|(it, model)| by(it, model)).collect(),
        ..trial(at + 1, true)
    });
    let mut results = results_of(trials.collect());
    results.provider = json!({ "name": "first", "model": "m" });
    results
}

#[test]
fn trials_say_who_answered_in_the_place_of_the_one_asked() {
    let first = ("first", "m");
    let results = answered(&[
        &[first],
        &[first, ("backup", "m")],
        &[("backup", "m")],
        &[("first", "small")],
        &[],
    ]);

    let others = results.stand_ins();
    let counts: Vec<_> = others.iter().map(|it| (it.trials, it.in_part)).collect();
    assert_eq!(counts, [(2, 1), (1, 0)]);
    assert_eq!(others[0].by, by("backup", "m"));
    // The fallback model of the same provider is another model too.
    assert_eq!(others[1].by, by("first", "small"));
    assert!(others.iter().all(|it| it.of == 4), "{others:?}");

    assert!(answered(&[&[first], &[first]]).stand_ins().is_empty());
}

#[test]
fn a_comparison_knows_who_answered_the_earlier_run() {
    let backup: &[(&str, &str)] = &[("backup", "b")];
    let before = answered(&[backup, backup]);
    let folder = tempfile::tempdir().expect("a folder");
    let file = folder.path().join("results.json");
    let mut saved = serde_json::to_value(&before).expect("it is JSON");
    std::fs::write(&file, saved.to_string()).expect("it is written");
    let read = Baseline::read(&file).expect("it reads");
    let now = answered(&[&[("first", "m")], &[("first", "m")]]);

    for baseline in [
        &read,
        &Baseline::of("before", &before).expect("it is whole"),
    ] {
        let comparison = now.compared_with(baseline).expect("they share a case");
        assert_eq!(comparison.baseline_stand_ins, before.stand_ins());
    }

    // A file from before this was kept says nothing of it.
    saved["summary"]
        .as_object_mut()
        .expect("one")
        .remove("answered_by");
    for trial in saved["cases"][0]["trials"].as_array_mut().expect("some") {
        trial.as_object_mut().expect("one").remove("answered_by");
    }
    std::fs::write(&file, saved.to_string()).expect("it is written");
    assert!(Baseline::read(&file)
        .expect("it reads")
        .stand_ins
        .is_empty());
    assert!(EvalResults::read(&file)
        .expect("it reads")
        .stand_ins()
        .is_empty());
}

/// A trial with an answer on which the grader panicked.
fn panicked(number: usize) -> TrialResult {
    TrialResult {
        failures: vec![TrialFailure::Grader(GraderFailure::Panicked {
            said: Some("no JSON".to_string()),
        })],
        ..exited(number, 1)
    }
}

#[test]
fn a_grader_that_panicked_on_every_answer_is_broken_and_on_one_the_answer_is_wrong() {
    // However it broke, it judged none of these.
    let all = results_of(vec![panicked(1), exited(2, 127), exited(3, 126)]);
    let one = results_of(vec![exited(1, 1), panicked(2)]);

    assert!(all.verdict.undecided, "{:?}", all.verdict);
    let error = all.cases[0].trials[0].error.as_ref();
    let error = error.expect("it was not judged");
    assert_eq!(error.kind, "grader");
    assert_eq!(error.message, "the grader panicked: no JSON");
    assert!(!one.verdict.passed && !one.verdict.undecided);
    assert_eq!(one.summary.errors, 0);
}

#[test]
fn a_missing_command_in_one_answer_is_that_answers_failure() {
    let passed = TrialResult {
        answer: Some("an answer".to_string()),
        ..trial(1, true)
    };

    for other in [passed, exited(1, 1)] {
        let results = results_of(vec![other, exited(2, 127)]);

        assert!(!results.verdict.passed && !results.verdict.undecided);
        assert_eq!(results.summary.errors, 0);
        assert_eq!(results.cases[0].trials[1].failures.len(), 1);
    }
}

#[test]
fn an_answer_that_misses_a_check_is_wrong_whatever_became_of_its_grader() {
    let mut wrong = exited(1, 127);
    let check = crate::case::CheckFailure::Missing("5 days".to_string());
    wrong.failures.insert(0, TrialFailure::Check(check));

    let results = results_of(vec![wrong, exited(2, 127)]);

    // The second trial says nothing, and the first alone misses the bar.
    assert_eq!(results.summary.errors, 1);
    assert!(!results.verdict.passed && !results.verdict.undecided);
}

#[test]
fn only_the_providers_failures_are_set_aside() {
    // A wrong answer, a run stopped at its limit and a missing structured
    // answer are all the job's own doing.
    let cases = [
        case("wrong", 0, 2),
        failing_with(case("limit", 0, 2), "limit_reached"),
        failing_with(case("silent", 0, 2), "no_answer"),
    ];

    for case in cases {
        let verdict = verdict(&[case], Bar::every_trial());
        assert!(!verdict.passed && !verdict.undecided, "{verdict:?}");
    }
}

#[test]
fn a_bar_still_missed_with_the_provider_excused_is_a_failed_evaluation() {
    // One run was lost to the provider, and another answer was wrong.
    let cases = [failing_with(case("a", 1, 2), "provider"), case("b", 1, 2)];

    let verdict = verdict(&cases, Bar::every_trial());

    assert!(!verdict.passed);
    assert!(!verdict.undecided);
    assert_eq!(verdict.reasons.len(), 1);
}

#[test]
fn an_undecided_verdict_says_so_in_the_results_and_a_decided_one_does_not() {
    let decided = verdict(&[case("a", 0, 1)], Bar::every_trial());
    let lost = failing_with(case("a", 0, 1), "provider");
    let undecided = verdict(&[lost], Bar::every_trial());

    let decided = serde_json::to_value(&decided).expect("it serializes");
    let undecided = serde_json::to_value(&undecided).expect("it serializes");

    assert_eq!(decided.get("undecided"), None);
    assert_eq!(undecided["undecided"], true);
}

#[test]
fn the_bar_is_a_floor_and_a_largest_fall() {
    let cases = [case("a", 4, 4), case("b", 2, 4)];
    let before = baseline(&[("a", 1.0), ("b", 1.0)]);
    let bar = |floor, drop| Bar::default().fail_under(floor).max_drop(drop);

    // 75% meets a floor of 75% and a fall of 25 points is allowed 25.
    assert!(
        judged(&cases, bar(0.75, 0.25), Some(&before))
            .verdict
            .passed
    );

    let missed = judged(&cases, bar(0.8, 0.1), Some(&before)).verdict;
    assert!(!missed.passed);
    assert_eq!(
        said(&missed),
        [
            "the pass rate is 75.0%, under the 80.0% asked for",
            "the pass rate fell 25.0 points from the baseline (100.0% to 75.0%), more than the \
             10.0 points allowed",
        ]
    );

    // With no floor and no baseline there is nothing to miss.
    assert!(verdict(&cases, Bar::default()).passed);
}

#[test]
fn a_run_that_got_better_passes_any_allowed_fall() {
    let before = baseline(&[("a", 0.5)]);

    let judged = judged(&[case("a", 4, 4)], Bar::default(), Some(&before));

    assert!(judged.verdict.passed);
    let comparison = judged.comparison.expect("one shared case");
    assert_eq!(comparison.improved[0].id, "a");
}

#[test]
fn a_rate_is_trusted_by_its_cases_and_not_by_how_often_they_ran() {
    let interval = |cases: &[CaseResult]| {
        let interval = Summary::of(cases).interval().expect("answers were judged");
        (interval.low, interval.high)
    };

    // Four trials of one case are four observations, of two cases two.
    let one = interval(&[case("a", 4, 4)]);
    let two = interval(&[case("a", 2, 2), case("b", 2, 2)]);
    assert!(two.0 < one.0 && one.0 < 0.6);
    assert_eq!((one.1, two.1), (1.0, 1.0));

    // The cases are all alike here, which leaves no standard error.
    let halves = [case("a", 1, 2), case("b", 1, 2)];
    assert_eq!(Summary::of(&halves).pass_rate_stderr, Some(0.0));
    let (low, high) = interval(&halves);
    assert!(low < 0.1 && high > 0.9, "{low} to {high}");
    assert_eq!(Summary::of(&[]).interval(), None);
}

#[test]
fn an_outage_leaves_the_rate_of_the_judged_answers_as_it_is() {
    let down = |case: CaseResult| {
        let mut case = case;
        for trial in case.trials.iter_mut().filter(|trial| !trial.passed) {
            trial.error = Some(TrialError::of(FailureClass::Provider, "down".to_string()));
            trial.duration_ms = 1;
        }
        case
    };
    // Two of three were judged for `a`, none for `b`, and `c` was wrong once.
    let cases = [
        down(case("a", 2, 3)),
        down(case("b", 0, 3)),
        case("c", 1, 2),
    ];

    let summary = Summary::of(&cases);

    assert_eq!((summary.judged_rate, summary.judged_cases), (Some(0.75), 2));
    assert_eq!(summary.rate_of_judged(), Some(0.75));
    assert!(summary.pass_rate < 0.4, "the bar counts them as not passed");
    let all = Summary::of(&[case("a", 1, 2), case("c", 1, 2)]);
    assert_eq!((all.judged_rate, all.rate_of_judged()), (None, Some(0.5)));
    let none = Summary::of(&cases[1..2]);
    assert_eq!((none.rate_of_judged(), none.interval()), (None, None));

    // A refused connection comes back at once, which is not a fast answer.
    let time = summary.time_of_judged().expect("some were judged");
    assert!(time.p50 > 1 && summary.duration_ms.mean < time.mean);
    assert_eq!(all.time_of_judged(), Some(all.duration_ms));
    assert_eq!(all.judged_duration_ms, None);
    assert_eq!(none.time_of_judged(), None);
}

/// A results file the command wrote before its results were public.
fn saved(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/eval")
        .join(name)
}

/// `body` as a file of its own.
fn written(body: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("results.json");
    std::fs::write(&path, body).expect("the file is written");
    (dir, path)
}

fn json(path: &Path) -> serde_json::Value {
    let text = std::fs::read_to_string(path).expect("the file reads");
    serde_json::from_str(&text).expect("the file is JSON")
}

#[test]
fn a_saved_run_reads_back_whole() {
    for name in ["earlier.json", "later.json"] {
        let path = saved(name);

        let results = EvalResults::read(&path).expect("the results read");

        let again = serde_json::to_value(&results).expect("they serialize");
        assert_eq!(again, json(&path), "{name}");
    }
}

#[test]
fn a_saved_run_comes_to_the_same_numbers_when_judged_again() {
    let earlier = EvalResults::read(&saved("earlier.json")).expect("the results read");
    let later = EvalResults::read(&saved("later.json")).expect("the results read");
    let before = Baseline::of("out/main/results.json", &earlier).expect("it ran whole");

    let again = later.compared_with(&before).expect("they share cases");
    let then = later.comparison.as_ref().expect("the file has one");
    // Version 0.44, which wrote the file, had no exact test. It counted what
    // could not be judged as failed, as the bar does to this day.
    assert_eq!(again.change_by_chance, Some(1.0));
    assert_eq!(again.for_the_bar(), then.for_the_bar());
    assert_eq!((again.shared_cases, again.compared_cases()), (3, 2));
    assert_eq!((then.shared_cases, then.compared_cases()), (3, 3));
    assert_eq!(again.regressed, then.regressed);
    let verdict = later.held_to(Bar::default().max_drop(0.05), Some(&before));
    assert!(verdict.undecided);
    // The words are the same but for the count of trials.
    let written = said(&later.verdict).join("\n");
    let written = written.replace("2 of the trials failed", "2 trials failed");
    assert_eq!(said(&verdict).join("\n"), written);
    let summed = Summary::of(&later.cases);
    // Nor did it count these.
    assert_eq!((summed.not_judged, later.summary.not_judged), (2, 0));
    assert_eq!(later.answers(), summed.answers());
    let as_then = Summary {
        not_judged: 0,
        judged_rate: None,
        judged_cases: 0,
        judged_duration_ms: None,
        ..summed
    };
    assert_eq!(as_then, later.summary);
}

#[test]
fn a_run_saved_before_cache_counts_reads_back_with_none_cached() {
    let mut older = json(&saved("earlier.json"));
    let forget = |counts: &mut serde_json::Value| {
        let counts = counts.as_object_mut().expect("an object");
        counts.remove("cache_read_tokens").expect("it was there");
        counts
            .remove("cache_creation_tokens")
            .expect("it was there");
    };
    forget(&mut older["summary"]);
    for case in older["cases"].as_array_mut().expect("the cases") {
        for trial in case["trials"].as_array_mut().expect("the trials") {
            forget(trial);
        }
    }
    let (_dir, path) = written(&older.to_string());

    let results = EvalResults::read(&path).expect("the older results read");

    assert_eq!(results.summary.cache_read_tokens, 0);
    assert_eq!(results.summary.trials, 6);
}

#[test]
fn a_baseline_needs_only_what_a_comparison_looks_at() {
    let (_dir, path) = written(
        r#"{"schemaVersion": 1, "dataset": {"path": "c", "blake3": "x", "cases": 1},
            "cases": [{"id": "a", "pass_rate": 1.0}]}"#,
    );

    let before = Baseline::read(&path).expect("the baseline reads");

    assert_eq!(before.name, path.display().to_string());
    assert!(before.shares_a_case(["b", "a"]));
    assert!(!before.shares_a_case(["b"]));
    let error = EvalResults::read(&path).expect_err("these are not whole results");
    assert!(matches!(error.kind, EvalErrorKind::NotResults { .. }));
}

/// Two cases to run twice each, ended by a spending cap once `trials` of the
/// first had finished.
fn capped(trials: Vec<TrialResult>, bar: Bar, before: Option<&Baseline>) -> EvalResults {
    let ran = RanAs {
        id: EvalId::new(),
        job: "support".to_string(),
        started_at: "2026-12-28T00:00:00Z".to_string(),
        duration_ms: 100,
        dataset: dataset("same"),
        trials_per_case: 2,
        concurrency: 1,
        provider: serde_json::Value::Null,
        sampling: serde_json::Value::Null,
        grader: None,
        capped: Some("the budget is spent".to_string()),
    };
    let scored = trials
        .into_iter()
        .map(|result| Scored { case: 0, result })
        .collect();
    let cases = by_case(&["a".to_string(), "b".to_string()], scored);
    EvalResults::of(ran, cases, bar, before)
}

#[test]
fn a_cap_that_was_reached_leaves_a_bar_within_reach_undecided() {
    let half = Bar::default().fail_under(0.5);
    let results = capped(vec![trial(1, false), trial(2, false)], half, None);

    assert!(results.interrupted);
    assert_eq!((results.summary.cases, results.summary.trials), (1, 2));
    assert!(results.verdict.undecided && !results.verdict.passed);
    let said: Vec<_> = results
        .verdict
        .reasons
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(
        said,
        ["a spending cap was reached with 2 of 4 trials finished: the budget is spent"]
    );
}

#[test]
fn a_bar_no_other_trial_could_have_met_is_missed_whatever_the_cap() {
    let results = capped(vec![trial(1, false)], Bar::every_trial(), None);

    assert!(!results.verdict.undecided && !results.verdict.passed);
    assert_eq!(
        results.verdict.reasons[0].to_string(),
        "with every other trial counted as passed, the pass rate is 75.0%, and every trial has \
         to pass"
    );

    // The same for a fall from an earlier run.
    let before = baseline(&[("a", 1.0), ("b", 1.0)]);
    let fell = capped(vec![trial(1, false)], Bar::default(), Some(&before));
    assert!(!fell.verdict.undecided);
    let allowed = Bar::default().max_drop(0.25);
    let within = capped(vec![trial(1, false)], allowed, Some(&before));
    assert!(within.verdict.undecided);
}

#[test]
fn an_outage_before_the_cap_does_not_count_against_the_job() {
    let mut outage = trial(1, false);
    outage.error = Some(TrialError {
        kind: "provider".to_string(),
        message: "down".to_string(),
        waits: 0,
    });
    let results = capped(vec![outage], Bar::every_trial(), None);

    assert!(results.verdict.undecided);
}

/// Two cases to run three times each, and what had finished: one trial of
/// the first, which failed.
fn stopped_early() -> EvalResults {
    let ran = RanAs {
        id: EvalId::new(),
        job: "support".to_string(),
        started_at: "2026-12-28T00:00:00Z".to_string(),
        duration_ms: 100,
        dataset: dataset("same"),
        trials_per_case: 3,
        concurrency: 1,
        provider: serde_json::Value::Null,
        sampling: serde_json::Value::Null,
        grader: None,
        capped: None,
    };
    let scored = vec![Scored {
        case: 0,
        result: trial(1, false),
    }];
    let cases = by_case(&["a".to_string(), "b".to_string()], scored);
    let before = baseline(&[("a", 1.0), ("b", 1.0)]);
    EvalResults::of(ran, cases, Bar::every_trial(), Some(&before))
}

#[test]
fn a_run_that_was_stopped_early_settles_nothing() {
    let results = stopped_early();

    assert!(results.interrupted);
    // The case nothing is known of is not there as one that failed.
    assert_eq!(results.summary.cases, 1);
    assert_eq!(results.comparison, None);
    assert!(!results.verdict.passed && results.verdict.undecided);
    let why = [Missed::Interrupted {
        done: 1,
        planned: 6,
    }];
    assert_eq!(results.verdict.reasons, why);
    assert_eq!(
        said(&results.verdict),
        ["it was stopped with 1 of 6 trials finished"]
    );

    // The same goes for a program that looks at it later.
    let before = baseline(&[("a", 1.0)]);
    assert_eq!(results.compared_with(&before), None);
    let verdict = results.held_to(Bar::default(), Some(&before));
    assert!(verdict.undecided);
    assert_eq!(verdict.reasons, why);
}

#[test]
fn a_run_that_was_stopped_early_is_no_baseline() {
    let results = stopped_early();
    let saved = serde_json::to_string(&results).expect("they serialize");
    let (_dir, path) = written(&saved);

    assert!(
        EvalResults::read(&path)
            .expect("it can be looked at")
            .interrupted
    );
    assert_eq!(Baseline::of("old", &results), None);
    let error = Baseline::read(&path).expect_err("it is no measure");

    assert_eq!(error.kind, EvalErrorKind::Interrupted);
    assert_eq!(
        error.to_string(),
        format!(
            "baseline '{}': that evaluation was stopped before it was done, so it is no measure \
             for this one",
            path.display()
        )
    );
}

#[test]
fn answers_that_were_cut_off_are_counted() {
    let mut case = case("a", 2, 2);
    case.trials[1].cut_off = true;

    assert_eq!(Summary::of(&[case]).cut_off, 1);
}

#[test]
fn a_later_layout_is_refused_as_that_whatever_else_is_in_the_file() {
    let (_dir, path) = written(r#"{"schemaVersion": 2, "cases": "somewhere else"}"#);

    let error = Baseline::read(&path).expect_err("it is of a later layout");

    assert_eq!(error.kind, EvalErrorKind::OtherLayout { found: 2 });
    assert_eq!(
        error.to_string(),
        format!(
            "baseline '{}': it was written by a later version of acton-ai: its schemaVersion \
             is 2, and this version reads 1",
            path.display()
        )
    );
}

#[test]
fn a_file_that_holds_no_results_says_so() {
    for body in ["not json", "[]", r#"{"cases": []}"#] {
        let (_dir, path) = written(body);

        let error = EvalResults::read(&path).expect_err("it holds no results");

        let said = error.to_string();
        assert!(said.contains("it is not an eval results file"), "{said}");
    }
}

#[test]
fn a_trials_record_is_found_only_inside_the_results_folder() {
    let file = Path::new("out/results.json");
    let named = |record: &str| {
        let trial = TrialResult {
            record: Some(record.to_string()),
            ..trial(1, true)
        };
        trial.record_beside(file)
    };

    assert_eq!(
        named("records/0001-a-t1.json"),
        Some(PathBuf::from("out/records/0001-a-t1.json"))
    );
    assert_eq!(named("../secrets.json"), None);
    assert_eq!(named("records/../../secrets.json"), None);
    assert_eq!(named("/etc/passwd"), None);
    assert_eq!(trial(1, true).record_beside(file), None);
}

#[test]
fn a_dataset_is_read_with_its_digest() {
    let (_dir, path) = written(r#"{"id": "a", "input": "x", "expect": {"contains": "y"}}"#);

    let read = DatasetFile::read(&path).expect("the dataset reads");

    assert_eq!(read.info.cases, 1);
    assert_eq!(read.dataset.cases[0].id, "a");
    assert_eq!(read.info.blake3.len(), 64);

    let (_dir, path) = written("no case");
    let error = DatasetFile::read(&path).expect_err("the line is no case");
    assert!(matches!(error.kind, EvalErrorKind::NotADataset(_)));
    assert!(error.to_string().starts_with("dataset '"), "{error}");
}

/// Every way a request is refused at a spending cap, in the words an error
/// has for it.
fn refusals_at_a_cap() -> Vec<String> {
    let (scope, provider) = (BudgetScope::Total, "local".to_string());
    [
        ActonAIErrorKind::BudgetExceeded {
            scope: scope.clone(),
            limit_microusd: 1,
            spent_microusd: 2,
        },
        ActonAIErrorKind::BudgetWouldBeExceeded {
            scope,
            limit_microusd: 1,
            committed_microusd: 0,
            request_microusd: 2,
        },
        ActonAIErrorKind::TokenCapReached {
            provider: provider.clone(),
            limit_tokens: 1,
            spent_tokens: 2,
        },
        ActonAIErrorKind::TokenCapWouldBeExceeded {
            provider,
            limit_tokens: 1,
            committed_tokens: 0,
            request_tokens: 2,
        },
        ActonAIErrorKind::SignInTokenCapReached {
            limit_tokens: 1,
            spent_tokens: 2,
        },
        ActonAIErrorKind::SignInTokenCapWouldBeExceeded {
            limit_tokens: 1,
            committed_tokens: 0,
            request_tokens: 2,
        },
        ActonAIErrorKind::OthersOnTheirWay(crate::accounting::RoomTaken {
            cap: crate::accounting::CapOn::SharedTokens("chatgpt".to_string()),
            limit: 1,
            spent: 0,
            on_their_way: 1,
            request: 1,
        }),
    ]
    .into_iter()
    .map(|kind| ActonAIError::new(kind).to_string())
    .collect()
}

#[test]
fn results_with_trials_that_a_cap_kept_from_running_are_no_baseline() {
    let saved = |message: &str| {
        json!({
            "schemaVersion": 1,
            "dataset": { "path": "c", "blake3": "x", "cases": 1 },
            "cases": [{ "id": "a", "pass_rate": 0.5, "trials": [
                { "trial": 1, "passed": true },
                { "trial": 2, "passed": false,
                  "error": { "kind": "limit_reached", "message": message } },
            ] }],
        })
        .to_string()
    };
    for message in refusals_at_a_cap() {
        // As version 0.44 wrote it, with the job named before the error.
        let (_dir, path) = written(&saved(&format!("job 'sums': {message}")));
        let error = Baseline::read(&path).expect_err("it is no measure");
        assert_eq!(error.kind, EvalErrorKind::ReachedACap, "{message}");
        assert!(error.to_string().contains("a higher cap"), "{error}");
    }

    // A run that used up its tool rounds was tried, and it failed.
    let rounds = ActonAIError::tool_rounds_exceeded(10).to_string();
    let (_dir, path) = written(&saved(&rounds));
    assert_eq!(Baseline::read(&path).expect("it reads").cases.len(), 1);
}

#[test]
fn only_what_the_model_did_makes_a_trial_without_an_answer_wrong() {
    let ended_by = |kind: &str| failing_with(case("a", 0, 1), kind).trials[0].outcome();

    assert_eq!(trial(1, true).outcome(), TrialOutcome::Right);
    assert_eq!(trial(1, false).outcome(), TrialOutcome::Wrong);
    for kind in ["no_answer", "limit_reached", "no_progress"] {
        assert_eq!(ended_by(kind), TrialOutcome::Wrong, "{kind}");
    }
    for kind in ["provider", "sign_in_required", "grader", "runtime", "new"] {
        assert_eq!(ended_by(kind), TrialOutcome::NotJudged, "{kind}");
    }

    // Before 0.45 a trial that a spending cap refused was in the results.
    let mut refused = failing_with(case("a", 0, 1), "limit_reached");
    let error = refused.trials[0].error.as_mut().expect("it failed");
    error.message = "over budget: the request was refused before it was sent".to_string();
    assert_eq!(refused.trials[0].outcome(), TrialOutcome::NotJudged);
}

#[test]
fn trials_that_were_not_judged_are_counted_apart_from_the_answers() {
    let cases = [
        failing_with(case("a", 1, 3), "provider"),
        failing_with(case("b", 1, 2), "no_answer"),
        case("c", 0, 1),
    ];
    let counted = |right, judged, not_judged| Answers {
        right,
        judged,
        not_judged,
    };

    assert_eq!(cases[0].answers(), counted(1, 1, 2));
    assert_eq!(cases[1].answers(), counted(1, 2, 0));
    let summary = judged(&cases, Bar::default(), None).summary;
    assert_eq!(summary.answers(), counted(2, 4, 2));
    assert_eq!(
        summary.answers(),
        Answers::of(cases.iter().flat_map(|it| &it.trials))
    );
    // The pass rate still counts every trial.
    assert!(close(summary.pass_rate, (1.0 / 3.0 + 0.5) / 3.0));
    assert_eq!((summary.errors, summary.not_judged), (3, 2));
}
