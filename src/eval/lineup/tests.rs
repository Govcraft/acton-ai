use super::super::results::{by_case, RanAs, Scored, TrialError, TrialResult};
use super::super::verdict::Bar;
use super::super::{Baseline, EvalErrorKind};
use super::*;
use serde_json::json;

/// How a trial went: it passed, it failed, or the provider was down.
#[derive(Clone, Copy, PartialEq)]
enum Went {
    Well,
    Wrong,
    Down,
}
use Went::{Down, Well, Wrong};

fn trial(number: usize, went: Went) -> TrialResult {
    let mut trial = TrialResult::began(number);
    trial.passed = went == Well;
    trial.error = (went == Down).then(|| TrialError {
        kind: "provider".to_string(),
        message: "no connection".to_string(),
        waits: 0,
    });
    trial
}

fn ran(cases: usize, trials: usize) -> RanAs {
    RanAs {
        id: EvalId::new(),
        job: "support".to_string(),
        started_at: "2026-12-28T00:00:00Z".to_string(),
        duration_ms: 100,
        dataset: DatasetInfo {
            path: "cases.jsonl".to_string(),
            blake3: "same".to_string(),
            cases,
        },
        trials_per_case: trials,
        concurrency: 1,
        provider: json!({ "name": "local", "model": "scripted" }),
        sampling: serde_json::Value::Null,
        grader: None,
        capped: None,
    }
}

/// An evaluation of these cases, each with the trials it had.
fn evaluation<T: AsRef<[Went]>>(cases: &[T]) -> EvalResults {
    let trials = cases
        .iter()
        .map(|case| case.as_ref().len())
        .max()
        .unwrap_or(0);
    results(ran(cases.len(), trials), cases)
}

fn results<T: AsRef<[Went]>>(ran: RanAs, cases: &[T]) -> EvalResults {
    let ids: Vec<String> = (0..cases.len()).map(|id| format!("case-{id}")).collect();
    let mut scored = Vec::new();
    for (case, trials) in cases.iter().enumerate() {
        for (at, went) in trials.as_ref().iter().enumerate() {
            let result = trial(at + 1, *went);
            scored.push(Scored { case, result });
        }
    }
    EvalResults::of(ran, by_case(&ids, scored), Bar::default(), None)
}

fn lineup(entries: Vec<(&str, EvalResults)>) -> Result<LineupResults, LineupError> {
    LineupResults::of(
        entries
            .into_iter()
            .map(|(name, results)| LineupEntry::new(name, results)),
    )
}

fn names(candidates: &[CandidateResults]) -> Vec<&str> {
    candidates.iter().map(|it| it.name.as_str()).collect()
}

#[test]
fn candidates_stay_in_the_order_they_were_given() {
    let weak = evaluation(&[[Wrong]; 6]);
    let strong = evaluation(&[[Well]; 6]);

    let lineup = lineup(vec![("weak", weak), ("strong", strong)]).expect("they are alike");

    assert_eq!(names(&lineup.finished), ["weak", "strong"]);
    let [pair] = lineup.pairs.as_slice() else {
        panic!("{:?}", lineup.pairs);
    };
    assert_eq!((pair.one.as_str(), pair.other.as_str()), ("weak", "strong"));
    assert_eq!((pair.better(), pair.worse()), ("strong", "weak"));
    assert_eq!((pair.change, pair.chance), (1.0, 0.03125));
    assert!(pair.is_shown());
    assert_eq!(lineup.best().expect("one is").name, "strong");
}

#[test]
fn with_too_few_cases_none_is_the_best() {
    let entries = |cases: usize| {
        vec![
            ("weak", evaluation(&vec![&[Wrong, Wrong, Wrong][..]; cases])),
            ("strong", evaluation(&vec![&[Well, Well, Well][..]; cases])),
        ]
    };
    assert_eq!(LineupResults::cases_needed(2), 6);
    let few = lineup(entries(5)).expect("they are alike");
    assert_eq!(few.finished[1].summary.passed, 15);
    assert!(!few.pairs[0].is_shown());
    assert_eq!(few.best(), None);
    assert!(lineup(entries(6)).expect("alike").best().is_some());
}

#[test]
fn more_candidates_need_a_clearer_difference() {
    // Six cases tell two apart. Among three they no longer do.
    let of = |went, cases: usize| evaluation(&vec![&[went][..]; cases]);
    let three = |cases| {
        let entries = vec![
            ("a", of(Wrong, cases)),
            ("b", of(Wrong, cases)),
            ("c", of(Well, cases)),
        ];
        lineup(entries).expect("they are alike")
    };
    assert_eq!(LineupResults::cases_needed(3), 7);
    assert_eq!(three(6).pairs.iter().filter(|it| it.is_shown()).count(), 0);

    let shown = three(7);
    let which: Vec<bool> = shown.pairs.iter().map(Pair::is_shown).collect();
    // a and b, a and c, b and c.
    assert_eq!(which, [false, true, true]);
    assert_eq!(shown.pairs[0].chance, 1.0);
    assert_eq!(shown.best().expect("c beats both").name, "c");
}

#[test]
fn two_good_ones_that_beat_a_third_leave_no_best() {
    let of = |went| evaluation(&[&[went][..]; 12]);
    let entries = vec![("a", of(Well)), ("b", of(Wrong)), ("c", of(Well))];

    let lineup = lineup(entries).expect("they are alike");

    let shown = lineup.pairs.iter().filter(|pair| pair.is_shown());
    let beaten: Vec<&str> = shown.map(Pair::worse).collect();
    assert_eq!(beaten, ["b", "b"]);
    assert_eq!(lineup.best(), None);
}

#[test]
fn an_outage_never_shows_that_a_model_is_worse() {
    let good = evaluation(&[[Well, Well]; 10]);
    // One trial of each case failed at the provider, and the others passed.
    let mut down = evaluation(&[[Down, Well]; 10]);
    // As a file from before version 0.45 has it.
    let summary = &mut down.summary;
    (
        summary.not_judged,
        summary.judged_rate,
        summary.judged_cases,
    ) = (0, None, 0);
    let same = lineup(vec![("good", good.clone()), ("down", down)]).expect("they are alike");
    // What it did answer was as good, over all ten cases.
    assert_eq!((same.pairs[0].change, same.pairs[0].chance), (0.0, 1.0));
    assert_eq!(same.pairs[0].shared_cases, 10);
    assert_eq!(same.finished[1].summary.pass_rate, 0.5);
    assert_eq!(same.finished[1].summary.rate_of_judged(), Some(1.0));

    // The answers it did give were wrong, and enough to show it.
    let wrong = evaluation(&[[Down, Wrong]; 10]);
    let worse = lineup(vec![("good", good), ("wrong", wrong)]).expect("they are alike");
    assert!(worse.pairs[0].is_shown());
    assert_eq!(worse.pairs[0].change, -1.0);

    // Nor does it turn two around: the weaker one could have been better.
    let some = evaluation(&[[Well, Wrong]; 10]);
    let mut mostly_down = vec![[Down, Down]; 9];
    mostly_down.push([Well, Well]);
    let mostly_down = evaluation(&mostly_down);
    let turned = lineup(vec![("some", some), ("down", mostly_down)]).expect("they are alike");
    assert_eq!(turned.pairs[0].chance, 1.0);
}

#[test]
fn two_are_compared_on_the_cases_that_both_have_an_answer_for() {
    // `lucky` was down for the four hard cases, which `steady` got wrong, and
    // got one of the easy ones wrong that `steady` got right.
    let hard = [[Wrong]; 4];
    let steady = evaluation(&[&hard[..], &[[Well]; 4]].concat());
    let down = [[Down]; 4];
    let lucky = evaluation(&[&down[..], &[[Wrong], [Well], [Well], [Well]]].concat());

    let lineup = lineup(vec![("steady", steady), ("lucky", lucky)]).expect("they are alike");

    let rates: Vec<_> = lineup
        .finished
        .iter()
        .map(|it| it.summary.rate_of_judged())
        .collect();
    assert_eq!(rates, [Some(0.5), Some(0.75)]);
    let pair = &lineup.pairs[0];
    assert_eq!((pair.shared_cases, pair.change), (4, -0.25));
    assert_eq!(pair.better(), "steady");
}

#[test]
fn a_pair_says_when_the_answers_nobody_judged_could_settle_it() {
    let pair = |one: &[[Went; 1]], other: &[[Went; 1]]| {
        let entries = vec![("one", evaluation(one)), ("other", evaluation(other))];
        lineup(entries).expect("they are alike").pairs.remove(0)
    };
    // Six cases settle it, and one of them was not judged.
    let but_one = [[Well], [Well], [Well], [Well], [Well], [Down]];
    let open = pair(&[[Wrong]; 6], &but_one);
    assert!(!open.is_shown() && open.may_be_shown_once_judged());
    assert_eq!(open.chance_once_judged, Some(0.03125));

    // Here nothing says yet which of the two would be ahead.
    let half = [[Down], [Down], [Down], [Down], [Down], [Down], [Well]];
    let level = pair(&[[Well]; 7], &half);
    assert_eq!(level.change, 0.0);
    assert!(level.may_be_shown_once_judged());

    // It is shown without them.
    let mut most = vec![[Well]; 9];
    most.push([Down]);
    let shown = pair(&[[Wrong]; 10], &most);
    assert!(shown.is_shown() && !shown.may_be_shown_once_judged());

    // All were judged, and there are too few cases.
    let few = pair(&[[Wrong]; 5], &[[Well]; 5]);
    assert_eq!(few.chance_once_judged, None);
    assert!(!few.may_be_shown_once_judged());
    // Nor would the one that is missing be enough.
    let but_one = pair(&[[Wrong]; 5], &[[Well], [Well], [Well], [Well], [Down]]);
    assert!(!but_one.may_be_shown_once_judged());
}

#[test]
fn a_missing_sign_in_counts_against_no_model() {
    let good = evaluation(&[[Well]; 8]);
    let mut out = evaluation(&[[Down]; 8]);
    for case in &mut out.cases[1..] {
        case.trials[0].error = Some(TrialError {
            kind: "configuration".to_string(),
            message: "nobody is signed in".to_string(),
            waits: 0,
        });
    }
    out.cases[0] = good.cases[0].clone();

    let lineup = lineup(vec![("good", good), ("out", out)]).expect("they are alike");

    assert!(!lineup.pairs[0].is_shown());
    assert_eq!(
        (lineup.pairs[0].shared_cases, lineup.pairs[0].change),
        (1, 0.0)
    );
}

#[test]
fn one_without_a_result_has_no_rate_and_is_in_no_pair() {
    let good = || evaluation(&[[Well]; 8]);
    let key_refused = evaluation(&[[Down]; 8]);
    let mut capped = ran(8, 1);
    capped.capped = Some("[budget] total_usd is reached".to_string());
    let capped = results(
        capped,
        &[
            vec![Well],
            vec![Well],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        ],
    );
    let stopped = results(
        ran(8, 1),
        &[
            vec![Wrong],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        ],
    );

    let lineup = lineup(vec![
        ("refused", key_refused),
        ("a", good()),
        ("capped", capped),
        ("stopped", stopped),
        ("b", good()),
    ])
    .expect("they are alike");

    assert_eq!(names(&lineup.finished), ["a", "b"]);
    assert_eq!(lineup.pairs.len(), 1);
    let without: Vec<_> = lineup
        .not_finished
        .iter()
        .map(|it| (it.name.as_str(), it.done, it.of, it.why.clone()))
        .collect();
    let why = "no connection".to_string();
    let cap = "[budget] total_usd is reached".to_string();
    assert_eq!(
        without,
        [
            ("refused", 8, 8, WhyNotFinished::NothingJudged { why }),
            ("capped", 2, 8, WhyNotFinished::Capped { cap }),
            ("stopped", 1, 8, WhyNotFinished::Stopped),
        ]
    );
    let saved = serde_json::to_value(&lineup).expect("it serializes");
    assert!(saved["not_finished"][0].get("pass_rate").is_none());
    assert_eq!(saved["not_finished"][1]["why"]["kind"], "capped");
}

#[test]
fn an_older_file_that_went_on_after_a_cap_is_no_result() {
    // Version 0.44 wrote it as if every trial had been tried.
    let good = evaluation(&[[Well]; 8]);
    let mut older = good.clone();
    let cap = "the cap is reached; the request was refused before it was sent";
    for (case, kind) in older.cases[6..]
        .iter_mut()
        .zip(["limit_reached", "runtime"])
    {
        case.passed = 0;
        case.pass_rate = 0.0;
        case.trials[0] = trial(1, Wrong);
        case.trials[0].error = Some(TrialError {
            kind: kind.to_string(),
            message: cap.to_string(),
            waits: 0,
        });
    }
    assert!(!older.interrupted);

    let lineup = lineup(vec![("good", good), ("older", older)]).expect("they are alike");

    assert_eq!(
        (names(&lineup.finished), lineup.pairs.len()),
        (vec!["good"], 0)
    );
    let [older] = lineup.not_finished.as_slice() else {
        panic!("{:?}", lineup.not_finished);
    };
    let cap = cap.to_string();
    assert_eq!(older.why, WhyNotFinished::Capped { cap });
    assert_eq!((older.done, older.of), (6, 8));
}

#[test]
fn a_single_candidate_or_none_that_finished_compares_nothing() {
    let alone = lineup(vec![("a", evaluation(&[[Well]; 8]))]).expect("one will do");
    assert_eq!((alone.pairs.len(), alone.best()), (0, None));
    let none = lineup(vec![("a", evaluation(&[[Down]; 8]))]).expect("one will do");
    assert_eq!((none.finished.len(), none.not_finished.len()), (0, 1));
    assert_eq!(none.best(), None);
}

#[test]
fn evaluations_that_differ_in_more_than_the_model_are_refused() {
    let cases: &[&[Went]] = &[&[Well], &[Well]];
    let with = |change: fn(&mut RanAs)| {
        let mut ran = ran(2, 1);
        change(&mut ran);
        lineup(vec![("a", evaluation(cases)), ("b", results(ran, cases))])
            .expect_err("they are not alike")
    };
    let kind = |what| LineupErrorKind::NotAlike {
        one: "a".to_string(),
        other: "b".to_string(),
        what,
    };
    let job = with(|ran| ran.job = "other".to_string());
    assert_eq!(job.kind, kind(LineupDiffers::Job));
    assert_eq!(
        job.to_string(),
        "'a' and 'b' ran different jobs, so they can't be set side by side"
    );
    let dataset = with(|ran| ran.dataset.blake3 = "other".to_string());
    assert_eq!(dataset.kind, kind(LineupDiffers::Dataset));
    let grader = with(|ran| ran.grader = Some("./judge.sh".to_string()));
    assert_eq!(grader.kind, kind(LineupDiffers::Grader));

    let twice = evaluation(&[&[Well, Well], &[Well, Well]]);
    let trials = lineup(vec![("a", evaluation(cases)), ("b", twice)]).expect_err("not alike");
    assert_eq!(trials.kind, kind(LineupDiffers::Trials));
    // The file was changed after it was written.
    let mut changed = evaluation(cases);
    changed.cases.remove(0);
    let changed = lineup(vec![("a", evaluation(cases)), ("b", changed)]).expect_err("not alike");
    assert_eq!(changed.kind, kind(LineupDiffers::Dataset));
    let mut only_part = evaluation(cases);
    only_part.interrupted = true;
    let part_first = lineup(vec![
        ("p", only_part),
        ("a", evaluation(cases)),
        ("b", {
            let mut changed = evaluation(cases);
            changed.cases.remove(0);
            changed
        }),
    ])
    .expect_err("not alike");
    assert_eq!(part_first.kind, kind(LineupDiffers::Dataset));

    let same = lineup(vec![("a", evaluation(cases)), ("a", evaluation(cases))]);
    let name = "a".to_string();
    assert_eq!(
        same.expect_err("one name").kind,
        LineupErrorKind::SameName { name }
    );
    assert_eq!(
        lineup(vec![]).expect_err("none").kind,
        LineupErrorKind::Empty
    );
}

#[test]
fn a_saved_lineup_reads_back_whole_and_a_results_file_is_not_one() {
    let entries = vec![
        LineupEntry::new("a", evaluation(&[[Well]; 8])).saved_as("eval/a/results.json"),
        LineupEntry::new("b", evaluation(&[[Wrong]; 8])),
        LineupEntry::new("c", evaluation(&[[Down]; 8])),
    ];
    let lineup = LineupResults::of(entries).expect("they are alike");
    let dir = tempfile::tempdir().expect("a folder");
    let path = dir.path().join("lineup.json");
    let write = |value: &serde_json::Value| {
        std::fs::write(&path, value.to_string()).expect("it is written");
    };

    let mut saved = serde_json::to_value(&lineup).expect("it serializes");
    write(&saved);
    assert_eq!(LineupResults::read(&path).expect("it reads"), lineup);
    // The answers stay in the candidates' own files.
    assert!(!saved.to_string().contains("case-0"));

    saved["schemaVersion"] = json!(LINEUP_LAYOUT + 1);
    write(&saved);
    let later = LineupResults::read(&path).expect_err("a later layout");
    assert_eq!(later.file, EvalFile::Lineup);
    assert!(matches!(later.kind, EvalErrorKind::OtherLayout { .. }));

    write(&serde_json::to_value(evaluation(&[[Well]; 8])).expect("it serializes"));
    let results = LineupResults::read(&path).expect_err("no line-up");
    let said = results.to_string();
    assert!(
        said.contains("it is not a line-up's results file"),
        "{said}"
    );
    // And what a candidate wrote serves as a baseline.
    assert!(Baseline::read(&path).is_ok());
}
