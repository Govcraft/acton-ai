//! Running an evaluation from a program.
//!
//! Under test here: what [`Evaluation`] promises a program that isn't the
//! command. It says beforehand what can't work, an actor hears each trial and
//! one end, whoever stops it and however it ends, a spending cap is told
//! apart from worse answers, and no key leaves it.
//!
//! Nothing sleeps. A test that waits for good fails by the runner's time
//! limit.

mod mock_llm;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use acton_ai::accounting::ModelPricing;
use acton_ai::eval::{
    Bar, Baseline, DatasetFile, EvalNotice, EvalResults, EvalSetup, Evaluation, EvaluationEnding,
    EvaluationErrorKind, EvaluationOver, Grader, Judgement, ReadEvaluation, StartEvaluation,
    StopEvaluation, TrialFinished, TrialStarted,
};
use acton_ai::job::JobSetup;
use acton_ai::prelude::*;
use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use tokio::sync::mpsc;

const LIMIT: Duration = Duration::from_secs(20);

/// The key every test's provider has.
const KEY: &str = "sk-made-up-0123456789";

/// A workspace, a configuration file and a dataset beside it.
struct Place {
    home: tempfile::TempDir,
    toml: String,
}

impl Place {
    /// `toml` is the configuration beyond the one provider and the job.
    fn new(server: &MockServer, toml: &str) -> Self {
        let home = tempfile::tempdir().expect("a folder");
        std::fs::create_dir(home.path().join("work")).expect("a workspace");
        // No sandbox: it needs a second copy of the program that a test is
        // not.
        let toml = format!(
            "[providers.local]\ntype = \"openai-compatible\"\nmodel = \"mock-model\"\n\
             base_url = \"{}\"\napi_key = \"{KEY}\"\n\
             [sandbox]\nenabled = false\n[jobs.ask]\nsystem_prompt = \"Answer.\"\n{toml}",
            server.base_url()
        );
        Self { home, toml }
    }

    fn job(&self) -> JobSetup {
        let config = acton_ai::config::from_str(&self.toml).expect("the configuration reads");
        JobSetup::new(config, "ask", self.home.path().join("work"))
    }

    fn dataset(&self, cases: &[Value]) -> DatasetFile {
        let path = self.home.path().join("cases.jsonl");
        let lines: Vec<String> = cases.iter().map(Value::to_string).collect();
        std::fs::write(&path, lines.join("\n")).expect("the dataset is written");
        DatasetFile::read(&path).expect("the dataset reads")
    }

    fn out(&self) -> PathBuf {
        self.home.path().join("out")
    }

    fn results_file(&self) -> PathBuf {
        self.out().join("results.json")
    }

    async fn prepare(&self, setup: EvalSetup) -> Evaluation {
        Evaluation::prepare(self.job(), setup)
            .await
            .expect("the evaluation is ready")
    }
}

/// A case that passes when the answer has "yes" in it.
fn case(id: &str) -> Value {
    json!({ "id": id, "input": format!("Is it {id}?"), "expect": { "contains": "yes" } })
}

/// What is in `notes.txt` after a model wrote to it in a run of `case`. It
/// held "old" before.
async fn written_in(case: Value) -> String {
    let write = json!({ "path": "notes.txt", "content": "new" });
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "write_file", write),
        Round::text("yes"),
    ])
    .await;
    let place = Place::new(&server, "[cli]\napproval = \"auto\"\n");
    let notes = place.home.path().join("work/notes.txt");
    std::fs::write(&notes, "old").expect("written");
    let config = acton_ai::config::from_str(&place.toml).expect("the configuration reads");
    let job = JobSetup::new(config, "chat", place.home.path().join("work")).follow_auto();
    let setup = EvalSetup::new(place.dataset(&[case]));
    let evaluation = Evaluation::prepare(job, setup).await.expect("it is ready");
    evaluation.run().await.expect("it runs");
    end(evaluation).await;
    read(&notes)
}

#[tokio::test]
async fn a_run_knows_of_its_files_what_the_turn_knew() {
    let made = |known: Value| {
        let mut case = case("a");
        case["meta"] = json!({ "from_run": "turn_01abc" });
        case["known_files"] = known;
        case
    };
    // The turn itself may have changed the file since.
    let known = json!({ "path": "notes.txt", "hash": "of what it held" });
    let mut stale = known.clone();
    stale["changed"] = json!(true);
    assert_eq!(written_in(made(json!([known]))).await, "new");
    assert_eq!(written_in(made(json!([stale]))).await, "old");
    assert_eq!(written_in(made(json!([]))).await, "old");
    // Nobody noted it for an earlier version's turn.
    assert_eq!(written_in(made(Value::Null)).await, "new");
    // A chat that begins has read nothing.
    assert_eq!(written_in(case("a")).await, "old");
}

/// An answer that is not over before a test is.
fn endless() -> Round {
    Round::text_by_word(&"word ".repeat(100_000)).paced(Duration::from_millis(20))
}

/// What a front end hears.
#[derive(Debug)]
enum Heard {
    Started(TrialStarted),
    Finished(TrialFinished),
    Over(Box<EvaluationOver>),
}

#[acton_actor]
struct FrontEnd {
    heard: Option<mpsc::UnboundedSender<Heard>>,
}

impl FrontEnd {
    fn hears(&self, heard: Heard) {
        if let Some(to) = &self.heard {
            let _ = to.send(heard);
        }
    }
}

/// An actor of the program's, in a runtime of its own.
async fn front_end(runtime: &mut ActorRuntime) -> (ActorHandle, mpsc::UnboundedReceiver<Heard>) {
    let (heard, hears) = mpsc::unbounded_channel();
    let mut actor = runtime.new_actor::<FrontEnd>();
    actor.model.heard = Some(heard);
    actor.mutate_on_sync::<TrialStarted>(|actor, ctx| {
        actor.model.hears(Heard::Started(ctx.message().clone()));
    });
    actor.mutate_on_sync::<TrialFinished>(|actor, ctx| {
        actor.model.hears(Heard::Finished(ctx.message().clone()));
    });
    actor.mutate_on_sync::<EvaluationOver>(|actor, ctx| {
        actor
            .model
            .hears(Heard::Over(Box::new(ctx.message().clone())));
    });
    (actor.start().await, hears)
}

async fn next(hears: &mut mpsc::UnboundedReceiver<Heard>) -> Heard {
    hears.recv().await.expect("the front end is there")
}

/// Every word up to the end, and the end.
async fn until_over(
    hears: &mut mpsc::UnboundedReceiver<Heard>,
) -> (Vec<Heard>, Box<EvaluationOver>) {
    let mut before = Vec::new();
    loop {
        match next(hears).await {
            Heard::Over(over) => return (before, over),
            heard => before.push(heard),
        }
    }
}

async fn end(evaluation: Evaluation) {
    let used = evaluation.shutdown(LIMIT).await;
    assert!(used.usage.settled, "everything was over");
    used.usage.stopped.expect("it stops");
    assert_eq!(used.copy_left, None);
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

#[tokio::test]
async fn a_program_runs_a_dataset_and_gets_what_the_file_holds() {
    let server = MockServer::start_looping(vec![Round::text("yes"), Round::text("no")]).await;
    let place = Place::new(&server, "");
    let setup = EvalSetup::new(place.dataset(&[case("a"), case("b")]))
        .trials(2)
        .out(place.out());
    let evaluation = place.prepare(setup).await;
    assert_eq!(evaluation.trials(), 4);
    assert_eq!(evaluation.facts().job, "ask");
    assert_eq!(server.request_count(), 0, "nothing is asked before it runs");

    let over = evaluation.run().await.expect("it runs");

    assert_eq!(over.ending, EvaluationEnding::Finished);
    assert_eq!(&over.id, evaluation.id());
    // Every trial has to pass where nothing else was asked for.
    let verdict = &over.results.verdict;
    assert!(!verdict.passed && !verdict.undecided);
    assert_eq!(
        (over.results.summary.passed, over.results.summary.trials),
        (2, 4)
    );
    assert_eq!(over.file, Some(place.results_file()));
    let saved = EvalResults::read(&place.results_file()).expect("it reads");
    assert_eq!(saved.id.as_ref(), Some(evaluation.id()));
    assert_eq!(saved.summary, over.results.summary);
    for trial in saved.cases.iter().flat_map(|case| &case.trials) {
        let record = trial.record_beside(&place.results_file()).expect("a name");
        let record: Value = serde_json::from_str(&read(&record)).expect("JSON");
        assert_eq!(record["meta"]["command"], "eval");
    }

    // Another run is another evaluation.
    let again = evaluation.run().await.expect_err("it ran twice");
    assert_eq!(again.kind, EvaluationErrorKind::StartedAlready);
    end(evaluation).await;
}

#[tokio::test]
async fn an_actor_hears_each_trial_and_then_one_end() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let server = MockServer::start_looping(vec![Round::text("yes")]).await;
    let place = Place::new(&server, "");
    let cases = [case("a"), case("b"), case("c")];
    let setup = EvalSetup::new(place.dataset(&cases)).out(place.out());
    let evaluation = place.prepare(setup).await;
    let (front_end, mut hears) = front_end(&mut runtime).await;

    let started = evaluation
        .handle()
        .ask(StartEvaluation::new(&front_end))
        .await
        .expect("it answers");
    assert_eq!((started.result, started.trials), (Ok(()), 3));
    let (heard, over) = until_over(&mut hears).await;

    // One at a time, so each ends before the next begins.
    let told: Vec<_> = heard
        .iter()
        .map(|heard| match heard {
            Heard::Started(it) => {
                assert!(it.record.as_ref().is_some_and(|file| file.exists()));
                format!("{} began", it.case)
            }
            Heard::Finished(it) => format!(
                "{} passed: {} ({}/{})",
                it.case, it.result.passed, it.done, it.of
            ),
            Heard::Over(_) => unreachable!("the end comes last"),
        })
        .collect();
    assert_eq!(
        told,
        [
            "a began",
            "a passed: true (1/3)",
            "b began",
            "b passed: true (2/3)",
            "c began",
            "c passed: true (3/3)",
        ]
    );
    assert_eq!(over.ending, EvaluationEnding::Finished);
    assert!(over.results.verdict.passed);

    // A window that opens late sees what there is.
    let so_far = evaluation
        .handle()
        .ask(ReadEvaluation)
        .await
        .expect("so far");
    assert!(so_far.over && so_far.running.is_empty());
    assert_eq!((so_far.done, so_far.of, so_far.cases.len()), (3, 3, 3));

    let again = evaluation
        .handle()
        .ask(StartEvaluation::new(&front_end))
        .await
        .expect("it answers");
    let error = again.result.expect_err("it ran twice");
    assert_eq!(error.kind, EvaluationErrorKind::StartedAlready);
    end(evaluation).await;
    assert!(hears.try_recv().is_err(), "there is one end");
}

/// An evaluation of three cases whose second answer never ends, stopped by
/// `stop` once that one has begun and the first is in.
async fn stopped_at_the_second(
    stop: impl AsyncFnOnce(&Evaluation, &ActorHandle),
) -> (
    Place,
    Evaluation,
    mpsc::UnboundedReceiver<Heard>,
    (ActorHost, MockServer),
) {
    let (host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let server = MockServer::start(vec![Round::text("yes"), endless()]).await;
    let place = Place::new(&server, "");
    let cases = [case("a"), case("b"), case("c")];
    let setup = EvalSetup::new(place.dataset(&cases)).out(place.out());
    let evaluation = place.prepare(setup).await;
    let (front_end, mut hears) = front_end(&mut runtime).await;
    let start = StartEvaluation::new(&front_end);
    let started = evaluation.handle().ask(start).await.expect("it answers");
    started.result.expect("it starts");
    loop {
        if matches!(next(&mut hears).await, Heard::Started(it) if it.case == "b") {
            break;
        }
    }
    let so_far = evaluation
        .handle()
        .ask(ReadEvaluation)
        .await
        .expect("so far");
    assert_eq!(
        (so_far.done, so_far.running.len(), so_far.over),
        (1, 1, false)
    );

    stop(&evaluation, &front_end).await;
    // The server lives as long as the test. Without it the trial that runs
    // could end with a failed provider before the stop reaches it.
    (place, evaluation, hears, (host, server))
}

#[tokio::test]
async fn an_evaluation_that_is_stopped_keeps_the_trials_that_finished() {
    let (place, evaluation, mut hears, _alive) = stopped_at_the_second(async |evaluation, _| {
        evaluation.handle().send(StopEvaluation).await;
    })
    .await;

    let (before, over) = until_over(&mut hears).await;

    assert!(before.is_empty(), "no other trial is heard of: {before:?}");
    let cut_short: Vec<_> = over.cut_short.iter().map(|it| it.case.as_str()).collect();
    assert_eq!(cut_short, ["b"]);
    let record = over.cut_short[0].record.as_ref().expect("records are kept");
    assert!(record.exists());
    assert_eq!(over.ending, EvaluationEnding::Stopped);
    assert!(over.results.interrupted && over.results.verdict.undecided);
    assert_eq!(over.results.summary.trials, 1);
    assert_eq!(over.file, Some(place.results_file()));
    let saved = EvalResults::read(&place.results_file()).expect("it reads");
    assert!(saved.interrupted);
    end(evaluation).await;
}

#[tokio::test]
async fn shutting_an_evaluation_down_ends_it_for_whoever_listens() {
    let (_place, evaluation, mut hears, _alive) = stopped_at_the_second(async |_, _| {}).await;

    end(evaluation).await;

    let (_, over) = until_over(&mut hears).await;
    assert_eq!(over.ending, EvaluationEnding::Stopped);
    assert_eq!(over.results.summary.trials, 1);
}

#[tokio::test]
async fn the_trials_stop_when_their_front_end_does() {
    let (place, evaluation, _hears, _alive) = stopped_at_the_second(async |_, front_end| {
        front_end.stop().await.expect("it stops");
    })
    .await;

    // Nobody hears the end, so it is asked for.
    loop {
        let so_far = evaluation
            .handle()
            .ask(ReadEvaluation)
            .await
            .expect("so far");
        if so_far.over {
            break;
        }
        tokio::task::yield_now().await;
    }
    let saved = EvalResults::read(&place.results_file()).expect("it reads");
    assert!(saved.interrupted);
    end(evaluation).await;
}

#[tokio::test]
async fn a_caller_that_gives_up_stops_the_trials_and_an_earlier_file_stays() {
    let server = MockServer::start(vec![endless()]).await;
    let place = Place::new(&server, "");
    let setup = EvalSetup::new(place.dataset(&[case("a"), case("b")])).out(place.out());
    std::fs::create_dir(place.out()).expect("a folder");
    std::fs::write(place.results_file(), "earlier").expect("a file");
    let evaluation = place.prepare(setup).await;

    tokio::select! {
        over = evaluation.run() => panic!("it ended: {over:?}"),
        () = async {
            while server.request_count() == 0 {
                tokio::task::yield_now().await;
            }
        } => {}
    }

    end(evaluation).await;
    assert_eq!(server.request_count(), 1, "no other trial began");
    // Nothing had finished, so there is nothing to put in its place.
    assert_eq!(read(&place.results_file()), "earlier");
}

/// A folder with one evaluation in it that takes more than one MB.
async fn a_large_one(place: &Place, folder: &Path) {
    let setup = EvalSetup::new(place.dataset(&[case("a")])).out(folder);
    let evaluation = place.prepare(setup).await;
    evaluation.run().await.expect("it runs");
    end(evaluation).await;
    let mut record = read(&folder.join("records/0001-a-t1.json"));
    record.push_str(&" ".repeat(1024 * 1024));
    std::fs::write(folder.join("records/0001-a-t1.json"), record).expect("written");
}

#[tokio::test]
async fn an_older_evaluation_makes_room_for_the_next_when_there_is_a_limit() {
    let server = MockServer::start_looping(vec![Round::text("yes")]).await;
    let place = Place::new(&server, "");
    let kept = place.home.path().join("kept");
    a_large_one(&place, &kept.join("old")).await;
    let dataset = place.dataset(&[case("a")]);

    let setup = EvalSetup::new(dataset.clone()).out(kept.join("unlimited"));
    let evaluation = place.prepare(setup).await;
    evaluation.run().await.expect("it runs");
    let used = evaluation.shutdown(Duration::from_secs(10)).await;
    assert_eq!(used.removed, Vec::<PathBuf>::new());

    let setup = EvalSetup::new(dataset)
        .out(kept.join("new"))
        .with_limit_mb(1);
    let evaluation = place.prepare(setup).await;
    let working = kept.join("new/open.lock");
    assert!(working.exists(), "other programs see that it is in use");
    evaluation.run().await.expect("it runs");
    assert!(kept.join("old").exists(), "nothing goes before the end");
    let used = evaluation.shutdown(Duration::from_secs(10)).await;

    let old = kept.canonicalize().expect("a path").join("old");
    assert_eq!(used.removed, vec![old]);
    assert!(!kept.join("old").exists() && !working.exists());
    assert!(kept.join("unlimited/results.json").exists());
    assert!(kept.join("new/records/0001-a-t1.json").exists());
}

/// Everything below `folder`, by its path from there.
fn files_in(folder: &Path) -> std::collections::BTreeMap<PathBuf, String> {
    let mut found = std::collections::BTreeMap::new();
    let mut folders = vec![folder.to_path_buf()];
    while let Some(at) = folders.pop() {
        for entry in std::fs::read_dir(at).expect("it can be listed") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                folders.push(path);
            } else {
                let name = path.strip_prefix(folder).expect("it is below");
                found.insert(name.to_path_buf(), read(&path));
            }
        }
    }
    found
}

/// The results of a run that was stopped had replaced those of a whole one,
/// and its records those that they name.
#[tokio::test]
async fn a_part_of_the_trials_never_replaces_complete_results() {
    let said = |text: &str| Round::text(text);
    let first = [said("yes, one"), said("yes, two")];
    let second = [said("yes, three"), endless()];
    let third = [said("yes, four"), said("yes, five")];
    let script = first.into_iter().chain(second).chain(third).collect();
    let server = MockServer::start(script).await;
    let place = Place::new(&server, "");
    let cases = [case("a"), case("b")];
    let prepare = || {
        let setup = EvalSetup::new(place.dataset(&cases)).out(place.out());
        place.prepare(setup)
    };

    let evaluation = prepare().await;
    let over = evaluation.run().await.expect("it runs");
    assert_eq!(over.file, Some(place.results_file()));
    assert_eq!(over.records, Some(place.out().join("records")));
    end(evaluation).await;
    let whole = files_in(&place.out());
    assert_eq!(whole.len(), 3, "{:?}", whole.keys());

    // Stopped with one of two done.
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let evaluation = prepare().await;
    let (front_end, mut hears) = front_end(&mut runtime).await;
    let start = StartEvaluation::new(&front_end);
    evaluation.handle().send(start).await;
    while server.request_count() < 4 {
        tokio::task::yield_now().await;
    }
    evaluation.handle().send(StopEvaluation).await;
    let (_, over) = until_over(&mut hears).await;
    end(evaluation).await;
    let apart = place.out().join("unfinished");
    assert_eq!(over.ending, EvaluationEnding::Stopped);
    assert_eq!(over.file, Some(apart.join("results.json")));
    assert_eq!(over.earlier_file, Some(place.results_file()));
    assert_eq!(over.records, Some(apart.join("records")));
    let mut there = files_in(&place.out());
    there.retain(|name, _| !name.starts_with("unfinished"));
    assert_eq!(there, whole);
    let part = EvalResults::read(&apart.join("results.json")).expect("it reads");
    assert!(part.interrupted);
    let record = part.cases[0].trials[0].record_beside(&apart.join("results.json"));
    assert!(read(&record.expect("a record")).contains("yes, three"));

    // One that finishes takes the place, and leaves nothing of its own aside.
    let evaluation = prepare().await;
    let over = evaluation.run().await.expect("it runs");
    end(evaluation).await;
    assert_eq!(over.file, Some(place.results_file()));
    assert_eq!(over.earlier_file, None);
    let now = files_in(&place.out());
    assert_eq!(
        now.keys().collect::<Vec<_>>(),
        whole.keys().collect::<Vec<_>>()
    );
    assert!(!apart.exists());
    for trial in over.results.cases.iter().flat_map(|case| &case.trials) {
        let record = trial.record_beside(&place.results_file());
        let answer = trial.answer.as_deref().expect("an answer");
        assert!(read(&record.expect("a record")).contains(answer));
    }
}

/// Every trial was paid for, so finished results that can't take the place of
/// earlier ones are kept beside them, and neither names the other's records.
#[tokio::test]
async fn results_that_cannot_take_the_place_of_earlier_ones_are_kept_beside_them() {
    let answers = ["yes, one", "yes, two", "yes, three", "yes, four"];
    let server = MockServer::start(answers.map(Round::text).to_vec()).await;
    let place = Place::new(&server, "");
    let cases = [case("a"), case("b")];
    let prepare = || {
        let setup = EvalSetup::new(place.dataset(&cases)).out(place.out());
        place.prepare(setup)
    };
    let evaluation = prepare().await;
    evaluation.run().await.expect("it runs");
    end(evaluation).await;
    // The first record can be moved. The second can't: a folder is in the
    // way where the earlier one is put aside.
    let second = place.out().join("records/0002-b-t1.json");
    let blocks = place
        .out()
        .join("unfinished/replaced/records/0002-b-t1.json/held");
    std::fs::create_dir_all(blocks).expect("a folder in the way");
    assert!(second.exists());
    let whole = files_in(&place.out());

    let evaluation = prepare().await;
    let over = evaluation.run().await.expect("it runs");
    end(evaluation).await;

    let why = over.not_written.expect("it says why");
    assert!(why.contains("0002-b-t1.json"), "{why}");
    assert!(!why.contains("moved back"), "{why}");
    let beside = place.out().join("unfinished/results.json");
    assert_eq!(over.file.as_deref(), Some(&*beside));
    assert_eq!(over.earlier_file, Some(place.results_file()));
    let mut there = files_in(&place.out());
    there.retain(|name, _| !name.starts_with("unfinished"));
    assert_eq!(there, whole);
    let kept = EvalResults::read(&beside).expect("it reads");
    assert!(!kept.interrupted);
    for trial in kept.cases.iter().flat_map(|case| &case.trials) {
        let record = trial.record_beside(&beside).expect("a record");
        let answer = trial.answer.as_deref().expect("an answer");
        assert!(read(&record).contains(answer));
    }
}

/// What a job capped at 1,000 tokens comes to over four cases, when the
/// first answer is `first` and takes more than that.
async fn capped(first: &str, bar: Bar) -> (EvaluationOver, bool, usize) {
    let round = Round::text(first).with_usage(1_200, 0);
    let server = MockServer::start_looping(vec![round]).await;
    let place = Place::new(&server, "[budget.provider_tokens]\nlocal = 1000\n");
    let cases = [case("a"), case("b"), case("c"), case("d")];
    let setup = EvalSetup::new(place.dataset(&cases))
        .bar(bar)
        .out(place.out());
    let evaluation = place.prepare(setup).await;
    let over = evaluation.run().await.expect("it runs");
    end(evaluation).await;
    let wrote = place.results_file().exists();
    assert!(place.out().join("records/0001-a-t1.json").exists());
    (over, wrote, server.request_count())
}

#[tokio::test]
async fn a_spending_cap_ends_an_evaluation_undecided_and_without_a_file() {
    let (over, wrote, asked) = capped("yes", Bar::every_trial()).await;

    let EvaluationEnding::Capped(cap) = &over.ending else {
        panic!("it ended as {:?}", over.ending);
    };
    assert!(cap.cap_setting().is_some());
    assert_eq!(asked, 1, "no other trial asked for anything");
    // The trials that never ran are no errors, and no failed answers.
    let summary = &over.results.summary;
    assert_eq!((summary.trials, summary.passed, summary.errors), (1, 1, 0));
    assert!(over.results.interrupted && over.results.verdict.undecided);
    let said = over.results.verdict.reasons[0].to_string();
    assert!(said.contains("1 of 4 trials finished"), "{said}");
    assert!(said.contains("budget.provider_tokens.local"), "{said}");
    assert_eq!(
        (&over.file, &over.not_written, wrote),
        (&None, &None, false)
    );
    // The one it refused had begun, and its record is kept.
    let [refused] = over.cut_short.as_slice() else {
        panic!("{:?}", over.cut_short);
    };
    assert_eq!(refused.case, "b");
    assert!(refused.record.is_some());
    assert_eq!(over.earlier_file, None);
}

/// Four trials at once under a cap with room for only one request's most.
/// Each answer takes `tokens`.
async fn four_at_once(tokens: u64) -> (EvaluationOver, usize) {
    four_under("[budget.provider_tokens]\nlocal = 1000\n", tokens).await
}

/// The same under the caps in `budget`.
async fn four_under(budget: &str, tokens: u64) -> (EvaluationOver, usize) {
    // Slow enough that they would be on their way together.
    let round = Round::text_by_word("yes it is").paced(Duration::from_millis(20));
    let server = MockServer::start_looping(vec![round.with_usage(tokens, 0)]).await;
    let place = Place::new(&server, budget);
    let cases = [case("a"), case("b"), case("c"), case("d")];
    let setup = EvalSetup::new(place.dataset(&cases)).at_once(4);
    let evaluation = place.prepare(setup).await;
    let over = evaluation.run().await.expect("it runs");
    end(evaluation).await;
    (over, server.request_count())
}

#[tokio::test]
async fn trials_at_once_wait_for_each_other_near_a_cap() {
    let (over, asked) = four_at_once(100).await;

    assert_eq!(over.ending, EvaluationEnding::Finished);
    let summary = &over.results.summary;
    assert_eq!((summary.trials, summary.passed, summary.errors), (4, 4, 0));
    assert_eq!(asked, 4);
}

/// On a ledger the most one can use has to fit under the cap. That is 4096
/// tokens of output and what is asked, about 2500, so one fits and two do not.
#[tokio::test]
async fn trials_at_once_wait_for_each_other_on_a_ledger() {
    let dir = tempfile::tempdir().expect("a folder");
    let ledger = dir.path().join("spend.db");
    let budget = format!(
        "[budget]\nledger = {:?}\n[budget.provider_tokens]\nlocal = 10000\n",
        ledger.display().to_string()
    );

    let (over, asked) = four_under(&budget, 100).await;

    assert_eq!(over.ending, EvaluationEnding::Finished);
    let summary = &over.results.summary;
    assert_eq!((summary.trials, summary.passed, asked), (4, 4, 4));

    // The file has the 400 they used, so what is left is for one trial, and
    // the next no longer fits. Its wait ends with the evaluation.
    let (over, asked) = four_under(&budget, 4_000).await;

    let EvaluationEnding::Capped(cap) = &over.ending else {
        panic!("it ended as {:?}", over.ending);
    };
    assert!(
        matches!(cap.kind, ActonAIErrorKind::TokenCapWouldBeExceeded { .. }),
        "{cap}"
    );
    assert_eq!((over.results.summary.trials, asked), (1, 1));
}

#[tokio::test]
async fn trials_that_wait_end_with_the_evaluation_once_the_cap_is_reached() {
    let (over, asked) = four_at_once(1_200).await;

    let EvaluationEnding::Capped(cap) = &over.ending else {
        panic!("it ended as {:?}", over.ending);
    };
    assert!(
        matches!(cap.kind, ActonAIErrorKind::TokenCapReached { .. }),
        "{cap}"
    );
    assert_eq!((over.results.summary.trials, asked), (1, 1));
}

#[tokio::test]
async fn a_trial_that_waits_for_room_stops_with_the_evaluation() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let server = MockServer::start_looping(vec![endless()]).await;
    let place = Place::new(&server, "[budget.provider_tokens]\nlocal = 1000\n");
    let setup = EvalSetup::new(place.dataset(&[case("a"), case("b")])).at_once(2);
    let evaluation = place.prepare(setup).await;
    let (front_end, mut hears) = front_end(&mut runtime).await;
    evaluation
        .handle()
        .ask(StartEvaluation::new(&front_end))
        .await
        .expect("it answers");
    for _ in 0..2 {
        assert!(matches!(next(&mut hears).await, Heard::Started(_)));
    }

    evaluation.handle().send(StopEvaluation).await;

    let (_, over) = until_over(&mut hears).await;
    assert_eq!(over.ending, EvaluationEnding::Stopped);
    assert!(server.request_count() <= 1);
    end(evaluation).await;
}

#[tokio::test]
async fn a_bar_already_out_of_reach_is_missed_although_a_cap_was_reached() {
    let (over, wrote, _) = capped("no", Bar::every_trial()).await;
    assert!(matches!(over.ending, EvaluationEnding::Capped(_)));
    assert!(!over.results.verdict.undecided && !over.results.verdict.passed);
    assert!(!wrote);

    let (over, ..) = capped("no", Bar::default().fail_under(0.75)).await;
    assert!(
        over.results.verdict.undecided,
        "three more could have passed"
    );
}

#[tokio::test]
async fn a_key_in_an_answer_reaches_the_grader_and_nobody_after_it() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let server = MockServer::start(vec![Round::text(&format!("yes, {KEY}"))]).await;
    let place = Place::new(&server, "");
    let graded = Arc::new(Mutex::new(String::new()));
    let seen = Arc::clone(&graded);
    let grader = Grader::function("judge", move |graded| {
        *seen.lock().expect("the lock") = graded.answer.clone();
        async { Judgement::failed(format!("it gives away {KEY}")) }
    });
    let setup = EvalSetup::new(place.dataset(&[case("a")]))
        .grader(grader)
        .out(place.out());
    let evaluation = place.prepare(setup).await;
    let (front_end, mut hears) = front_end(&mut runtime).await;
    let start = StartEvaluation::new(&front_end);
    evaluation.handle().ask(start).await.expect("it answers");

    let (heard, over) = until_over(&mut hears).await;

    assert!(graded.lock().expect("the lock").contains(KEY));
    let so_far = evaluation
        .handle()
        .ask(ReadEvaluation)
        .await
        .expect("so far");
    for told in [
        format!("{heard:?}"),
        format!("{over:?}"),
        format!("{so_far:?}"),
        read(&place.results_file()),
    ] {
        assert!(!told.contains(KEY), "{told}");
        assert!(told.contains("yes, [redacted]"), "{told}");
        assert!(told.contains("it gives away [redacted]"), "{told}");
    }
    end(evaluation).await;
}

#[tokio::test]
async fn what_would_fail_every_trial_is_said_before_any_is_paid_for() {
    let server = MockServer::start(Vec::new()).await;
    let place = Place::new(&server, "");
    let refused = async |setup: EvalSetup| {
        let error = Evaluation::prepare(place.job(), setup).await;
        error.expect_err("it was prepared").kind
    };

    let unchecked = json!({ "id": "loose", "input": "Hello?" });
    let setup = EvalSetup::new(place.dataset(&[case("a"), unchecked.clone()]));
    let kind = refused(setup.clone()).await;
    assert!(
        matches!(&kind, EvaluationErrorKind::NothingChecked { case, .. } if case == "loose"),
        "{kind:?}"
    );
    // A grader checks it.
    let judged = setup.grader(Grader::function("judge", |_| async { Judgement::Passed }));
    end(place.prepare(judged).await).await;

    let no_input = json!({ "id": "bare", "params": { "x": "1" }, "expect": { "contains": "a" } });
    assert_eq!(
        refused(EvalSetup::new(place.dataset(&[no_input]))).await,
        EvaluationErrorKind::NoInput {
            case: "bare".to_string(),
            job: "ask".to_string(),
        }
    );

    let other = json!({
        "schemaVersion": 1,
        "dataset": { "path": "x", "blake3": "x", "cases": 1 },
        "cases": [{ "id": "z", "pass_rate": 1.0 }],
    });
    let path = place.home.path().join("other.json");
    std::fs::write(&path, other.to_string()).expect("a file");
    let baseline = Baseline::read(&path).expect("it reads");
    let setup = EvalSetup::new(place.dataset(&[case("a")])).baseline(baseline);
    let kind = refused(setup).await;
    assert!(
        matches!(kind, EvaluationErrorKind::NothingToCompare { .. }),
        "{kind:?}"
    );

    // A file is in the way of the folder.
    let setup = EvalSetup::new(place.dataset(&[case("a")])).out(&path);
    let kind = refused(setup).await;
    assert!(
        matches!(kind, EvaluationErrorKind::NoFolder { .. }),
        "{kind:?}"
    );
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn cases_the_job_cannot_run_as_they_were_recorded_are_named() {
    let server = MockServer::start(Vec::new()).await;
    let place = Place::new(&server, "");
    let mut searched = case("a");
    searched["meta"] = json!({ "live_tools": ["web_search"] });

    let evaluation = place
        .prepare(EvalSetup::new(place.dataset(&[searched])))
        .await;

    assert_eq!(
        evaluation.notices(),
        [EvalNotice::LiveToolsMissing {
            cases: 1,
            tools: vec!["web_search".to_string()],
        }]
    );
    end(evaluation).await;
}

#[tokio::test]
async fn an_evaluation_beside_an_engine_is_on_its_books() {
    let round = Round::text("yes").with_usage(1_000_000, 0);
    let server = MockServer::start_looping(vec![round]).await;
    let place = Place::new(&server, "");
    let engine = ActonAI::builder()
        .app_name("evaluations-beside")
        .provider_named(
            "local",
            ProviderConfig::openai_compatible(server.base_url(), "mock-model"),
        )
        .pricing("local", ModelPricing::from_dollars_per_mtok(3.0, 15.0))
        .launch()
        .await
        .expect("the engine launches");

    let setup = EvalSetup::new(place.dataset(&[case("a"), case("b")])).at_once(2);
    let evaluation = Evaluation::prepare_beside(place.job(), setup, &engine)
        .await
        .expect("the evaluation is ready");
    let over = evaluation.run().await.expect("it runs");

    assert_eq!(over.results.summary.cost_usd, Some(6.0));
    assert_eq!(over.file, None, "no folder was named");
    end(evaluation).await;
    let spent = engine.usage().await.expect("the books").cost;
    assert_eq!(spent.map(|cost| cost.total_microusd), Some(6_000_000));
    engine.shutdown().await.expect("the engine stops");
}
