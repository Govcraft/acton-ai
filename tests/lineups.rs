//! Running one dataset over several models from a program.
//!
//! Under test here: what [`Lineup`] promises. Candidates that share a
//! machine or a cap run in turn and others side by side, an actor hears each
//! candidate and one end, a cap ends only those it covers, a job that can
//! change files gives each trial its own copy of them, no copy is left
//! behind, and what cannot work is said before any model is asked.
//!
//! Nothing sleeps. A test that waits for good fails by the runner's time
//! limit.

mod mock_llm;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use acton_ai::accounting::Budget;
use acton_ai::eval::{
    Candidate, CandidateOver, CandidateStarted, CandidateState, DatasetFile, EvalFolder,
    EvalResults, EvalSetup, Evaluation, Grader, Lineup, LineupErrorKind, LineupNotice, LineupOver,
    LineupResults, LineupSetup, ReadLineup, StartLineup, StopLineup, TrialFinished, TrialStarted,
    WhyInTurn, WhyNotFinished,
};
use acton_ai::job::{JobOverrides, JobSetup};
use acton_ai::llm::SamplingParams;
use acton_ai::prelude::*;
use mock_llm::{MockServer, Round};
use serde_json::json;
use tokio::sync::{mpsc, Barrier};

const LIMIT: Duration = Duration::from_secs(20);

/// A repository or a plain folder, a configuration and a dataset.
struct Place {
    home: tempfile::TempDir,
    toml: String,
}

impl Place {
    /// One provider on this machine for each server, called `a`, `b` and so
    /// on. `toml` is the rest of the configuration.
    fn new(servers: &[&MockServer], toml: &str) -> Self {
        let home = tempfile::tempdir().expect("a folder");
        std::fs::create_dir(home.path().join("work")).expect("a workspace");
        // No sandbox: it needs a second copy of the program that a test is
        // not.
        let mut whole = "default_provider = \"a\"\n".to_string();
        for (name, server) in ["a", "b", "c"].iter().zip(servers) {
            whole += &format!(
                "[providers.{name}]\ntype = \"openai-compatible\"\nmodel = \"model-{name}\"\n\
                 base_url = \"{}\"\n",
                server.base_url()
            );
        }
        whole += "[sandbox]\nenabled = false\n[jobs.ask]\nsystem_prompt = \"Answer.\"\n";
        let toml = whole + toml;
        Self { home, toml }
    }

    fn work(&self) -> PathBuf {
        self.home.path().join("work")
    }

    fn job(&self) -> JobSetup {
        let config = acton_ai::config::from_str(&self.toml).expect("the configuration reads");
        JobSetup::new(config, "ask", self.work())
    }

    /// As many cases, each of which passes when the answer has "yes" in it.
    fn eval(&self, cases: usize) -> EvalSetup {
        let path = self.home.path().join("cases.jsonl");
        let line = |id| json!({ "id": format!("case-{id}"), "input": "Is it?", "expect": { "contains": "yes" } });
        let lines: Vec<String> = (0..cases).map(|id| line(id).to_string()).collect();
        std::fs::write(&path, lines.join("\n")).expect("the dataset is written");
        let dataset = DatasetFile::read(&path).expect("the dataset reads");
        EvalSetup::new(dataset).out(self.out())
    }

    fn out(&self) -> PathBuf {
        self.home.path().join("out")
    }

    /// Makes the workspace a repository with one file that is committed.
    fn committed(&self) {
        std::fs::write(self.work().join("notes.txt"), "as it was\n").expect("written");
        for arguments in [
            &["init", "--quiet"][..],
            &["add", "."],
            &[
                "-c",
                "user.name=A Person",
                "-c",
                "user.email=person@example.invalid",
                "commit",
                "--quiet",
                "-m",
                "first",
            ],
        ] {
            let git = Command::new("git")
                .current_dir(self.work())
                .args(arguments)
                .status();
            assert!(git.expect("git runs").success());
        }
    }
}

/// `names` as candidates that each ask the provider of that name.
fn setup(eval: EvalSetup, names: &[&str]) -> LineupSetup {
    let candidate = |name: &&str| Candidate::new(*name).provider(*name);
    let candidates = names.iter().map(candidate);
    candidates.fold(LineupSetup::new(eval), LineupSetup::candidate)
}

/// An answer that is not over before a test is.
fn endless() -> Round {
    Round::text_by_word(&"word ".repeat(100_000)).paced(Duration::from_millis(20))
}

async fn end(lineup: Lineup) {
    let used = lineup.shutdown(LIMIT).await;
    assert!(used.usage.settled, "everything was over");
    used.usage.stopped.expect("it stops");
    assert_eq!(used.copies_left, None);
}

fn names(results: &LineupResults) -> (Vec<&str>, Vec<&str>) {
    let finished = results.finished.iter().map(|it| it.name.as_str());
    let others = results.not_finished.iter().map(|it| it.name.as_str());
    (finished.collect(), others.collect())
}

/// What a front end hears.
#[derive(Debug)]
enum Heard {
    Began(CandidateStarted),
    Trial(TrialStarted),
    TrialOver(TrialFinished),
    CandidateOver(Box<CandidateOver>),
    Over(Box<LineupOver>),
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

type Hears = mpsc::UnboundedReceiver<Heard>;

/// An actor of the program's, in a runtime of its own.
async fn front_end(runtime: &mut ActorRuntime) -> (ActorHandle, Hears) {
    let (heard, hears) = mpsc::unbounded_channel();
    let mut actor = runtime.new_actor::<FrontEnd>();
    actor.model.heard = Some(heard);
    actor.mutate_on_sync::<CandidateStarted>(|actor, ctx| {
        actor.model.hears(Heard::Began(ctx.message().clone()));
    });
    actor.mutate_on_sync::<TrialStarted>(|actor, ctx| {
        actor.model.hears(Heard::Trial(ctx.message().clone()));
    });
    actor.mutate_on_sync::<TrialFinished>(|actor, ctx| {
        actor.model.hears(Heard::TrialOver(ctx.message().clone()));
    });
    actor.mutate_on_sync::<CandidateOver>(|actor, ctx| {
        actor
            .model
            .hears(Heard::CandidateOver(Box::new(ctx.message().clone())));
    });
    actor.mutate_on_sync::<LineupOver>(|actor, ctx| {
        let over = Box::new(ctx.message().clone());
        actor.model.hears(Heard::Over(over));
    });
    (actor.start().await, hears)
}

async fn next(hears: &mut Hears) -> Heard {
    hears.recv().await.expect("the front end is there")
}

/// Every word up to the end, and the end.
async fn until_over(hears: &mut Hears) -> (Vec<Heard>, Box<LineupOver>) {
    let mut before = Vec::new();
    loop {
        match next(hears).await {
            Heard::Over(over) => return (before, over),
            heard => before.push(heard),
        }
    }
}

async fn started(lineup: &Lineup, front_end: &ActorHandle) {
    let start = StartLineup::new(front_end);
    let started = lineup.handle().ask(start).await.expect("it answers");
    started.result.expect("it starts");
}

#[tokio::test]
async fn two_models_on_one_machine_run_in_turn_and_are_set_side_by_side() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let good = MockServer::start_looping(vec![Round::text("yes")]).await;
    let bad = MockServer::start_looping(vec![Round::text("no")]).await;
    let place = Place::new(&[&bad, &good], "");
    let lineup = Lineup::prepare(place.job(), setup(place.eval(6).at_once(3), &["a", "b"]))
        .await
        .expect("it is ready");
    assert_eq!((lineup.trials(), lineup.candidates().len()), (12, 2));
    assert_eq!(lineup.candidates()[0].at_once, 1);
    let both = || vec!["a".to_string(), "b".to_string()];
    assert_eq!(
        lineup.notices(),
        [
            LineupNotice::InTurn {
                candidates: both(),
                why: vec![WhyInTurn::ThisMachine],
            },
            LineupNotice::OneTrialAtATime { candidates: both() },
        ]
    );
    assert_eq!(good.request_count() + bad.request_count(), 0);

    let (front_end, mut hears) = front_end(&mut runtime).await;
    started(&lineup, &front_end).await;
    let (heard, over) = until_over(&mut hears).await;

    // Each trial is of the candidate that began last.
    let (mut order, mut now, mut trials) = (Vec::new(), None, 0);
    for heard in &heard {
        match heard {
            Heard::Began(it) => {
                order.push(format!("{} began", it.name));
                now = Some(it.evaluation.clone());
            }
            Heard::Trial(it) => assert_eq!(Some(&it.id), now.as_ref()),
            Heard::TrialOver(it) => {
                assert_eq!(Some(&it.id), now.as_ref());
                trials += 1;
            }
            Heard::CandidateOver(it) => {
                assert_eq!(it.over.results.summary.trials, 6);
                order.push(format!("{} over", it.name));
            }
            Heard::Over(_) => unreachable!("the end comes last"),
        }
    }
    assert_eq!(order, ["a began", "a over", "b began", "b over"]);
    assert_eq!(trials, 12);

    assert!(!over.stopped);
    assert_eq!(&over.id, lineup.id());
    assert_eq!(names(&over.results), (vec!["a", "b"], vec![]));
    assert_eq!(over.results.best().map(|it| it.name.as_str()), Some("b"));
    let file = place.out().join("lineup.json");
    assert_eq!(over.file.as_ref(), Some(&file));
    let saved = LineupResults::read(&file).expect("it reads");
    assert_eq!(saved, over.results);
    let of_b = saved.finished[1].file_beside(&file).expect("a name");
    assert_eq!(of_b, place.out().join("b/results.json"));
    assert!(acton_ai::eval::Baseline::read(&of_b).is_ok());

    let so_far = lineup.handle().ask(ReadLineup).await.expect("so far");
    let done = |state: &CandidateState| matches!(state, CandidateState::Over(_));
    assert!(so_far.candidates.iter().all(|it| done(&it.state)));
    let again = StartLineup::new(&front_end);
    let again = lineup.handle().ask(again).await.expect("it answers");
    let error = again.result.expect_err("it ran twice");
    assert_eq!(error.kind, LineupErrorKind::StartedAlready);
    end(lineup).await;
    assert!(hears.try_recv().is_err(), "there is one end");
}

/// A client that answers only once the other one is asked as well.
#[derive(Debug)]
struct Meets(Arc<Barrier>);

#[async_trait]
impl LLMClient for Meets {
    async fn send_request(&self, _: ClientRequest<'_>) -> Result<LLMClientResponse, LLMError> {
        self.0.wait().await;
        Ok(LLMClientResponse::new("yes", StopReason::EndTurn))
    }

    fn provider_name(&self) -> &'static str {
        "meets"
    }
}

#[tokio::test]
async fn models_that_share_nothing_run_side_by_side() {
    let server = MockServer::start_looping(vec![Round::text("yes")]).await;
    let place = Place::new(&[&server], "");
    let both = Arc::new(Barrier::new(2));
    let job = place.job().building(move |mut builder| {
        for name in ["one", "other"] {
            let client = Arc::new(Meets(Arc::clone(&both)));
            builder = builder.provider_client(name, ProviderConfig::custom(name), client);
        }
        builder
    });
    let lineup = Lineup::prepare(job, setup(place.eval(6).at_once(1), &["one", "other"]))
        .await
        .expect("it is ready");
    assert_eq!(lineup.notices(), []);

    // In turn neither would ever answer.
    let over = lineup.run().await.expect("it runs");

    assert_eq!(names(&over.results), (vec!["one", "other"], vec![]));
    assert_eq!(over.results.best(), None);
    end(lineup).await;
}

#[tokio::test]
async fn a_stop_ends_all_that_run_and_those_that_wait_never_begin() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let slow = MockServer::start(vec![Round::text("yes"), endless()]).await;
    let other = MockServer::start_looping(vec![Round::text("yes")]).await;
    let place = Place::new(&[&slow, &other], "");
    let lineup = Lineup::prepare(place.job(), setup(place.eval(3), &["a", "b"]))
        .await
        .expect("it is ready");
    let (front_end, mut hears) = front_end(&mut runtime).await;
    started(&lineup, &front_end).await;
    loop {
        if matches!(next(&mut hears).await, Heard::Trial(it) if it.case == "case-1") {
            break;
        }
    }
    let so_far = lineup.handle().ask(ReadLineup).await.expect("so far");
    assert!(!so_far.over);
    let [first, second] = so_far.candidates.as_slice() else {
        panic!("{so_far:?}");
    };
    assert!(
        matches!(&first.state, CandidateState::Running { done: 1, trials, .. } if trials.len() == 1),
        "{first:?}"
    );
    assert!(matches!(second.state, CandidateState::Waiting));

    lineup.handle().send(StopLineup).await;
    let (_, over) = until_over(&mut hears).await;

    assert!(over.stopped);
    assert_eq!(names(&over.results), (vec![], vec!["a", "b"]));
    let left: Vec<_> = over
        .results
        .not_finished
        .iter()
        .map(|it| (it.done, it.of, it.why.clone()))
        .collect();
    let stopped = WhyNotFinished::Stopped;
    assert_eq!(left, [(1, 3, stopped.clone()), (0, 3, stopped)]);
    assert_eq!(other.request_count(), 0);
    assert!(over.file.is_some(), "a trial was paid for");
    end(lineup).await;
}

#[tokio::test]
async fn a_lineup_without_all_results_leaves_one_that_has_them() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let server = MockServer::start_looping(vec![Round::text("yes")]).await;
    let place = Place::new(&[&server, &server], "");
    let prepare = || async {
        let eval = place.eval(3).out(place.home.path().join("out"));
        let lineup = Lineup::prepare(place.job(), setup(eval, &["a", "b"])).await;
        lineup.expect("it is ready")
    };
    let file = place.home.path().join("out/lineup.json");

    let lineup = prepare().await;
    let over = lineup.run().await.expect("it runs");
    end(lineup).await;
    assert_eq!(
        (&over.file, &over.earlier_file),
        (&Some(file.clone()), &None)
    );
    let out = place.home.path().join("out");
    let before = files_in(&out);
    let first = over.id.clone();

    // Stopped as the second model begins.
    let lineup = prepare().await;
    let (front, mut hears) = front_end(&mut runtime).await;
    started(&lineup, &front).await;
    while !matches!(next(&mut hears).await, Heard::CandidateOver(_)) {}
    lineup.handle().send(StopLineup).await;
    let (_, over) = until_over(&mut hears).await;
    end(lineup).await;

    let unfinished = out.join("unfinished");
    assert_eq!(over.file, Some(unfinished.join("lineup.json")));
    assert_eq!(over.earlier_file, Some(file.clone()));
    let mut now = files_in(&out);
    now.retain(|name, _| !name.starts_with("unfinished"));
    assert_eq!(now, before, "the earlier one and all it names");
    let part = LineupResults::read(&unfinished.join("lineup.json")).expect("it reads");
    fits(&part, &unfinished.join("lineup.json"));

    // The next one that is complete takes the place of both.
    let lineup = prepare().await;
    let over = lineup.run().await.expect("it runs");
    end(lineup).await;
    assert_eq!(
        (&over.file, &over.earlier_file),
        (&Some(file.clone()), &None)
    );
    assert_ne!(over.id, first);
    assert!(!unfinished.exists());
    let saved = LineupResults::read(&file).expect("it reads");
    assert_eq!(saved, over.results);
    fits(&saved, &file);
    let names = |files: &BTreeMap<PathBuf, String>| files.keys().cloned().collect::<Vec<_>>();
    assert_eq!(names(&files_in(&out)), names(&before));
}

/// Every evaluation that `lineup`, read from `file`, names is there, and has
/// its records.
fn fits(lineup: &LineupResults, file: &Path) {
    for candidate in &lineup.finished {
        let of = candidate.file_beside(file).expect("a name");
        let results = EvalResults::read(&of).expect("its results are there");
        assert_eq!(results.id, candidate.id);
        for trial in results.cases.iter().flat_map(|case| &case.trials) {
            let record = trial.record.as_ref().expect("a record");
            assert!(of.with_file_name("").join(record).exists());
        }
    }
}

/// Every file below `folder` by its name in there, with what it holds.
fn files_in(folder: &Path) -> BTreeMap<PathBuf, String> {
    let mut files = BTreeMap::new();
    let mut folders = vec![folder.to_path_buf()];
    while let Some(next) = folders.pop() {
        for entry in std::fs::read_dir(next).expect("a folder").flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else {
                let name = path.strip_prefix(folder).expect("in there").to_path_buf();
                files.insert(name, std::fs::read_to_string(&path).expect("text"));
            }
        }
    }
    files
}

#[tokio::test]
async fn a_lineup_that_cannot_take_the_place_of_the_earlier_leaves_it_whole() {
    let server = MockServer::start_looping(vec![Round::text("yes")]).await;
    let place = Place::new(&[&server, &server], "");
    let run = || async {
        let setup = setup(place.eval(1), &["a", "b"]);
        let lineup = Lineup::prepare(place.job(), setup).await;
        let lineup = lineup.expect("it is ready");
        let over = lineup.run().await.expect("it runs");
        end(lineup).await;
        over
    };
    let first = run().await;
    let file = first.file.expect("a file");
    let mut before = files_in(&place.out());
    // The last model's records can't come here.
    std::fs::remove_dir_all(place.out().join("b/records")).expect("removed");
    std::fs::write(place.out().join("b/records"), "mine").expect("written");
    before.retain(|name, _| !name.starts_with("b/records"));
    before.insert("b/records".into(), "mine".to_string());

    let over = run().await;

    let why = over.not_written.expect("it says why");
    assert!(why.contains("did not take the place"), "{why}");
    let unfinished = place.out().join("unfinished/lineup.json");
    assert_eq!(over.file, Some(unfinished.clone()));
    assert_eq!(over.earlier_file, Some(file));
    fits(&over.results, &unfinished);
    let mut now = files_in(&place.out());
    now.retain(|name, _| !name.starts_with("unfinished"));
    assert_eq!(now, before);
}

#[tokio::test]
async fn results_that_a_killed_program_left_are_named() {
    let server = MockServer::start_looping(vec![Round::text("yes")]).await;
    let place = Place::new(&[&server, &server], "");
    // Killed while it took the place of another: no `lineup.json` is there.
    let unfinished = place.out().join("unfinished");
    std::fs::create_dir_all(unfinished.join("a")).expect("a folder");
    std::fs::write(unfinished.join("a/results.json"), "{}").expect("written");

    let lineup = Lineup::prepare(place.job(), setup(place.eval(1), &["a", "b"])).await;
    let lineup = lineup.expect("it is ready");

    let left_over = LineupNotice::LeftOver { folder: unfinished };
    assert!(lineup.notices().contains(&left_over));
    end(lineup).await;
}

#[tokio::test]
async fn a_lineup_makes_room_once_and_keeps_all_its_models() {
    let server = MockServer::start_looping(vec![Round::text("yes")]).await;
    let place = Place::new(&[&server, &server], "");
    let kept = place.home.path().join("kept");
    let run = |name: &'static str, limit| {
        let eval = place.eval(1).out(kept.join(name)).with_limit_mb(limit);
        let setup = setup(eval, &["a", "b"]);
        let job = place.job();
        async move {
            let lineup = Lineup::prepare(job, setup).await.expect("it is ready");
            lineup.run().await.expect("it runs");
            lineup.shutdown(LIMIT).await.removed
        }
    };
    assert_eq!(run("old", 0).await, Vec::<PathBuf>::new());
    let of_a = kept.join("old/a/records/0001-case-0-t1.json");
    let mut record = std::fs::read(&of_a).expect("a record");
    record.resize(record.len() + 1024 * 1024, b' ');
    std::fs::write(&of_a, record).expect("written");

    let removed = run("new", 1).await;

    let kept = kept.canonicalize().expect("a path");
    assert_eq!(removed, vec![kept.join("old")], "its models remove nothing");
    assert!(!kept.join("old").exists());
    for file in ["lineup.json", "a/results.json", "b/results.json"] {
        assert!(kept.join("new").join(file).exists(), "{file}");
    }
}

#[tokio::test]
async fn a_stop_right_behind_a_start_is_not_lost() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let server = MockServer::start_looping(vec![Round::text("yes")]).await;
    let place = Place::new(&[&server, &server], "");
    let prepare = || async {
        let setup = setup(place.eval(12), &["a", "b"]);
        let lineup = Lineup::prepare(place.job(), setup).await;
        lineup.expect("it is ready")
    };

    // Both are in the mailbox before the line-up looks at the first.
    let lineup = prepare().await;
    let (front, mut hears) = front_end(&mut runtime).await;
    lineup.handle().send(StartLineup::new(&front)).await;
    lineup.handle().send(StopLineup).await;
    let (_, over) = until_over(&mut hears).await;
    assert!(over.stopped);
    assert_eq!(names(&over.results), (vec![], vec!["a", "b"]));
    end(lineup).await;

    // The same as the next model in the lane begins.
    let lineup = prepare().await;
    let (front, mut hears) = front_end(&mut runtime).await;
    started(&lineup, &front).await;
    while !matches!(next(&mut hears).await, Heard::CandidateOver(_)) {}
    lineup.handle().send(StopLineup).await;
    let (_, over) = until_over(&mut hears).await;
    assert!(over.stopped);
    assert_eq!(names(&over.results), (vec!["a"], vec!["b"]));
    end(lineup).await;
}

#[tokio::test]
async fn the_line_up_stops_when_its_front_end_does() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let slow = MockServer::start(vec![endless()]).await;
    let place = Place::new(&[&slow, &slow], "");
    let lineup = Lineup::prepare(place.job(), setup(place.eval(2), &["a", "b"]))
        .await
        .expect("it is ready");
    let (front_end, mut hears) = front_end(&mut runtime).await;
    started(&lineup, &front_end).await;
    while !matches!(next(&mut hears).await, Heard::Trial(_)) {}

    front_end.stop().await.expect("the front end stops");

    // It ends by itself: nobody told it to stop.
    loop {
        if lineup.handle().ask(ReadLineup).await.expect("so far").over {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(!place.out().join("lineup.json").exists(), "none finished");
    end(lineup).await;
}

#[tokio::test]
async fn a_cap_ends_the_models_it_covers_and_the_others_finish() {
    let round = || vec![Round::text("yes").with_usage(1_200, 0)];
    let (dear, free) = (
        MockServer::start_looping(round()).await,
        MockServer::start_looping(round()).await,
    );
    let place = Place::new(&[&dear, &free], "[budget.provider_tokens]\na = 1000\n");
    let hot = SamplingParams {
        temperature: Some(1.0),
        ..SamplingParams::default()
    };
    let setup = setup(place.eval(2), &["a", "b"])
        .candidate(Candidate::new("a, hot").provider("a").sampling(hot));
    let lineup = Lineup::prepare(place.job(), setup).await.expect("ready");
    // The two that spend under it are in one lane anyway, being on one
    // machine; the notice names the cap as well.
    let setting = ["budget", "provider_tokens", "a"].map(String::from);
    let cap = WhyInTurn::OneCap {
        setting: setting.to_vec(),
    };
    assert!(
        lineup
            .notices()
            .iter()
            .any(|notice| matches!(notice, LineupNotice::InTurn { why, .. } if why.contains(&cap))),
        "{:?}",
        lineup.notices()
    );

    let over = lineup.run().await.expect("it runs");

    assert_eq!(names(&over.results), (vec!["b"], vec!["a", "a, hot"]));
    let [first, hot] = over.results.not_finished.as_slice() else {
        panic!("{:?}", over.results.not_finished);
    };
    assert_eq!((first.done, hot.done), (1, 0));
    for capped in [first, hot] {
        assert!(
            matches!(&capped.why, WhyNotFinished::Capped { cap } if cap.contains("provider_tokens.a")),
            "{capped:?}"
        );
    }
    assert!(!place.out().join("a/results.json").exists());
    assert!(place.out().join("b/results.json").exists());
    // One set of books: the second of the two was refused what the first
    // had spent.
    assert_eq!(dear.request_count(), 1);
    let usage = lineup.shutdown(LIMIT).await.usage;
    let requests = usage.usage.expect("there are books").requests;
    assert_eq!(requests, 3);
}

/// The command that judges looks at the files, so it has to be shown those
/// of the model it judges.
#[cfg(unix)]
#[tokio::test]
async fn a_grader_judges_the_files_of_the_model_it_is_asked_about() {
    let writes = |text: &str| {
        let note = json!({ "path": "notes.txt", "content": text });
        vec![
            Round::tool_call("call_1", "write_file", note),
            Round::text("yes"),
        ]
    };
    let (right, wrong) = (
        MockServer::start_looping(writes("right\n")).await,
        MockServer::start_looping(writes("wrong\n")).await,
    );
    let place = Place::new(&[&right, &wrong], "tools = [\"write_file\"]\n");
    place.committed();
    // By the folder it runs in, and by the one it is told.
    for line in [
        "grep -q right notes.txt",
        "grep -q right \"$ACTON_EVAL_WORKSPACE/notes.txt\"",
    ] {
        let eval = place.eval(1).grader(Grader::command(line));
        let lineup = Lineup::prepare(place.job(), setup(eval, &["a", "b"]))
            .await
            .expect("it is ready");
        let over = lineup.run().await.expect("it runs");
        let passed: Vec<_> = over
            .results
            .finished
            .iter()
            .map(|it| (it.name.as_str(), it.summary.passed))
            .collect();
        assert_eq!(passed, [("a", 1), ("b", 0)], "{line}");
        end(lineup).await;
    }
}

#[tokio::test]
async fn what_cannot_work_is_said_before_any_model_is_asked() {
    let server = MockServer::start_looping(vec![Round::text("yes")]).await;
    let servers = [&server, &server];
    let refused = async |place: &Place, setup: LineupSetup| {
        let error = Lineup::prepare(place.job(), setup).await;
        let error = error.expect_err("it can't run");
        assert_eq!(error.copies_left, None);
        error
    };
    let plain = Place::new(&servers, "");

    let error = refused(&plain, LineupSetup::new(plain.eval(1))).await;
    assert_eq!(error.kind, LineupErrorKind::Empty);
    let error = refused(&plain, setup(plain.eval(1), &["a", "a"])).await;
    assert!(matches!(error.kind, LineupErrorKind::SameName { name } if name == "a"));
    // The default provider and its name are one candidate.
    let twice = setup(plain.eval(1), &["a"]).candidate(Candidate::new("usual"));
    let error = refused(&plain, twice).await;
    assert_eq!(
        error.to_string(),
        "'a' and 'usual' ask the same model with the same settings"
    );
    let error = refused(&plain, setup(plain.eval(1), &["a", "nobody"])).await;
    let LineupErrorKind::Candidate { name, .. } = &error.kind else {
        panic!("{error:?}");
    };
    assert_eq!(name, "nobody");

    // A tool that writes needs a repository to copy.
    let writes = Place::new(&servers, "tools = [\"write_file\"]\n");
    let error = refused(&writes, setup(writes.eval(1), &["a", "b"])).await;
    let LineupErrorKind::NotInGit { workspace } = &error.kind else {
        panic!("{error:?}");
    };
    let work = writes.work().canonicalize().expect("it is there");
    assert_eq!(*workspace, work);

    // And a workspace that such a copy has.
    let ignored = Place::new(&servers, "tools = [\"write_file\"]\n");
    ignored.committed();
    std::fs::write(ignored.work().join(".gitignore"), "build/\n").expect("written");
    for name in ["build", "empty"] {
        let folder = ignored.work().join(name);
        std::fs::create_dir(&folder).expect("made");
        if name == "build" {
            std::fs::write(folder.join("made"), "").expect("written");
        }
        let config = acton_ai::config::from_str(&ignored.toml).expect("it reads");
        let job = JobSetup::new(config, "ask", &folder);
        let error = Lineup::prepare(job, setup(ignored.eval(1), &["a", "b"]))
            .await
            .expect_err("no copy has it");
        assert!(
            matches!(error.kind, LineupErrorKind::LeftOutByGit { .. }),
            "{error:?}"
        );
    }

    // An MCP server that does not start is the candidate's that comes first.
    let mcp = "tools = [\"write_file\"]\n[mcp_servers.gone]\ncommand = \"/nowhere/at-all\"\n";
    let mcp = Place::new(&servers, mcp);
    mcp.committed();
    let error = refused(&mcp, setup(mcp.eval(1), &["a", "b"])).await;
    let LineupErrorKind::Candidate { name, .. } = &error.kind else {
        panic!("{error:?}");
    };
    assert_eq!(name, "a");
    assert!(error.to_string().contains("gone"), "{error}");

    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn a_line_up_beside_an_engine_is_on_its_books() {
    let round = Round::text("yes").with_usage(100, 10);
    let server = MockServer::start_looping(vec![round]).await;
    let place = Place::new(&[&server, &server], "");
    let provider = || ProviderConfig::openai_compatible(server.base_url(), "mock-model");
    let engine = ActonAI::builder()
        .app_name("lineups-beside")
        .provider_named("a", provider())
        .provider_named("b", provider())
        .default_provider("a")
        .budget(Budget::for_provider_tokens("b", 1_000_000))
        .launch()
        .await
        .expect("the engine launches");
    let setup = setup(place.eval(2), &["a", "b"]);
    let lineup = Lineup::prepare_beside(place.job(), setup, &engine)
        .await
        .expect("it is ready");

    let over = lineup.run().await.expect("it runs");

    assert_eq!(over.results.finished.len(), 2);
    end(lineup).await;
    let usage = engine.usage().await.expect("the books");
    assert_eq!(usage.requests, 4);
    engine.shutdown().await.expect("the engine stops");
}

#[tokio::test]
async fn the_last_results_of_a_model_are_found_alone_and_in_a_line_up() {
    let server = MockServer::start_looping(vec![Round::text("yes")]).await;
    let place = Place::new(&[&server, &server], "");
    let all = place.home.path().join("all");
    // A field with a key is not in the results as it was sent.
    let extra = json!({ "api_key": "sk-not-a-real-key-0123456789", "tier": "slow" });
    let warm = SamplingParams {
        temperature: Some(0.7),
        extra_body: serde_json::from_value(extra).expect("request fields"),
        ..SamplingParams::default()
    };
    let cool = SamplingParams {
        temperature: Some(0.1),
        ..warm.clone()
    };

    let eval = place.eval(2).out(all.join("z-alone"));
    let over = JobOverrides::default().sampling(warm.clone());
    let job = place.job().overriding(over);
    let alone = Evaluation::prepare(job, eval).await.expect("it is ready");
    alone.run().await.expect("it runs");
    let asked_alone = alone.facts();
    alone.shutdown(LIMIT).await.usage.stopped.expect("it stops");

    let eval = place.eval(2).out(all.join("a-line-up"));
    let candidates = LineupSetup::new(eval)
        .candidate(Candidate::new("cool").provider("a").sampling(cool))
        .candidate(Candidate::new("b").provider("b").sampling(warm));
    let lineup = Lineup::prepare(place.job(), candidates)
        .await
        .expect("it is ready");
    lineup.run().await.expect("it runs");
    let asked: Vec<_> = lineup.candidates().into_iter().map(|it| it.job).collect();
    end(lineup).await;

    let found = |asked, cases: [&str; 1]| {
        let earlier = EvalFolder::at(&all).last_of(asked, cases)?;
        let file = earlier.file.strip_prefix(&all).expect("it is in there");
        Some(file.to_path_buf())
    };
    let file = |of: &str| Some(PathBuf::from(of).join("results.json"));
    assert_eq!(found(&asked_alone, ["case-0"]), file("z-alone"));
    assert_eq!(found(&asked[0], ["case-1"]), file("a-line-up/cool"));
    assert_eq!(found(&asked[1], ["case-1"]), file("a-line-up/b"));
    assert_eq!(found(&asked[1], ["another"]), None, "they share no case");

    // Whichever model it asked, but not one of several.
    let last = EvalFolder::at(&all).last("ask", ["case-0"]);
    assert_eq!(
        last.map(|last| last.file),
        Some(all.join("z-alone/results.json"))
    );
}
