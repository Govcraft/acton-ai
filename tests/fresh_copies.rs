//! Trials that each work in a fresh copy of the files.
//!
//! Under test here: every trial of every model starts from the files and the
//! instructions as they were when the evaluation was prepared, all of them
//! count on one set of books and under one rate limit, what is closed to the
//! job's tools is in no copy, and however an evaluation ends no copy is left.
//!
//! Nothing sleeps. A test that waits for good fails by the runner's time
//! limit.
#![cfg(unix)]

mod mock_llm;

use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use acton_ai::eval::{
    Candidate, DatasetFile, EvalNotice, EvalSetup, Evaluation, EvaluationEnding,
    EvaluationErrorKind, Grader, Judgement, Lineup, LineupSetup, StartEvaluation, TrialStarted,
};
use acton_ai::job::{JobOverrides, JobSetup};
use acton_ai::prelude::*;
use mock_llm::{MockServer, Round};
use serde_json::json;
use tokio::sync::mpsc;

const LIMIT: Duration = Duration::from_secs(20);

/// A repository, a configuration and a dataset beside it.
struct Place {
    home: tempfile::TempDir,
    toml: String,
}

impl Place {
    /// `toml` is the configuration after the job's prompt.
    fn new(server: &MockServer, toml: &str) -> Self {
        let home = tempfile::tempdir().expect("a folder");
        let work = home.path().join("work");
        std::fs::create_dir(&work).expect("a workspace");
        std::fs::write(work.join("notes.txt"), "as it was\n").expect("written");
        std::fs::write(work.join("AGENTS.md"), "Say it in Dutch.\n").expect("written");
        git(&work, &["init", "--quiet"]);
        git(&work, &["add", "."]);
        git(&work, &["commit", "--quiet", "-m", "first"]);
        // No sandbox: it needs a second copy of the program that a test is
        // not.
        let toml = format!(
            "[providers.a]\ntype = \"openai-compatible\"\nmodel = \"model-a\"\nbase_url = \"{0}\"\n\
             [providers.b]\ntype = \"openai-compatible\"\nmodel = \"model-b\"\nbase_url = \"{0}\"\n\
             [sandbox]\nenabled = false\n[jobs.ask]\nsystem_prompt = \"Answer.\"\n{toml}",
            server.base_url()
        );
        let toml = format!("default_provider = \"a\"\n{toml}");
        Self { home, toml }
    }

    fn work(&self) -> PathBuf {
        self.home.path().join("work")
    }

    fn job(&self) -> JobSetup {
        let config = acton_ai::config::from_str(&self.toml).expect("the configuration reads");
        JobSetup::new(config, "ask", self.work())
    }

    /// One case that wants a "yes", so many times.
    fn eval(&self, trials: usize) -> EvalSetup {
        let path = self.home.path().join("cases.jsonl");
        let case = json!({ "id": "one", "input": "Is it?", "expect": { "contains": "yes" } });
        std::fs::write(&path, case.to_string()).expect("the dataset is written");
        let dataset = DatasetFile::read(&path).expect("the dataset reads");
        EvalSetup::new(dataset).trials(trials).in_a_copy()
    }
}

fn git(at: &Path, arguments: &[&str]) {
    let ran = Command::new("git")
        .current_dir(at)
        .args(["-c", "user.name=A Person"])
        .args(["-c", "user.email=person@example.invalid"])
        .args(arguments)
        .status();
    assert!(ran.expect("git runs").success(), "{arguments:?}");
}

/// A model that runs `command` and then says yes, for `at_once` trials that
/// go at once.
async fn runs(command: &str, at_once: usize) -> MockServer {
    let call = Round::tool_call("call_1", "bash", json!({ "command": command }));
    let calls = vec![call.with_usage(100, 10); at_once];
    let answers = vec![Round::text("yes").with_usage(100, 10); at_once];
    MockServer::start_looping([calls, answers].concat()).await
}

/// One that adds a line to the notes, for one trial at a time.
async fn writes_a_line() -> MockServer {
    runs("echo 'a model was here' >> notes.txt", 1).await
}

/// Where a trial worked, and what the notes held then.
type Seen = Arc<Mutex<Vec<(PathBuf, String)>>>;

/// Passes every answer and keeps what it saw of the files.
fn looks() -> (Grader, Seen) {
    let seen = Seen::default();
    let sees = Arc::clone(&seen);
    let grader = Grader::function("looks", move |graded| {
        let sees = Arc::clone(&sees);
        async move {
            let folder = graded.workspace.expect("it worked somewhere");
            let notes = std::fs::read_to_string(folder.join("notes.txt")).expect("read");
            sees.lock().expect("no panic").push((folder, notes));
            Judgement::Passed
        }
    });
    (grader, seen)
}

/// The folder that holds all copies, by one that a job works in.
fn copies_of(workspace: &Path) -> PathBuf {
    let mut above = workspace.ancestors();
    let named = |it: &&Path| {
        let name = it.file_name().unwrap_or_default().to_string_lossy();
        name.starts_with("acton-ai-eval-")
    };
    above.find(named).expect("it is in one").to_path_buf()
}

#[tokio::test]
async fn every_trial_of_every_model_starts_from_the_same_files() {
    let server = writes_a_line().await;
    let place = Place::new(&server, "tools = [\"bash\"]\n");
    // Not committed, and in the copies all the same.
    std::fs::write(place.work().join("notes.txt"), "not committed\n").expect("written");
    let (grader, seen) = looks();
    let setup = LineupSetup::new(place.eval(3).grader(grader))
        .candidate(Candidate::new("a").provider("a"))
        .candidate(Candidate::new("b").provider("b"));
    let lineup = Lineup::prepare(place.job(), setup).await;
    let lineup = lineup.expect("it is ready");
    let folder = copies_of(&lineup.candidates()[0].job.workspace);
    let mode = std::fs::metadata(&folder)
        .expect("it is there")
        .permissions();
    assert_eq!(mode.mode() & 0o777, 0o700);
    // What the person does from now on is not the trials' business.
    std::fs::write(place.work().join("notes.txt"), "changed since\n").expect("written");
    std::fs::write(place.work().join("AGENTS.md"), "Say it in French.\n").expect("written");

    let over = lineup.run().await.expect("it runs");

    assert_eq!(over.results.finished.len(), 2, "{over:?}");
    let seen = std::mem::take(&mut *seen.lock().expect("no panic"));
    let notes: Vec<_> = seen.iter().map(|(_, notes)| notes.as_str()).collect();
    assert_eq!(notes, ["not committed\na model was here\n"; 6]);
    let mut folders: Vec<_> = seen.iter().map(|(folder, _)| folder).collect();
    folders.sort();
    folders.dedup();
    assert_eq!(folders.len(), 6, "each had one of its own");
    assert!(folders.iter().all(|it| copies_of(it) == folder));
    // Each went when its trial was over.
    assert!(folders.iter().all(|it| !it.exists()));
    let requests = server.requests();
    assert_eq!(requests.len(), 12);
    let first = &requests[0]["messages"][0]["content"];
    assert!(first.to_string().contains("Dutch"), "{first}");
    assert!(requests
        .iter()
        .all(|it| it["messages"][0]["content"] == *first));

    let used = lineup.shutdown(LIMIT).await;
    assert!(used.usage.settled);
    // One set of books for all of them.
    assert_eq!(used.usage.usage.expect("there are books").requests, 12);
    assert_eq!(used.copies_left, None);
    assert!(!folder.exists());
    let notes = std::fs::read_to_string(place.work().join("notes.txt"));
    assert_eq!(notes.expect("read"), "changed since\n");
}

#[tokio::test]
async fn trials_that_go_at_once_do_not_see_each_other() {
    let together = tempfile::tempdir().expect("a folder");
    // Each waits until all three are at it, and only then writes.
    let command = format!(
        "mktemp -p '{0}' && until [ $(ls '{0}' | wc -l) -ge 3 ]; do sleep 0.02; done \
         && echo 'a model was here' >> notes.txt",
        together.path().display()
    );
    let server = runs(&command, 3).await;
    let place = Place::new(&server, "tools = [\"bash\"]\n");
    let (grader, seen) = looks();
    let setup = place.eval(3).at_once(3).grader(grader);
    let evaluation = Evaluation::prepare(place.job(), setup).await;
    let evaluation = evaluation.expect("it is ready");
    let over = evaluation.run().await.expect("it runs");
    assert!(over.results.verdict.passed, "{:#?}", over.results.cases);
    let seen = std::mem::take(&mut *seen.lock().expect("no panic"));
    let notes: Vec<_> = seen.into_iter().map(|(_, notes)| notes).collect();
    assert_eq!(notes, ["as it was\na model was here\n"; 3]);
    let used = evaluation.shutdown(LIMIT).await;
    assert_eq!(used.usage.usage.expect("there are books").requests, 6);
    assert_eq!(used.copy_left, None);
}

#[tokio::test]
async fn trials_at_once_share_one_rate_limit() {
    let server = MockServer::start_looping(vec![Round::text("yes")]).await;
    let place = Place::new(&server, "tools = [\"write_file\"]\n");
    // Over the limit a request is refused and not kept waiting, so that the
    // test need not wait for a minute to pass.
    let url = server.base_url().to_string();
    let job = place.job().building(move |builder| {
        let mut limit = RateLimitConfig::new(2, 0);
        limit.queue_when_limited = false;
        let provider = ProviderConfig::openai_compatible(&url, "model-a").with_rate_limit(limit);
        builder.provider_named("limited", provider)
    });
    let job = job.overriding(JobOverrides::default().provider("limited"));
    let evaluation = Evaluation::prepare(job, place.eval(5).at_once(5)).await;
    let evaluation = evaluation.expect("it is ready");

    let over = evaluation.run().await.expect("it runs");

    assert_eq!(server.request_count(), 2);
    let trials = &over.results.cases[0].trials;
    assert_eq!(
        trials.iter().filter(|it| it.passed).count(),
        2,
        "{trials:#?}"
    );
    evaluation.shutdown(LIMIT).await;
}

#[tokio::test]
async fn what_is_closed_to_the_tools_is_in_no_copy() {
    let server = writes_a_line().await;
    let place = Place::new(&server, "tools = [\"bash\"]\n");
    let closed = place.work().join("sign-in");
    std::fs::create_dir(&closed).expect("made");
    std::fs::write(closed.join("token"), "a secret\n").expect("written");
    let found = Arc::new(Mutex::new(Vec::new()));
    let finds = Arc::clone(&found);
    let grader = Grader::function("looks", move |graded| {
        let finds = Arc::clone(&finds);
        async move {
            let folder = graded.workspace.expect("it worked somewhere");
            let there = folder.join("sign-in").exists();
            finds.lock().expect("no panic").push(there);
            Judgement::Passed
        }
    });
    let job = place.job().sign_in(&closed);
    let evaluation = Evaluation::prepare(job, place.eval(2).grader(grader)).await;
    let evaluation = evaluation.expect("it is ready");
    let snapshot = evaluation.facts().workspace;
    assert!(snapshot.join("notes.txt").exists());
    assert!(!snapshot.join("sign-in").exists());
    evaluation.run().await.expect("it runs");
    assert_eq!(*found.lock().expect("no panic"), [false, false]);
    evaluation.shutdown(LIMIT).await;
    assert!(closed.join("token").exists());
}

#[acton_actor]
struct FrontEnd {
    started: Option<mpsc::UnboundedSender<()>>,
}

/// However it ends: a person stops it, a cap does, a trial panics, or the
/// program lets go of it without a word.
#[tokio::test]
async fn however_an_evaluation_ends_no_copy_is_left() {
    // Stopped in the middle of an answer.
    let slow = Round::text_by_word(&"word ".repeat(100_000)).paced(Duration::from_millis(20));
    let server = MockServer::start_looping(vec![slow]).await;
    let place = Place::new(&server, "tools = [\"bash\"]\n");
    for shut_down in [true, false] {
        let before = server.request_count();
        let evaluation = Evaluation::prepare(place.job(), place.eval(4).at_once(2)).await;
        let evaluation = evaluation.expect("it is ready");
        let folder = copies_of(&evaluation.facts().workspace);
        let mut runtime = ActonApp::launch_async().await;
        let (started, mut starts) = mpsc::unbounded_channel();
        let mut actor = runtime.new_actor::<FrontEnd>();
        actor.model.started = Some(started);
        actor.mutate_on_sync::<TrialStarted>(|actor, _| {
            let told = actor.model.started.as_ref();
            let _ = told.map(|told| told.send(()));
        });
        let actor = actor.start().await;
        let start = StartEvaluation::new(&actor);
        evaluation.handle().ask(start).await.expect("it starts");
        for _ in 0..2 {
            starts.recv().await.expect("a trial starts");
        }
        assert!(folder.exists());
        if !shut_down {
            // Until each has its copy: one that is being made is not whole.
            while server.request_count() < before + 2 {
                tokio::task::yield_now().await;
            }
        }
        if shut_down {
            let used = evaluation.shutdown(LIMIT).await;
            assert!(used.usage.settled);
            assert_eq!(used.copy_left, None);
        } else {
            drop(evaluation);
        }
        assert!(!folder.exists(), "shut down: {shut_down}");
        runtime.shutdown_all().await.expect("it stops");
    }

    // A grader that panics, and a cap.
    let server = writes_a_line().await;
    let place = Place::new(&server, "tools = [\"bash\"]\n");
    let panics = Grader::function("panics", |graded| async move {
        assert!(graded.answer.is_empty(), "on purpose");
        Judgement::Passed
    });
    let capped = Place::new(
        &server,
        "tools = [\"bash\"]\n[budget.provider_tokens]\na = 150\n",
    );
    let cases = [
        (place.job(), place.eval(2).grader(panics), false),
        (capped.job(), capped.eval(2), true),
    ];
    for (job, setup, is_capped) in cases {
        let evaluation = Evaluation::prepare(job, setup).await;
        let evaluation = evaluation.expect("it is ready");
        let folder = copies_of(&evaluation.facts().workspace);
        let over = evaluation.run().await.expect("it runs");
        let ended = matches!(over.ending, EvaluationEnding::Capped(_));
        assert_eq!(ended, is_capped, "{:?}", over.ending);
        assert_eq!(evaluation.shutdown(LIMIT).await.copy_left, None);
        assert!(!folder.exists());
    }
}

/// A job that can change files needs a repository, and one that only reads
/// needs no copy.
#[tokio::test]
async fn a_job_that_cannot_have_copies_is_refused() {
    let server = writes_a_line().await;
    let place = Place::new(&server, "tools = [\"bash\"]\n");
    std::fs::remove_dir_all(place.work().join(".git")).expect("removed");
    let refused = Evaluation::prepare(place.job(), place.eval(1)).await;
    let refused = refused.expect_err("it is in no repository");
    let not_in_git = matches!(refused.kind, EvaluationErrorKind::NotInGit { .. });
    assert!(not_in_git, "{refused}");
    assert_eq!(server.request_count(), 0);

    let reads = Place::new(&server, "tools = [\"read_file\"]\n");
    let evaluation = Evaluation::prepare(reads.job(), reads.eval(1)).await;
    let evaluation = evaluation.expect("it is ready");
    assert_eq!(evaluation.notices(), []);
    let work = reads.work().canonicalize().expect("a folder");
    assert_eq!(evaluation.facts().workspace, work);
    evaluation.shutdown(LIMIT).await;
}

/// Without copies the person is told what that means.
#[tokio::test]
async fn trials_that_work_in_place_are_told_of() {
    let server = writes_a_line().await;
    let place = Place::new(&server, "tools = [\"bash\"]\n");
    let dataset = place.eval(1);
    let copied = Evaluation::prepare(place.job(), dataset).await;
    let copied = copied.expect("it is ready");
    let [EvalNotice::WorksInCopies { each, shared }] = copied.notices()[..] else {
        panic!("{:?}", copied.notices());
    };
    // The notes, the instructions and git's own few files.
    assert!((20..200_000).contains(&each), "{each}");
    assert!((20..200_000).contains(&shared), "{shared}");
    copied.shutdown(LIMIT).await;

    let path = place.home.path().join("cases.jsonl");
    let dataset = DatasetFile::read(&path).expect("the dataset reads");
    let evaluation = Evaluation::prepare(place.job(), EvalSetup::new(dataset)).await;
    let evaluation = evaluation.expect("it is ready");
    assert_eq!(evaluation.notices(), [EvalNotice::WorksInPlace]);
    let work = place.work().canonicalize().expect("a folder");
    assert_eq!(evaluation.facts().workspace, work);
    evaluation.shutdown(LIMIT).await;
}
