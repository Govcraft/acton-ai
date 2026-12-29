//! An evaluation whose provider goes down for a while.
//!
//! Under test here: that trials the provider refused, because it had failed
//! too often in a row, are made once it answers again, that the evaluation
//! gives up after a few waits and says what it never sent, and that nothing
//! has to wait for a stop.
//!
//! The clock is the test's: half a minute passes when the test says so, for
//! the provider and for the evaluation alike.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::json;
use tokio::sync::{mpsc, Notify};
use tokio::time::timeout;

use super::{Outage, Stage, Tried};
use crate::again::bench::Trial;
use crate::error::FailureClass;
use crate::eval::results::{Scored, TrialError, TrialResult};
use crate::eval::{
    Candidate, CandidateState, DatasetFile, EvalSetup, Evaluation, EvaluationEnding,
    EvaluationOver, EvaluationSoFar, EvaluationWaits, Lineup, LineupSetup, ReadEvaluation,
    ReadLineup, StartEvaluation, StopEvaluation, TrialFinished, TrialPutBack, TrialStarted,
    TrialUnanswered,
};
use crate::job::JobSetup;
use crate::prelude::*;

/// How long a test waits for what is to come at once.
const LIMIT: Duration = Duration::from_secs(20);

/// How long the provider is left alone after two failures in a row, as the
/// configuration here says.
const COOLDOWN: Duration = Duration::from_secs(30);

/// When the model does not answer: by the number of the request, counted
/// from 1, and by the time since the test began.
type Down = fn(usize, Duration) -> bool;

/// A model that is down for some of its requests, and else says "yes".
#[derive(Debug)]
struct NowAndThen {
    down: Down,
    /// How a request fails while it is down.
    fails: fn() -> LLMError,
    began: Instant,
    asked: Mutex<usize>,
    /// What the provider and the evaluation measure their waits by.
    clock: ManualClock,
}

#[async_trait]
impl LLMClient for NowAndThen {
    async fn send_request(&self, _: ClientRequest<'_>) -> Result<LLMClientResponse, LLMError> {
        let number = {
            let mut asked = self.asked.lock().expect("nobody panicked");
            *asked += 1;
            *asked
        };
        if (self.down)(number, self.clock.now().duration_since(self.began)) {
            return Err((self.fails)());
        }
        let usage = Usage {
            input_tokens: 10,
            output_tokens: 5,
            ..Usage::default()
        };
        Ok(LLMClientResponse::new("yes", StopReason::EndTurn).with_usage(usage))
    }

    fn provider_name(&self) -> &'static str {
        "now-and-then"
    }
}

/// The request went out, and nothing came back.
fn lost() -> LLMError {
    LLMError::network("the connection was lost")
}

/// The request did not go out.
fn not_connected() -> LLMError {
    LLMError::connection_failed("nobody is there")
}

/// The provider works and knows no such model.
fn refused() -> LLMError {
    LLMError::api_error(404, "no such model", None)
}

/// A case for each letter of `cases`.
fn dataset(home: &Path, cases: &str) -> DatasetFile {
    let lines: Vec<String> = cases
        .chars()
        .map(|id| json!({"id": id, "input": "Is it?", "expect": {"contains": "yes"}}).to_string())
        .collect();
    let file = home.join("cases.jsonl");
    std::fs::write(&file, lines.join("\n")).expect("the dataset is written");
    DatasetFile::read(&file).expect("the dataset reads")
}

/// A provider of this name that is left alone after two failures in a row.
fn provider(name: &str) -> String {
    format!(
        "[providers.{name}]\ntype = \"openai-compatible\"\nmodel = \"m\"\n\
         base_url = \"https://{name}.invalid\"\n\
         [providers.{name}.circuit_breaker]\nfailure_threshold = 2\ncooldown_secs = 30\n"
    )
}

const JOB: &str = "[sandbox]\nenabled = false\n[jobs.ask]\nsystem_prompt = \"Answer.\"\n";

/// An evaluation of a case for each letter of `cases`.
async fn evaluation(
    home: &Path,
    cases: &str,
    down: Down,
    with: impl FnOnce(EvalSetup) -> EvalSetup,
) -> (Evaluation, Arc<NowAndThen>) {
    let breaker = "failure_threshold = 2\ncooldown_secs = 30\n";
    evaluation_that_fails(home, cases, (down, lost), breaker, with).await
}

/// The same, for a model that is down in this way, and with this breaker.
async fn evaluation_that_fails(
    home: &Path,
    cases: &str,
    (down, fails): (Down, fn() -> LLMError),
    breaker: &str,
    with: impl FnOnce(EvalSetup) -> EvalSetup,
) -> (Evaluation, Arc<NowAndThen>) {
    let clock = ManualClock::new();
    let model = Arc::new(NowAndThen {
        down,
        fails,
        began: clock.now(),
        asked: Mutex::new(0),
        clock,
    });
    let config = crate::config::from_str(&format!(
        "[providers.main]\ntype = \"openai-compatible\"\nmodel = \"m\"\n\
         base_url = \"http://localhost:9\"\n\
         [providers.main.circuit_breaker]\n{breaker}{JOB}"
    ))
    .expect("the configuration reads");
    let client = Arc::clone(&model);
    let job = JobSetup::new(config, "ask", home).building(move |builder| {
        // The client alone: the settings are those of the configuration.
        let main = ProviderConfig::custom("m");
        builder.wait_clock(&client.clock).provider_client(
            "main",
            main,
            Arc::clone(&client) as Arc<dyn LLMClient>,
        )
    });
    let dataset = dataset(home, cases);
    let evaluation = Evaluation::prepare(job, with(EvalSetup::new(dataset)))
        .await
        .expect("the evaluation is ready");
    (evaluation, model)
}

/// What a front end hears.
#[derive(Debug)]
enum Heard {
    Started(TrialStarted),
    PutBack(TrialPutBack),
    Unanswered(TrialUnanswered),
    Waits(EvaluationWaits),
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

/// Starts `evaluation` for an actor of the program's.
async fn begin(evaluation: &Evaluation) -> (mpsc::UnboundedReceiver<Heard>, ActorHost) {
    let (host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let (heard, hears) = mpsc::unbounded_channel();
    let mut actor = runtime.new_actor::<FrontEnd>();
    actor.model.heard = Some(heard);
    actor
        .act_on_sync::<TrialStarted>(|actor, ctx| {
            actor.model.hears(Heard::Started(ctx.message().clone()));
        })
        .act_on_sync::<TrialPutBack>(|actor, ctx| {
            actor.model.hears(Heard::PutBack(ctx.message().clone()));
        })
        .act_on_sync::<TrialUnanswered>(|actor, ctx| {
            actor.model.hears(Heard::Unanswered(ctx.message().clone()));
        })
        .act_on_sync::<EvaluationWaits>(|actor, ctx| {
            actor.model.hears(Heard::Waits(ctx.message().clone()));
        })
        .act_on_sync::<TrialFinished>(|actor, ctx| {
            actor.model.hears(Heard::Finished(ctx.message().clone()));
        })
        .act_on_sync::<EvaluationOver>(|actor, ctx| {
            let over = Box::new(ctx.message().clone());
            actor.model.hears(Heard::Over(over));
        });
    let front_end = actor.start().await;
    let started = evaluation
        .handle()
        .ask(StartEvaluation::new(&front_end))
        .await
        .expect("it answers");
    started.result.expect("it starts");
    (hears, host)
}

/// All that is said until the end, in short, and the end. Each wait is over
/// as soon as it is told.
async fn until_over(
    hears: &mut mpsc::UnboundedReceiver<Heard>,
    evaluation: &Evaluation,
    clock: &ManualClock,
) -> (Vec<String>, Box<EvaluationOver>) {
    let mut said = Vec::new();
    loop {
        said.push(match next(hears).await {
            Heard::Started(it) => format!("{} begins", it.case),
            Heard::PutBack(it) => format!("{} is put back", it.case),
            Heard::Unanswered(it) => format!("{} has no answer", it.case),
            Heard::Waits(it) => {
                assert_eq!(it.provider, "main");
                assert_eq!(it.time, COOLDOWN);
                // Trials that went beside it come back too.
                until_it_is(evaluation, |so_far| so_far.running.is_empty()).await;
                clock.advance(it.time);
                format!("waits {}/{}", it.wait, it.of)
            }
            Heard::Finished(it) => {
                let how = match (it.result.passed, it.result.not_sent) {
                    (true, _) => "passed",
                    (_, true) => "not sent",
                    _ => "failed",
                };
                format!("{} {how} {}/{}", it.case, it.done, it.of)
            }
            Heard::Over(over) => return (said, over),
        });
    }
}

/// The next thing it says.
async fn next(hears: &mut mpsc::UnboundedReceiver<Heard>) -> Heard {
    timeout(LIMIT, hears.recv())
        .await
        .expect("it goes on")
        .expect("it is there")
}

async fn end(evaluation: Evaluation) {
    let used = evaluation.shutdown(LIMIT).await;
    assert!(used.usage.settled, "everything was over");
    used.usage.stopped.expect("it stops");
}

#[tokio::test]
async fn trials_that_were_refused_are_made_once_the_provider_answers() {
    let home = tempfile::tempdir().expect("a folder");
    // Two outages, with one answer before each.
    let down = |request, _| matches!(request, 2 | 3 | 5 | 6);
    let (evaluation, model) =
        evaluation(home.path(), "_abcdefg", down, |setup| setup.waits(1)).await;

    let (said, over) = until_over(&mut begin(&evaluation).await.0, &evaluation, &model.clock).await;

    assert_eq!(
        said,
        [
            "_ begins",
            "_ passed 1/8",
            "a begins",
            "a failed 2/8",
            "b begins",
            "b failed 3/8",
            "c begins",
            "c is put back",
            "waits 1/1",
            "c begins",
            "c passed 4/8",
            "d begins",
            "d failed 5/8",
            "e begins",
            "e failed 6/8",
            "f begins",
            "f is put back",
            // An answer in between, so the count began again.
            "waits 1/1",
            "f begins",
            "f passed 7/8",
            "g begins",
            "g passed 8/8",
        ]
    );
    assert_eq!(over.ending, EvaluationEnding::Finished);
    let summary = &over.results.summary;
    assert_eq!((summary.passed, summary.not_judged), (4, 4));
    assert_eq!(summary.not_sent, 0);
    assert!(over.cut_short.is_empty(), "{:?}", over.cut_short);
    end(evaluation).await;
}

#[tokio::test]
async fn it_gives_up_after_a_few_waits_and_says_what_was_never_sent() {
    let home = tempfile::tempdir().expect("a folder");
    let with = |setup: EvalSetup| setup.out(home.path().join("out"));
    let (evaluation, model) =
        evaluation(home.path(), "_abcdefgh", |request, _| request > 1, with).await;

    let (said, over) = until_over(&mut begin(&evaluation).await.0, &evaluation, &model.clock).await;

    let waits: Vec<_> = said.iter().filter(|it| it.starts_with("waits")).collect();
    assert_eq!(waits, ["waits 1/3", "waits 2/3", "waits 3/3"], "{said:?}");
    // One trial is let out after each wait. Those were sent, and stay failed.
    let tail = [
        "f is put back",
        "f not sent 7/9",
        "g not sent 8/9",
        "h not sent 9/9",
    ];
    assert_eq!(said[said.len() - tail.len()..], tail, "{said:?}");
    assert_eq!(*model.asked.lock().expect("nobody panicked"), 6);

    assert_eq!(over.ending, EvaluationEnding::Finished);
    let results = &over.results;
    assert_eq!(
        (results.summary.not_judged, results.summary.not_sent),
        (8, 3)
    );
    assert!(results.verdict.undecided);
    // The reason is the failure that this began with.
    let first = results.cases[1].trials[0].error.as_ref().expect("a reason");
    let first = &first.message;
    for case in &results.cases[6..] {
        assert_eq!(case.trials[0].record, None);
        let error = case.trials[0].error.as_ref().expect("a reason");
        assert_eq!(error.kind, "provider");
        assert_eq!(
            error.message,
            format!("{first} (after 3 waits it still did not answer)")
        );
    }
    let file = std::fs::read_to_string(over.file.as_ref().expect("a file")).expect("it reads");
    assert_eq!(file.matches("\"not_sent\": true").count(), 3);
    end(evaluation).await;
}

#[tokio::test]
async fn trials_that_go_side_by_side_wait_together() {
    let home = tempfile::tempdir().expect("a folder");
    let with = |setup: EvalSetup| setup.at_once(3);
    let down = |request, since| request > 1 && since < COOLDOWN;
    let (evaluation, model) = evaluation(home.path(), "abcdefghi", down, with).await;

    let (said, over) = until_over(&mut begin(&evaluation).await.0, &evaluation, &model.clock).await;

    let waits: Vec<_> = said.iter().filter(|it| it.starts_with("waits")).collect();
    assert_eq!(waits, ["waits 1/3"], "{said:?}");
    // One goes first, and the others only when it was answered. Those that
    // failed before the provider was left alone stay failed.
    let wait = said.iter().position(|it| it == "waits 1/3").expect("one");
    let begins = |it: &&String| it.ends_with("begins");
    let after = said[wait..].iter().position(|it| begins(&it)).expect("one");
    let after = &said[wait + after..];
    let begun = after.iter().take_while(|it| !it.contains("passed"));
    assert_eq!(begun.filter(begins).count(), 1, "{said:?}");
    assert!(!after.iter().any(|it| it.contains("failed")), "{said:?}");
    let summary = &over.results.summary;
    assert!(summary.not_judged >= 2, "{said:?}");
    assert_eq!(summary.passed + summary.not_judged, 9, "{said:?}");
    assert_eq!(summary.not_sent, 0);
    end(evaluation).await;
}

#[tokio::test]
async fn an_evaluation_that_is_not_to_wait_marks_what_was_refused() {
    let home = tempfile::tempdir().expect("a folder");
    let with = |setup: EvalSetup| setup.waits(0).out(home.path().join("out"));
    let (evaluation, _) = evaluation(home.path(), "abcd", |_, _| true, with).await;

    let over = evaluation.run().await.expect("it runs");

    let trials = over.results.cases.iter().map(|case| &case.trials[0]);
    let marked: Vec<_> = trials
        .map(|it| (it.not_sent, it.record.is_some()))
        .collect();
    let (sent, refused) = ((false, true), (true, false));
    assert_eq!(marked, [sent, sent, refused, refused]);
    // What was not sent has no record on the disk either.
    let records = std::fs::read_dir(over.records.expect("a folder")).expect("it reads");
    assert_eq!(records.count(), 2);
    end(evaluation).await;
}

/// Down from the second request on, for good.
fn all_but_one(request: usize, _: Duration) -> bool {
    request > 1
}

/// Runs `evaluation` until it waits.
async fn until_it_waits(evaluation: &Evaluation) -> (mpsc::UnboundedReceiver<Heard>, ActorHost) {
    let (mut hears, host) = begin(evaluation).await;
    while !matches!(next(&mut hears).await, Heard::Waits(_)) {}
    (hears, host)
}

#[tokio::test]
async fn a_stop_ends_a_wait_at_once() {
    let home = tempfile::tempdir().expect("a folder");
    let with = |setup: EvalSetup| setup.out(home.path().join("out"));
    let (evaluation, model) = evaluation(home.path(), "abcd", all_but_one, with).await;
    let (mut hears, _host) = until_it_waits(&evaluation).await;
    let so_far = evaluation
        .handle()
        .ask(ReadEvaluation)
        .await
        .expect("so far");
    assert_eq!(so_far.waits.map(|told| told.wait), Some(1));
    assert!(so_far.running.is_empty() && !so_far.over);

    // The clock stands still, so the wait never ends by itself.
    evaluation.handle().send(StopEvaluation).await;
    let (said, over) = until_over(&mut hears, &evaluation, &model.clock).await;

    assert!(said.is_empty(), "{said:?}");
    assert_eq!(over.ending, EvaluationEnding::Stopped);
    // One was put back. It sent nothing, so nothing is left of it.
    assert!(over.cut_short.is_empty(), "{:?}", over.cut_short);
    let records = std::fs::read_dir(over.records.expect("a folder")).expect("it reads");
    assert_eq!(records.count(), 3);
    end(evaluation).await;
}

#[tokio::test]
async fn a_wait_ends_with_the_front_end_and_with_the_evaluation() {
    let home = tempfile::tempdir().expect("a folder");
    let (one, _) = evaluation(home.path(), "abcd", all_but_one, |setup| setup).await;
    let _front_end = until_it_waits(&one).await;
    end(one).await;

    // Nobody waits for this one any more, and no trial is out to notice.
    let (other, _) = evaluation(home.path(), "abcd", all_but_one, |setup| setup).await;
    tokio::select! {
        _ = other.run() => panic!("it waits"),
        () = until_it_is(&other, |so_far| so_far.waits.is_some()) => {}
    }
    until_it_is(&other, |so_far| so_far.over).await;
    end(other).await;
}

/// Asks `evaluation` how far it is until `there` says that this is it.
async fn until_it_is(evaluation: &Evaluation, there: fn(&EvaluationSoFar) -> bool) {
    let asks = async {
        while !there(
            &evaluation
                .handle()
                .ask(ReadEvaluation)
                .await
                .expect("so far"),
        ) {
            tokio::task::yield_now().await;
        }
    };
    timeout(LIMIT, asks).await.expect("it comes to that");
}

#[tokio::test]
async fn in_a_line_up_the_models_of_another_provider_go_on_meanwhile() {
    let home = tempfile::tempdir().expect("a folder");
    let clock = ManualClock::new();
    let model = |down: Down| -> Arc<dyn LLMClient> {
        Arc::new(NowAndThen {
            down,
            fails: lost,
            began: clock.now(),
            asked: Mutex::new(0),
            clock: clock.clone(),
        })
    };
    let main = model(|request, since| request > 1 && since < COOLDOWN);
    let other = model(|_, _| false);
    let toml = provider("main") + &provider("other") + JOB;
    let config = crate::config::from_str(&toml).expect("the configuration reads");
    let by = clock.clone();
    let job = JobSetup::new(config, "ask", home.path()).building(move |builder| {
        builder
            .wait_clock(&by)
            .provider_client("main", ProviderConfig::custom("m"), Arc::clone(&main))
            .provider_client("other", ProviderConfig::custom("m"), Arc::clone(&other))
    });
    let setup = LineupSetup::new(EvalSetup::new(dataset(home.path(), "abcd")))
        .candidate(Candidate::new("down").provider("main"))
        .candidate(Candidate::new("up").provider("other"));
    let lineup = Lineup::prepare(job, setup).await.expect("it is ready");

    let handle = lineup.handle().clone();
    let the_other_is_done = async {
        loop {
            let so_far = handle.ask(ReadLineup).await.expect("so far");
            if let [CandidateState::Running { waits: Some(_), .. }, CandidateState::Over(over)] =
                [&so_far.candidates[0].state, &so_far.candidates[1].state]
            {
                break over.results.summary.passed;
            }
            tokio::task::yield_now().await;
        }
    };
    let both = async {
        // The clock stands still until here, and so did the first.
        let passed = timeout(LIMIT, the_other_is_done).await.expect("it ends");
        assert_eq!(passed, 4);
        clock.advance(COOLDOWN);
    };
    let (over, ()) = tokio::join!(lineup.run(), both);

    let results = over.expect("it runs").results;
    let passed: Vec<usize> = results
        .finished
        .iter()
        .map(|it| it.summary.passed)
        .collect();
    assert_eq!(passed, [2, 4]);
    let used = lineup.shutdown(LIMIT).await;
    used.usage.stopped.expect("it stops");
}

/// What the second of two models comes to, passed and not sent, whose
/// provider answered all four trials of the first and then `fails` in two
/// requests, or in all.
async fn after_a_model_that_was_answered(down: Down, fails: fn() -> LLMError) -> (usize, usize) {
    let home = tempfile::tempdir().expect("a folder");
    let clock = ManualClock::new();
    let model: Arc<dyn LLMClient> = Arc::new(NowAndThen {
        down,
        fails,
        began: clock.now(),
        asked: Mutex::new(0),
        clock: clock.clone(),
    });
    let config = crate::config::from_str(&(provider("main") + JOB)).expect("it reads");
    let by = clock.clone();
    let job = JobSetup::new(config, "ask", home.path()).building(move |builder| {
        let main = ProviderConfig::custom("m");
        builder
            .wait_clock(&by)
            .provider_client("main", main, Arc::clone(&model))
    });
    let setup = LineupSetup::new(EvalSetup::new(dataset(home.path(), "abcd")))
        .candidate(Candidate::new("one"))
        .candidate(Candidate::new("two").max_tokens(50));
    let lineup = Lineup::prepare(job, setup).await.expect("it is ready");
    let handle = lineup.handle().clone();
    let a_wait_ends = async {
        loop {
            let so_far = handle.ask(ReadLineup).await.expect("so far");
            let waits =
                |it: &CandidateState| matches!(it, CandidateState::Running { waits: Some(_), .. });
            if so_far.candidates.iter().any(|it| waits(&it.state)) {
                clock.advance(COOLDOWN);
                break std::future::pending::<()>().await;
            }
            tokio::task::yield_now().await;
        }
    };
    let over = tokio::select! {
        over = timeout(LIMIT, lineup.run()) => over.expect("it goes on"),
        () = a_wait_ends => unreachable!("it never ends"),
    };

    let results = over.expect("it runs").results;
    assert_eq!(results.finished[0].summary.passed, 4);
    let two = results.finished.get(1).map(|it| &it.summary);
    let two = two.map_or((0, 0), |it| (it.passed, it.not_sent));
    let used = lineup.shutdown(LIMIT).await;
    used.usage.stopped.expect("it stops");
    two
}

#[tokio::test]
async fn an_outage_right_after_a_model_that_was_answered_is_waited_out() {
    let down = |request, _| matches!(request, 5 | 6);
    assert_eq!(after_a_model_that_was_answered(down, lost).await, (2, 0));
}

#[tokio::test]
async fn in_a_line_up_a_model_is_not_held_to_the_failures_of_one_without_an_answer() {
    let home = tempfile::tempdir().expect("a folder");
    let clock = ManualClock::new();
    // The name of the first model is wrong, say.
    let model: Arc<dyn LLMClient> = Arc::new(NowAndThen {
        down: |request, _| request <= 2,
        fails: lost,
        began: clock.now(),
        asked: Mutex::new(0),
        clock: clock.clone(),
    });
    let config = crate::config::from_str(&(provider("main") + JOB)).expect("it reads");
    let turned = Arc::new(Mutex::new(Vec::new()));
    let tells = Arc::clone(&turned);
    let job = JobSetup::new(config, "ask", home.path()).building(move |builder| {
        let main = ProviderConfig::custom("m");
        let tells = Arc::clone(&tells);
        builder
            .wait_clock(&clock)
            .provider_client("main", main, Arc::clone(&model))
            .on_failover_event(move |event| {
                tells.lock().expect("nobody panicked").push(event.kind());
            })
    });
    let setup = LineupSetup::new(EvalSetup::new(dataset(home.path(), "abcd")))
        .candidate(Candidate::new("one"))
        .candidate(Candidate::new("two").max_tokens(50));
    let lineup = Lineup::prepare(job, setup).await.expect("it is ready");

    // The clock stands still, so a wait would never end.
    let over = timeout(LIMIT, lineup.run()).await.expect("nothing waits");

    let results = over.expect("it runs").results;
    assert_eq!(results.not_finished[0].name, "one");
    let two = &results.finished[0];
    assert_eq!((two.name.as_str(), two.summary.passed), ("two", 4));
    let used = lineup.shutdown(LIMIT).await;
    used.usage.stopped.expect("it stops");
    // Whoever heard that the circuit opened hears that it is closed.
    let turned = turned.lock().expect("nobody panicked");
    assert_eq!(*turned, ["circuit_opened", "circuit_closed"]);
}

#[test]
fn a_trial_that_comes_back_late_begins_no_wait_of_its_own() {
    let trial = |case| Trial { case, number: 1 };
    let tries = Outage {
        in_a_row: 1,
        number: 1,
        stage: Stage::Tries(trial(0)),
        ..Outage::default()
    };
    // It was refused while the provider was left alone. The one that is out
    // says how it is now.
    assert!(!tries.begins_with(trial(1)));
    assert!(tries.begins_with(trial(0)));
    assert!(Outage::default().begins_with(trial(1)));
}

/// The breaker of the tests about a provider that nobody can connect to.
const BREAKER: &str = "failure_threshold = 2\ncooldown_secs = 30\n";

#[tokio::test]
async fn an_outage_without_a_connection_costs_no_trial() {
    let home = tempfile::tempdir().expect("a folder");
    let with = |setup: EvalSetup| setup.out(home.path().join("out"));
    let how: (Down, _) = (|request, _| matches!(request, 2 | 3), not_connected as _);
    let (evaluation, model) = evaluation_that_fails(home.path(), "abc", how, BREAKER, with).await;

    let (said, over) = until_over(&mut begin(&evaluation).await.0, &evaluation, &model.clock).await;

    assert_eq!(
        said,
        [
            "a begins",
            "a passed 1/3",
            "b begins",
            "b is put back",
            // At once, until the provider is left alone.
            "b begins",
            "b is put back",
            "b begins",
            "b is put back",
            "waits 1/3",
            "b begins",
            "b passed 2/3",
            "c begins",
            "c passed 3/3",
        ]
    );
    let summary = &over.results.summary;
    assert_eq!((summary.passed, summary.not_judged), (3, 0));
    let records = std::fs::read_dir(over.records.expect("a folder")).expect("it reads");
    assert_eq!(records.count(), 3);
    end(evaluation).await;
}

#[tokio::test]
async fn a_provider_that_never_answered_is_not_waited_for() {
    // A wrong address looks like the one, and a wrong model like the other.
    for fails in [not_connected, lost] {
        let home = tempfile::tempdir().expect("a folder");
        let how: (Down, _) = (|_, _| true, fails as _);
        let made = evaluation_that_fails(home.path(), "abcd", how, BREAKER, |it| it).await;
        let (evaluation, model) = made;

        let mut begun = begin(&evaluation).await;
        let (said, over) = until_over(&mut begun.0, &evaluation, &model.clock).await;

        assert_eq!(
            said,
            [
                "a begins",
                "a failed 1/4",
                "b begins",
                "b failed 2/4",
                "c begins",
                "c is put back",
                "c not sent 3/4",
                "d not sent 4/4",
            ]
        );
        let trials = over.results.cases.iter().map(|case| &case.trials[0]);
        let why: Vec<_> = trials.map(|it| (it.error.clone(), it.not_sent)).collect();
        // All have the one reason.
        assert!(why.iter().all(|(error, _)| *error == why[0].0), "{why:?}");
        assert!(why[0].0.is_some());
        let not_sent: Vec<_> = why.iter().map(|(_, not_sent)| *not_sent).collect();
        assert_eq!(not_sent, [false, false, true, true]);
        end(evaluation).await;
    }
}

#[tokio::test]
async fn a_provider_that_refuses_every_trial_ends_the_evaluation() {
    // Without any wait, whether or not it may wait.
    for waits in [0, 3] {
        let home = tempfile::tempdir().expect("a folder");
        let how: (Down, _) = (|_, _| true, refused as _);
        let with = |setup: EvalSetup| setup.waits(waits);
        let made = evaluation_that_fails(home.path(), "abcd", how, BREAKER, with).await;
        let (evaluation, model) = made;

        let mut begun = begin(&evaluation).await;
        let (said, over) = until_over(&mut begun.0, &evaluation, &model.clock).await;

        assert_eq!(
            said,
            [
                "a begins",
                "a failed 1/4",
                "b begins",
                "b failed 2/4",
                "c not sent 3/4",
                "d not sent 4/4",
            ]
        );
        let trials = over.results.cases.iter().map(|case| &case.trials[0]);
        let why: Vec<_> = trials.map(|it| it.error.clone()).collect();
        assert!(
            why.iter().all(|it| it.is_some() && *it == why[0]),
            "{why:?}"
        );
        end(evaluation).await;
    }
}

#[tokio::test]
async fn refusals_after_an_answer_are_failures_of_their_cases() {
    let home = tempfile::tempdir().expect("a folder");
    let how: (Down, _) = (|request, _| (2..=5).contains(&request), refused as _);
    let made = evaluation_that_fails(home.path(), "abcdef", how, BREAKER, |it| it).await;
    let (evaluation, _) = made;

    let over = evaluation.run().await.expect("it runs");

    let summary = &over.results.summary;
    assert_eq!((summary.passed, summary.not_judged), (2, 4));
    assert_eq!(summary.not_sent, 0);
    end(evaluation).await;
}

#[test]
fn many_refusals_wait_for_the_trials_that_are_out() {
    let trial = |case| Trial { case, number: 1 };
    let mut why = TrialResult::began(1);
    why.error = Some(TrialError::of(FailureClass::Provider, "why".to_string()));
    let mut answered = TrialResult::began(1);
    answered.answer = Some("yes".to_string());
    answered.passed = true;

    // The last one out decides.
    let mut outage = Outage::default();
    assert_eq!(
        outage.came_home(trial(0), &why, Some(2), false),
        Tried::Nothing
    );
    assert_eq!(
        outage.came_home(trial(1), &why, Some(2), false),
        Tried::Listen
    );
    let mut other = Outage::default();
    other.came_home(trial(0), &why, Some(2), false);
    other.came_home(trial(1), &why, Some(2), false);
    assert_eq!(
        outage.came_home(trial(2), &answered, None, true),
        Tried::AllGoOn
    );
    // An answer to another evaluation says nothing of this one's model.
    other.has_answered();
    assert_eq!(
        other.came_home(trial(2), &why, None, true),
        Tried::NobodyIsAnswered
    );

    // Only refusals count, and those in a row.
    let mut mixed = Outage::default();
    for refused in [Some(2), None, Some(2), None] {
        assert_eq!(
            mixed.came_home(trial(0), &why, refused, true),
            Tried::Nothing
        );
    }
    // 0 is a provider that is never left alone.
    for _ in 0..9 {
        assert_eq!(
            mixed.came_home(trial(0), &why, Some(0), true),
            Tried::Nothing
        );
    }
}

/// A model that answers its first request when it is told to, and loses the
/// second and the third.
#[derive(Debug, Default)]
struct FirstWhenTold {
    asked: Mutex<usize>,
    told: Notify,
    /// How the first ends, or `None` when it is answered.
    fails: Option<fn() -> LLMError>,
}

#[async_trait]
impl LLMClient for FirstWhenTold {
    async fn send_request(&self, _: ClientRequest<'_>) -> Result<LLMClientResponse, LLMError> {
        let number = {
            let mut asked = self.asked.lock().expect("nobody panicked");
            *asked += 1;
            *asked
        };
        if number == 1 {
            self.told.notified().await;
        }
        match (number, self.fails) {
            (1, Some(fails)) => Err(fails()),
            (2 | 3, _) => Err(lost()),
            _ => Ok(LLMClientResponse::new("yes", StopReason::EndTurn)),
        }
    }

    fn provider_name(&self) -> &'static str {
        "first-when-told"
    }
}

/// Waits and passed and unsent trials of five, two at once, when the first
/// request `fails` or is answered. By then the next two were lost and one was
/// refused. `answers` says that another evaluation got an answer meanwhile.
async fn after_the_first(fails: Option<fn() -> LLMError>, answers: bool) -> (usize, usize, usize) {
    let home = tempfile::tempdir().expect("a folder");
    let clock = ManualClock::new();
    let model = Arc::new(FirstWhenTold {
        fails,
        ..FirstWhenTold::default()
    });
    let config = crate::config::from_str(&(provider("main") + JOB)).expect("it reads");
    let (client, by) = (Arc::clone(&model), clock.clone());
    let job = JobSetup::new(config, "ask", home.path()).building(move |builder| {
        let client = Arc::clone(&client) as Arc<dyn LLMClient>;
        let main = ProviderConfig::custom("m");
        builder
            .wait_clock(&by)
            .provider_client("main", main, client)
    });
    let job = job.sharing_outages(None);
    let setup = EvalSetup::new(dataset(home.path(), "abcde")).at_once(2);
    let evaluation = Evaluation::prepare(job, setup).await.expect("it is ready");
    let mut begun = begin(&evaluation).await;
    while !matches!(next(&mut begun.0).await, Heard::PutBack(_)) {}
    if answers {
        let outages = evaluation.plan().job.engine().inner.outages.clone();
        let outages = outages.expect("they are shared");
        let config = CircuitBreakerConfig::new(2, COOLDOWN);
        let me = evaluation.handle();
        outages.ended(me, "main".to_string(), true, config).await;
        // Its answer comes after that was counted.
        outages.begin_afresh("main").await;
    }

    model.told.notify_one();
    let (said, over) = until_over(&mut begun.0, &evaluation, &clock).await;

    let waits = said.iter().filter(|it| it.starts_with("waits")).count();
    let summary = &over.results.summary;
    let came_to = (waits, summary.passed, summary.not_sent);
    end(evaluation).await;
    came_to
}

#[tokio::test]
async fn a_provider_that_may_still_answer_a_trial_is_not_given_up() {
    assert_eq!(after_the_first(None, false).await, (0, 3, 0));
    assert_eq!(after_the_first(Some(lost), false).await, (0, 0, 2));
}

#[tokio::test]
async fn an_answer_elsewhere_lets_the_trials_go_on_that_wait_for_one() {
    assert_eq!(after_the_first(Some(lost), true).await, (0, 2, 0));
    // The first sent nothing, so it is made again.
    assert_eq!(after_the_first(Some(not_connected), true).await, (0, 3, 0));
}

#[tokio::test]
async fn a_trial_that_never_got_a_connection_says_so_when_it_is_given_up() {
    let home = tempfile::tempdir().expect("a folder");
    let how: (Down, _) = (|request, _| request > 1, not_connected as _);
    let with = |setup: EvalSetup| setup.waits(2);
    let (evaluation, model) = evaluation_that_fails(home.path(), "abc", how, BREAKER, with).await;

    let (said, over) = until_over(&mut begin(&evaluation).await.0, &evaluation, &model.clock).await;

    let waits: Vec<_> = said.iter().filter(|it| it.starts_with("waits")).collect();
    assert_eq!(waits, ["waits 1/2", "waits 2/2"], "{said:?}");
    let tail = ["b is put back", "b not sent 2/3", "c not sent 3/3"];
    assert_eq!(said[said.len() - tail.len()..], tail, "{said:?}");
    let error = |case: usize| {
        let trial = &over.results.cases[case].trials[0];
        assert!(trial.not_sent && trial.record.is_none(), "{trial:?}");
        trial.error.as_ref().expect("a reason").message.clone()
    };
    assert!(error(1).contains("could not be reached"), "{}", error(1));
    assert!(error(1).ends_with("(after 2 waits it still did not answer)"));
    assert_eq!(error(1), error(2), "it is one outage");
    end(evaluation).await;
}

#[tokio::test]
async fn without_waits_or_a_breaker_a_trial_without_a_connection_fails() {
    for (waits, breaker) in [(0, BREAKER), (3, "enabled = false\n")] {
        let home = tempfile::tempdir().expect("a folder");
        let how: (Down, _) = (|request, _| request == 2, not_connected as _);
        let with = |setup: EvalSetup| setup.waits(waits);
        let made = evaluation_that_fails(home.path(), "abc", how, breaker, with).await;
        let (evaluation, model) = made;

        let mut begun = begin(&evaluation).await;
        let (said, over) = until_over(&mut begun.0, &evaluation, &model.clock).await;

        assert_eq!(said[2..4], ["b begins", "b failed 2/3"], "{said:?}");
        assert_eq!(over.results.summary.not_sent, 0);
        end(evaluation).await;
    }
}

#[test]
fn a_trial_goes_out_again_at_once_only_so_often() {
    let trial = Trial { case: 0, number: 1 };
    let mut result = TrialResult::began(1);
    result.passed = false;
    let scored = Scored { case: 0, result };
    let mut outage = Outage {
        answered: true,
        ..Outage::default()
    };
    // Others are served meanwhile, so the provider is never left alone.
    for times in 0..3 {
        assert!(outage.may_go_again(trial, 3, 3), "{times}");
        outage.not_connected.insert((0, 1), times + 1);
    }
    assert!(!outage.may_go_again(trial, 3, 3));
    // It has the reason, and that it was not sent.
    let not_sent = |outage: &Outage, waits, limit| {
        let scored = outage.not_made(Scored::clone(&scored), waits, limit);
        scored.result.not_sent
    };
    assert!(not_sent(&outage, 3, 3));
    // As does one that comes back only after the evaluation gave up.
    outage.stage = Stage::GaveUp(3);
    outage.not_connected.clear();
    assert!(!outage.may_go_again(trial, 3, 3));
    assert!(not_sent(&outage, 3, 3));
    // Where none is made again it failed.
    assert!(!not_sent(&outage, 0, 3));
    assert!(!not_sent(&outage, 3, 0));
    // Beside a wait it finds out for the others.
    outage.stage = Stage::Tries(trial);
    assert!(outage.may_go_again(trial, 3, 3));

    outage.answered = false;
    assert!(!outage.may_go_again(trial, 3, 3));
    assert!(!not_sent(&outage, 3, 3));
}

/// A model that takes each request and answers when it is told to.
#[derive(Debug, Default)]
struct WhenTold {
    told: Notify,
}

#[async_trait]
impl LLMClient for WhenTold {
    async fn send_request(&self, _: ClientRequest<'_>) -> Result<LLMClientResponse, LLMError> {
        self.told.notified().await;
        Ok(LLMClientResponse::new("yes", StopReason::EndTurn))
    }

    fn provider_name(&self) -> &'static str {
        "when-told"
    }
}

/// What is said of one case whose request may take `allowed` seconds, when
/// each trial is answered after many minutes by the test's clock.
async fn said_of_a_silent_provider(allowed: u64) -> Vec<Heard> {
    let home = tempfile::tempdir().expect("a folder");
    let clock = ManualClock::new();
    let model = Arc::new(WhenTold::default());
    let toml = provider("main").replace("model =", &format!("timeout_secs = {allowed}\nmodel ="));
    let config = crate::config::from_str(&(toml + JOB)).expect("the configuration reads");
    let (client, by) = (Arc::clone(&model), clock.clone());
    let job = JobSetup::new(config, "ask", home.path()).building(move |builder| {
        let main = ProviderConfig::custom("m").with_timeout(Duration::from_secs(allowed));
        let client = Arc::clone(&client) as Arc<dyn LLMClient>;
        builder
            .wait_clock(&by)
            .provider_client("main", main, client)
    });
    let setup = EvalSetup::new(dataset(home.path(), "ab"));
    let evaluation = Evaluation::prepare(job, setup).await.expect("it is ready");
    let (mut hears, _host) = begin(&evaluation).await;
    let mut heard = Vec::new();
    let mut minutes = 0;
    loop {
        // The clock moves while the request is out, whenever that is.
        match timeout(Duration::from_millis(5), hears.recv()).await {
            Ok(Some(Heard::Over(_))) => break,
            Ok(it) => heard.push(it.expect("it is there")),
            Err(_) => {
                clock.advance(Duration::from_secs(60));
                minutes += 1;
                if minutes % 20 == 0 {
                    model.told.notify_one();
                }
            }
        }
    }
    end(evaluation).await;
    heard
}

#[tokio::test]
async fn a_trial_without_an_answer_is_named_once_after_a_minute() {
    let heard = said_of_a_silent_provider(300).await;

    let unanswered = heard.iter().filter_map(|it| match it {
        Heard::Unanswered(it) => Some((it.case.as_str(), it.trial, it.after, it.limit)),
        _ => None,
    });
    let (minute, limit) = (Duration::from_secs(60), Duration::from_secs(300));
    assert_eq!(
        unanswered.collect::<Vec<_>>(),
        [("a", 1, minute, limit), ("b", 1, minute, limit)]
    );
    let run = |it: &Heard| match it {
        Heard::Started(it) => Some(it.run.clone()),
        Heard::Unanswered(it) => Some(it.run.clone()),
        _ => None,
    };
    assert_eq!(run(&heard[0]), run(&heard[1]), "{heard:?}");
}

#[tokio::test]
async fn a_request_that_is_given_up_within_the_minute_is_not_named() {
    let heard = said_of_a_silent_provider(60).await;

    let is_named = |it: &Heard| matches!(it, Heard::Unanswered(_));
    assert!(!heard.iter().any(is_named), "{heard:?}");
}

/// Makes `home` a repository with one file that is committed.
fn committed(home: &Path) {
    std::fs::write(home.join("notes.txt"), "as it was\n").expect("written");
    for arguments in [
        &["init", "--quiet"][..],
        &["add", "."],
        &["commit", "--quiet", "-m", "first"],
    ] {
        let ran = std::process::Command::new("git")
            .current_dir(home)
            .args(["-c", "user.name=A Person"])
            .args(["-c", "user.email=person@example.invalid"])
            .args(arguments)
            .status();
        assert!(ran.expect("git runs").success(), "{arguments:?}");
    }
}

#[tokio::test]
async fn trials_in_copies_know_of_each_others_failures() {
    let home = tempfile::tempdir().expect("a folder");
    let work = tempfile::tempdir().expect("a workspace");
    committed(work.path());
    let clock = ManualClock::new();
    let model = Arc::new(NowAndThen {
        down: |request, since| request > 1 && since < COOLDOWN,
        fails: lost,
        began: clock.now(),
        asked: Mutex::new(0),
        clock: clock.clone(),
    });
    let turned = Arc::new(Mutex::new(Vec::new()));
    // A job that can write gets the copies, and each has a runtime.
    let toml = provider("main") + JOB + "tools = [\"write_file\"]\n";
    let config = crate::config::from_str(&toml).expect("the configuration reads");
    let (client, tells, by) = (Arc::clone(&model), Arc::clone(&turned), clock.clone());
    let job = JobSetup::new(config, "ask", work.path()).building(move |builder| {
        let tells = Arc::clone(&tells);
        builder
            .wait_clock(&by)
            .provider_client(
                "main",
                ProviderConfig::custom("m"),
                Arc::clone(&client) as Arc<dyn LLMClient>,
            )
            .on_failover_event(move |event| {
                let mut told = tells.lock().expect("nobody panicked");
                told.push(event.to_string());
            })
    });
    let setup = EvalSetup::new(dataset(home.path(), "abcdef")).in_a_copy();
    let evaluation = Evaluation::prepare(job, setup).await.expect("it is ready");

    let (said, over) = until_over(&mut begin(&evaluation).await.0, &evaluation, &clock).await;

    let waits: Vec<_> = said.iter().filter(|it| it.starts_with("waits")).collect();
    assert_eq!(waits, ["waits 1/3"], "{said:?}");
    let wait = said.iter().position(|it| it == "waits 1/3").expect("one");
    assert!(
        !said[wait..].iter().any(|it| it.contains("failed")),
        "{said:?}"
    );
    let summary = &over.results.summary;
    assert!(summary.passed >= 3, "{said:?}");
    assert_eq!(summary.passed + summary.not_judged, 6);
    end(evaluation).await;
    // Said once, however many runtimes there were.
    let turned = turned.lock().expect("nobody panicked");
    assert_eq!(turned.len(), 2, "{turned:?}");
}

#[tokio::test]
async fn in_a_line_up_the_next_model_knows_that_its_provider_is_down() {
    let home = tempfile::tempdir().expect("a folder");
    let clock = ManualClock::new();
    let model: Arc<dyn LLMClient> = Arc::new(NowAndThen {
        down: |request, since| request > 1 && since < 2 * COOLDOWN,
        fails: lost,
        began: clock.now(),
        asked: Mutex::new(0),
        clock: clock.clone(),
    });
    let config = crate::config::from_str(&(provider("main") + JOB)).expect("it reads");
    let by = clock.clone();
    let job = JobSetup::new(config, "ask", home.path()).building(move |builder| {
        let main = ProviderConfig::custom("m");
        builder
            .wait_clock(&by)
            .provider_client("main", main, Arc::clone(&model))
    });
    let eval = EvalSetup::new(dataset(home.path(), "abcd")).waits(1);
    let setup = LineupSetup::new(eval)
        .candidate(Candidate::new("one"))
        .candidate(Candidate::new("two").max_tokens(50));
    let lineup = Lineup::prepare(job, setup).await.expect("it is ready");

    let handle = lineup.handle().clone();
    let each_wait_ends = async {
        let mut ended = Vec::new();
        while ended.len() < 2 {
            let so_far = handle.ask(ReadLineup).await.expect("so far");
            for candidate in &so_far.candidates {
                match &candidate.state {
                    CandidateState::Running { waits: Some(_), .. }
                        if !ended.contains(&candidate.name) =>
                    {
                        ended.push(candidate.name.clone());
                        clock.advance(COOLDOWN);
                    }
                    _ => {}
                }
            }
            tokio::task::yield_now().await;
        }
    };
    let (over, waited) = tokio::join!(lineup.run(), timeout(LIMIT, each_wait_ends));
    waited.expect("each of them waits");

    // The provider answered the first once. That counts for the second,
    // which waits before it has sent anything and so lost no trial.
    let results = over.expect("it runs").results;
    let finished = results.finished.iter();
    let passed: Vec<_> = finished
        .map(|it| (it.name.as_str(), it.summary.passed))
        .collect();
    assert_eq!(passed, [("one", 1), ("two", 4)]);
    let used = lineup.shutdown(LIMIT).await;
    used.usage.stopped.expect("it stops");
}
