//! What a turn promises because it runs in an actor of its own.
//!
//! The caller only waits: the turn has to surface its panics, let go of its
//! work when the caller or the runtime goes away, and keep the caller's
//! callbacks in step with what it does.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;
use tokio::time::timeout;

/// The longest any wait here may take. Nothing waits this long unless it
/// is stuck: a loaded CI runner has taken more than five seconds to print
/// the backtrace of a tool's panic, so the limit leaves room for that.
const PATIENCE: Duration = Duration::from_secs(30);

/// Tells the test when the tool body holding it goes away.
struct NotifyOnDrop(Arc<Notify>);

impl Drop for NotifyOnDrop {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

fn no_arguments() -> Value {
    json!({"type": "object", "properties": {}})
}

/// Collects how turns finish.
#[acton_actor]
struct FinishSpy;

async fn watch_finishes(ai: &mut ActonAI) -> tokio::sync::mpsc::UnboundedReceiver<TurnOutcome> {
    let (outcomes, receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut spy = ai.runtime_mut().new_actor::<FinishSpy>();
    spy.mutate_on_sync::<TurnLifecycle>(move |_actor, ctx| {
        if let TurnLifecycle::TurnFinished { outcome, .. } = ctx.message() {
            let _ = outcomes.send(*outcome);
        }
    });
    spy.handle().subscribe::<TurnLifecycle>().await;
    spy.start().await;
    receiver
}

#[tokio::test]
async fn a_tool_that_panics_surfaces_in_the_callers_task() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "explode", json!({})),
        Round::text("still here"),
    ])
    .await;
    let mut ai = runtime_pointed_at(&server, "turn-panic").await;
    let mut finishes = watch_finishes(&mut ai).await;

    let turn = ai
        .prompt("go")
        .tool("explode", "Panics", no_arguments(), |_args| async {
            panic!("the tool blew up")
        })
        .collect();
    let error = timeout(PATIENCE, tokio::spawn(turn))
        .await
        .expect("a panicking tool must not leave the caller waiting")
        .expect_err("the panic belongs to the caller");

    let payload = error.into_panic();
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"the tool blew up"));
    assert_eq!(finishes.recv().await, Some(TurnOutcome::Interrupted));

    // One turn blowing up says nothing about the next.
    let reply = ai.prompt("again").collect().await.expect("a second turn");
    assert_eq!(reply.text, "still here");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn shutting_down_stops_a_running_tool_and_answers_its_caller() {
    let server = MockServer::start(vec![Round::tool_call("call_1", "hang", json!({}))]).await;
    let ai = runtime_pointed_at(&server, "turn-shutdown").await;
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());

    let turn = {
        let (entered, dropped) = (entered.clone(), dropped.clone());
        ai.prompt("go")
            .tool("hang", "Never returns", no_arguments(), move |_args| {
                let (entered, dropped) = (entered.clone(), dropped.clone());
                async move {
                    let _held = NotifyOnDrop(dropped);
                    entered.notify_one();
                    std::future::pending().await
                }
            })
            .collect()
    };
    let turn = tokio::spawn(turn);
    entered.notified().await;

    timeout(PATIENCE, ai.shutdown())
        .await
        .expect("a hung tool must not hold a shutdown up")
        .expect("shutdown");
    timeout(PATIENCE, dropped.notified())
        .await
        .expect("the tool must be stopped, not left running");
    let error = timeout(PATIENCE, turn)
        .await
        .expect("the caller must hear about the shutdown")
        .expect("the caller's task does not panic")
        .expect_err("the turn never got its answer");
    assert_eq!(error, ActonAIError::runtime_shutdown());
}

#[tokio::test]
async fn a_turn_dropped_while_waiting_to_retry_never_retries() {
    let server = MockServer::start(vec![
        Round::mid_stream_error("partial ", "connection reset by peer"),
        Round::text("nobody asked for this"),
    ])
    .await;
    let mut ai = runtime_pointed_at(&server, "turn-retry-cancel").await;
    let mut finishes = watch_finishes(&mut ai).await;
    let round_ended = Arc::new(Notify::new());

    let turn = {
        let round_ended = round_ended.clone();
        ai.prompt("go")
            .on_end(move |_context, _reason| round_ended.notify_one())
            .collect()
    };
    tokio::select! {
        outcome = turn => panic!("the retry delay has not passed: {outcome:?}"),
        () = round_ended.notified() => {}
    }

    let outcome = timeout(PATIENCE, finishes.recv()).await.expect("a finish");
    assert_eq!(outcome, Some(TurnOutcome::Interrupted));
    // Absence takes time to show: the retry delay is half a second.
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(server.request_count(), 1);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn callbacks_keep_step_with_the_turn() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "look", json!({})),
        Round::text("done"),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "turn-callbacks").await;
    let log = Arc::new(Mutex::new(Vec::new()));
    let note = |what: &'static str| {
        let log = log.clone();
        move || log.lock().unwrap().push(what)
    };

    let (started, ended, ran, seen) = (note("start"), note("end"), note("run"), note("result"));
    ai.prompt("go")
        .on_start(move |_context| started())
        .on_end(move |_context, _reason| ended())
        .with_tool_callback(
            ToolDefinition {
                idempotent: false,
                parallel: false,
                name: "look".to_string(),
                description: "Looks".to_string(),
                input_schema: no_arguments(),
            },
            move |_args| {
                ran();
                async { Ok(json!("seen")) }
            },
            move |_result| seen(),
        )
        .collect()
        .await
        .expect("the turn");

    assert_eq!(
        *log.lock().unwrap(),
        ["start", "end", "run", "result", "start", "end"]
    );
    ai.shutdown().await.expect("shutdown");
}
