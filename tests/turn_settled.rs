//! `TurnSettled`: when nothing of a turn runs any more.
//!
//! An application's actor waits for it before it closes a turn's record or
//! starts work that must not run beside the turn's tools. So it has to come
//! once for every turn, however the turn went, and never before a tool that
//! was cut short has let go of what it held.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, Notify};
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(20);
/// Long enough for a second notice, which should not come, to have come.
const QUIET: Duration = Duration::from_millis(400);
/// How long the test's tool takes to let go of what it holds.
const LETTING_GO: Duration = Duration::from_millis(300);

type Log = mpsc::UnboundedSender<Seen>;

/// What happened, in the order it did.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Seen {
    Round(TurnId),
    Said(TurnId),
    ToolEnded(TurnId),
    /// With whether it answered.
    Ended(TurnId, bool),
    Settled(TurnId),
    /// The tool has let go of what it held.
    LetGo,
}

/// Stands in for an application's actor.
#[derive(Default, Debug)]
struct Session {
    log: Option<Log>,
}

impl Session {
    fn saw(&self, seen: Seen) {
        if let Some(log) = &self.log {
            let _ = log.send(seen);
        }
    }
}

async fn session(ai: &ActonAI, log: Log) -> ActorHandle {
    let mut actor = ai.runtime().clone().new_actor::<Session>();
    actor.model.log = Some(log);
    actor.mutate_on_sync::<RoundStarted>(|actor, ctx| {
        actor.model.saw(Seen::Round(ctx.message().turn_id.clone()));
    });
    actor.mutate_on_sync::<StreamToken>(|actor, ctx| {
        actor.model.saw(Seen::Said(ctx.message().turn_id.clone()));
    });
    actor.mutate_on_sync::<ToolEnded>(|actor, ctx| {
        actor
            .model
            .saw(Seen::ToolEnded(ctx.message().turn_id.clone()));
    });
    actor.mutate_on_sync::<TurnEnded>(|actor, ctx| {
        let ended = ctx.message();
        actor
            .model
            .saw(Seen::Ended(ended.turn_id.clone(), ended.result.is_ok()));
    });
    actor.mutate_on_sync::<TurnSettled>(|actor, ctx| {
        actor
            .model
            .saw(Seen::Settled(ctx.message().turn_id.clone()));
    });
    actor.start().await
}

/// Everything up to the end of `turn` and what little may follow it, with
/// words that follow each other counted once.
async fn all_of(seen: &mut mpsc::UnboundedReceiver<Seen>, turn: &TurnId) -> Vec<Seen> {
    let mut all: Vec<Seen> = Vec::new();
    let settled = Seen::Settled(turn.clone());
    while !all.contains(&settled) {
        let next = timeout(PATIENCE, seen.recv())
            .await
            .unwrap_or_else(|_| panic!("the turn never settled, after {all:?}"))
            .expect("the log is open");
        if all.last() != Some(&next) {
            all.push(next);
        }
    }
    while let Ok(Some(late)) = timeout(QUIET, seen.recv()).await {
        all.push(late);
    }
    all
}

/// Takes its time to go, and then says that it has.
struct Held(Log);

impl Drop for Held {
    fn drop(&mut self) {
        std::thread::sleep(LETTING_GO);
        let _ = self.0.send(Seen::LetGo);
    }
}

fn definition(name: &str) -> ToolDefinition {
    ToolDefinition::new(
        name,
        "For this test",
        json!({"type": "object", "properties": {}}),
    )
}

/// A runtime with a tool `hang`, which says when it is entered, never
/// returns, and is slow to let go. `boom` panics.
async fn runtime(server: &MockServer, log: &Log, entered: &Arc<Notify>) -> ActonAI {
    let (log, entered) = (log.clone(), entered.clone());
    ActonAI::builder()
        .app_name("turn-settled")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .with_tool(definition("hang"), move |_args| {
            let (log, entered) = (log.clone(), entered.clone());
            async move {
                let _held = Held(log);
                entered.notify_one();
                std::future::pending::<Result<serde_json::Value, ToolError>>().await
            }
        })
        .with_tool(definition("boom"), |args| async move {
            assert!(args["way out"].is_string(), "the tool breaks");
            Ok(args)
        })
        .launch()
        .await
        .expect("launching the runtime must succeed")
}

fn hang() -> Round {
    Round::tool_call("call_1", "hang", json!({}))
}

#[tokio::test]
async fn an_answered_turn_settles_once_after_its_end() {
    let server = MockServer::start(vec![Round::text("One."), Round::text("Two.")]).await;
    let ai = runtime_pointed_at(&server, "turn-settled-answered").await;
    let (log, mut seen) = mpsc::unbounded_channel();
    let session = session(&ai, log).await;

    let prompt = ai.prompt("One?").report_to(&session).start();
    let turn = prompt.await.expect("started");
    let whole = |turn: &TurnId| {
        [
            Seen::Round(turn.clone()),
            Seen::Said(turn.clone()),
            Seen::Ended(turn.clone(), true),
            Seen::Settled(turn.clone()),
        ]
    };
    assert_eq!(all_of(&mut seen, &turn).await, whole(&turn));

    let conv = ai.conversation().build().await;
    let options = TurnOptions::new().report_to(&session);
    let turn = conv.start("Two?", options).await.expect("started");
    assert_eq!(all_of(&mut seen, &turn).await, whole(&turn));

    ai.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_shows_at_once_and_settles_when_the_tool_has_let_go() {
    let server = MockServer::start(vec![hang(), hang()]).await;
    let (log, mut seen) = mpsc::unbounded_channel();
    let entered = Arc::new(Notify::new());
    let ai = runtime(&server, &log, &entered).await;
    let session = session(&ai, log).await;
    let stopped = |turn: &TurnId| {
        [
            Seen::Round(turn.clone()),
            Seen::Ended(turn.clone(), false),
            Seen::LetGo,
            Seen::Settled(turn.clone()),
        ]
    };

    let prompt = ai.prompt("Hang.").report_to(&session).start();
    let turn = prompt.await.expect("started");
    entered.notified().await;
    ai.cancel_turn(&turn).await;
    assert_eq!(all_of(&mut seen, &turn).await, stopped(&turn));

    let conv = ai.conversation().build().await;
    let options = TurnOptions::new().report_to(&session);
    let turn = conv.start("Hang.", options).await.expect("started");
    entered.notified().await;
    ai.cancel_turn(&turn).await;
    assert_eq!(all_of(&mut seen, &turn).await, stopped(&turn));

    ai.shutdown().await.expect("shutdown");
}

/// It never ran, so there is nothing to wait for. The turn ahead of it is
/// still running then, and settles by itself.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_turn_stopped_while_it_waits_in_line_settles_at_once() {
    let server = MockServer::start(vec![hang()]).await;
    let (log, mut seen) = mpsc::unbounded_channel();
    let entered = Arc::new(Notify::new());
    let ai = runtime(&server, &log, &entered).await;
    let session = session(&ai, log).await;
    let conv = ai.conversation().build().await;
    let options = || TurnOptions::new().report_to(&session);

    let running = conv.start("Hang.", options()).await.expect("started");
    entered.notified().await;
    let waiting = conv.start("Next.", options()).await.expect("started");
    ai.cancel_turn(&waiting).await;
    assert_eq!(
        all_of(&mut seen, &waiting).await,
        [
            Seen::Round(running.clone()),
            Seen::Ended(waiting.clone(), false),
            Seen::Settled(waiting),
        ]
    );

    ai.cancel_turn(&running).await;
    assert_eq!(
        all_of(&mut seen, &running).await,
        [
            Seen::Ended(running.clone(), false),
            Seen::LetGo,
            Seen::Settled(running),
        ]
    );

    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_that_fails_or_panics_settles_once() {
    let server = MockServer::start(vec![
        Round::mid_stream_error("Well, ", "invalid request"),
        Round::tool_call("call_1", "boom", json!({})),
    ])
    .await;
    let (log, mut seen) = mpsc::unbounded_channel();
    let ai = runtime(&server, &log, &Arc::default()).await;
    let session = session(&ai, log).await;

    for asked in ["Fail.", "Panic."] {
        let prompt = ai.prompt(asked).report_to(&session).start();
        let turn = prompt.await.expect("started");
        let all = all_of(&mut seen, &turn).await;
        assert!(
            all.ends_with(&[Seen::Ended(turn.clone(), false), Seen::Settled(turn)]),
            "{asked} {all:?}"
        );
    }

    ai.shutdown().await.expect("shutdown");
}

/// The agent's own turn runs the tool. The caller's turn is the one that is
/// stopped, and it is the only one the application knows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_turn_settles_after_the_turns_delegated_below_it() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "helper", json!({ "task": "Ask further." })),
        Round::tool_call("call_2", "worker", json!({ "task": "Hang." })),
        hang(),
    ])
    .await;
    let (log, mut seen) = mpsc::unbounded_channel();
    let entered = Arc::new(Notify::new());
    let ai = runtime(&server, &log, &entered).await;
    let session = session(&ai, log).await;
    let agent = |name: &'static str, config: AgentConfig| {
        let agent = Agent::create(&ai, config.with_name(name)).expect("in order");
        async move { agent.start().await }
    };
    let worker = AgentConfig::new("Work.").with_tools(&["hang"]);
    let worker = agent("worker", worker).await;
    let helper = AgentConfig::new("Help.").with_delegate(Delegate::new(
        "worker",
        "Ask the worker.",
        &worker,
    ));
    let helper = agent("helper", helper).await;

    let prompt = ai
        .prompt("Go.")
        .with_delegate(Delegate::new("helper", "Ask the helper.", &helper))
        .report_to(&session)
        .start();
    let turn = prompt.await.expect("started");
    entered.notified().await;
    ai.cancel_turn(&turn).await;

    assert_eq!(
        all_of(&mut seen, &turn).await,
        [
            Seen::Round(turn.clone()),
            Seen::Ended(turn.clone(), false),
            Seen::LetGo,
            Seen::Settled(turn),
        ]
    );

    ai.shutdown().await.expect("shutdown");
}

/// The actor lives on another runtime, so it is there to hear of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_turn_ended_by_a_shutdown_settles_once() {
    let server = MockServer::start(vec![hang()]).await;
    let (log, mut seen) = mpsc::unbounded_channel();
    let entered = Arc::new(Notify::new());
    let ai = runtime(&server, &log, &entered).await;
    let elsewhere = runtime_pointed_at(&server, "turn-settled-elsewhere").await;
    let session = session(&elsewhere, log).await;

    let prompt = ai.prompt("Hang.").report_to(&session).start();
    let turn = prompt.await.expect("started");
    entered.notified().await;
    ai.shutdown().await.expect("shutdown");

    let all = all_of(&mut seen, &turn).await;
    let count = |wanted: &Seen| all.iter().filter(|seen| *seen == wanted).count();
    assert_eq!(count(&Seen::Settled(turn.clone())), 1, "{all:?}");
    assert_eq!(count(&Seen::Ended(turn.clone(), false)), 1, "{all:?}");
    let at = |wanted: &Seen| all.iter().position(|seen| seen == wanted);
    assert!(at(&Seen::LetGo) < at(&Seen::Settled(turn)), "{all:?}");

    elsewhere.shutdown().await.expect("shutdown");
}

/// Long enough for a turn to give up on a tool that cannot be stopped, and
/// for the framework to give up on it after that.
const GIVING_UP: Duration = Duration::from_secs(20);

/// A tool that blocks its thread does not notice that it should stop, so its
/// turn cannot wait for it: whoever waits for the turn, or for all of them,
/// would wait for as long as the tool likes.
async fn blocked_turn_ends(time_limit: Option<Duration>) {
    let rounds = vec![
        Round::tool_call("call_1", "block", json!({})),
        Round::text("Gave up."),
    ];
    let server = MockServer::start(rounds).await;
    let entered = Arc::new(Notify::new());
    // Dropping `free` lets the tool's thread go.
    let (free, blocked) = std::sync::mpsc::channel::<()>();
    let blocked = Arc::new(std::sync::Mutex::new(blocked));
    let tool_entered = entered.clone();
    let mut builder = ActonAI::builder()
        .app_name("turn-blocked")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .with_tool(definition("block"), move |_args| {
            let (entered, blocked) = (tool_entered.clone(), blocked.clone());
            async move {
                entered.notify_one();
                let _ = blocked.lock().expect("one call only").recv();
                Ok(json!("let go"))
            }
        });
    if let Some(limit) = time_limit {
        builder = builder.tool_timeout(limit);
    }
    let ai = builder.launch().await.expect("launched");
    let (log, mut seen) = mpsc::unbounded_channel();
    let session = session(&ai, log).await;

    let prompt = ai.prompt("Block.").report_to(&session).start();
    let turn = prompt.await.expect("started");
    entered.notified().await;
    if time_limit.is_none() {
        ai.cancel_turn(&turn).await;
    }
    let settled = Seen::Settled(turn.clone());
    let waited = timeout(GIVING_UP, async {
        while seen.recv().await.expect("the log is open") != settled {}
    })
    .await;
    // Before anything can fail: a runtime waits for its threads when dropped.
    drop(free);
    waited.expect("the turn stops waiting for its tool");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancelled_turn_does_not_wait_for_good_on_a_tool_that_blocks() {
    blocked_turn_ends(None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answered_turn_does_not_wait_for_good_on_a_tool_that_blocks() {
    blocked_turn_ends(Some(Duration::from_millis(100))).await;
}
