//! What a tool that says `parallel` gets, and what it can never get around.
//!
//! Nothing here measures time. A test that needs two calls to overlap makes
//! them wait for each other, so it finishes only if they do.

mod mock_llm;

use acton_ai::checkpoint::CheckpointConfig;
use acton_ai::prelude::*;
use acton_ai::prompt::PromptBuilder;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Barrier, Notify, Semaphore};
use tokio::time::timeout;

/// The longest any wait here may take. Nothing waits this long unless it
/// is stuck: a loaded CI runner has taken more than five seconds to print
/// the backtrace of a tool's panic, so the limit leaves room for that.
const PATIENCE: Duration = Duration::from_secs(30);

/// How many pieces of work are under way, and the most there ever were.
#[derive(Clone, Default)]
struct Gauge {
    now: Arc<AtomicUsize>,
    most: Arc<AtomicUsize>,
}

impl Gauge {
    /// Counts as under way for long enough that anything free to overlap
    /// with it would.
    async fn measure(&self) {
        let now = self.now.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(20)).await;
        self.now.fetch_sub(1, Ordering::SeqCst);
    }

    fn most(&self) -> usize {
        self.most.load(Ordering::SeqCst)
    }
}

/// Tells the test when the future holding it goes away.
struct CountOnDrop(Arc<Semaphore>);

impl Drop for CountOnDrop {
    fn drop(&mut self) {
        self.0.add_permits(1);
    }
}

fn definition(name: &str) -> ToolDefinition {
    ToolDefinition::new(
        name,
        "For this test",
        json!({"type": "object", "properties": {"n": {"type": "integer"}}}),
    )
}

/// A model that calls `tool` `count` times at once, numbering the calls from
/// zero, and then answers.
async fn calls_to(tool: &str, count: usize) -> MockServer {
    let round = (1..count).fold(
        Round::tool_call("call_0", tool, json!({"n": 0})),
        |round, n| round.with_tool_call(&format!("call_{n}"), tool, json!({"n": n})),
    );
    MockServer::start(vec![round, Round::text("done")]).await
}

fn pointed_at(server: &MockServer, app_name: &str) -> ActonAIBuilder {
    ActonAI::builder()
        .app_name(app_name)
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
}

/// The results the model was given, in the order it was given them.
fn results_sent_to_the_model(server: &MockServer) -> Vec<String> {
    server.requests().last().expect("a request")["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter(|message| message["role"] == "tool")
        .map(|message| message["content"].as_str().unwrap_or_default().to_string())
        .collect()
}

async fn collect(prompt: PromptBuilder) -> CollectedResponse {
    timeout(PATIENCE, prompt.collect())
        .await
        .expect("the calls must overlap for this turn to finish")
        .expect("the turn")
}

#[tokio::test]
async fn overlapping_calls_are_reported_in_the_order_the_model_asked() {
    let server = calls_to("look", 2).await;
    let ai = runtime_pointed_at(&server, "parallel-order").await;
    let second_done = Arc::new(Notify::new());

    // The first call cannot return before the second has.
    let prompt = ai
        .prompt("go")
        .with_tool(definition("look").parallel(), move |args| {
            let second_done = second_done.clone();
            async move {
                if args["n"] == 0 {
                    second_done.notified().await;
                } else {
                    second_done.notify_one();
                }
                Ok(args["n"].clone())
            }
        });
    let reply = collect(prompt).await;

    assert_eq!(results_sent_to_the_model(&server), ["0", "1"]);
    let ids: Vec<&str> = reply.tool_calls.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, ["call_0", "call_1"]);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_tool_that_says_nothing_runs_alone() {
    let server = calls_to("touch", 3).await;
    let ai = runtime_pointed_at(&server, "parallel-default").await;
    let gauge = Gauge::default();

    let measured = gauge.clone();
    let prompt = ai
        .prompt("go")
        .with_tool(definition("touch"), move |_args| {
            let gauge = measured.clone();
            async move {
                gauge.measure().await;
                Ok(Value::Null)
            }
        });
    collect(prompt).await;

    assert_eq!(gauge.most(), 1);
    assert_eq!(server.request_count(), 2);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_long_round_overlaps_up_to_the_limit_and_is_checkpointed() {
    let server = calls_to("look", 20).await;
    let ai = pointed_at(&server, "parallel-limit")
        .checkpoint(CheckpointConfig::new(":memory:"))
        .launch()
        .await
        .expect("launch");
    let store = ai.checkpoint_store().expect("checkpointing is configured");
    let (gauge, full) = (Gauge::default(), Arc::new(Barrier::new(8)));

    let measured = gauge.clone();
    let prompt = ai
        .prompt("go")
        .checkpoint(store, CheckpointId::new())
        .with_tool(definition("look").parallel(), move |args| {
            let (gauge, full) = (measured.clone(), full.clone());
            async move {
                // The first eight only finish together.
                if args["n"].as_u64() < Some(8) {
                    full.wait().await;
                }
                gauge.measure().await;
                Ok(args["n"].clone())
            }
        });
    let reply = collect(prompt).await;

    assert_eq!(reply.tool_calls.len(), 20);
    let expected: Vec<String> = (0..20).map(|n| n.to_string()).collect();
    assert_eq!(results_sent_to_the_model(&server), expected);
    assert!(gauge.most() <= 8, "{} at once", gauge.most());
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn overlapping_calls_cannot_slip_past_a_cap_together() {
    let server = calls_to("look", 3).await;
    let ai = pointed_at(&server, "parallel-cap")
        .tool_policy(ToolPolicy::new().cap_per_turn("look", 1))
        .launch()
        .await
        .expect("launch");
    let ran = Arc::new(AtomicUsize::new(0));

    let counter = ran.clone();
    let prompt = ai
        .prompt("go")
        .with_tool(definition("look").parallel(), move |_args| {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(json!("seen"))
            }
        });
    collect(prompt).await;

    assert_eq!(ran.load(Ordering::SeqCst), 1);
    let results = results_sent_to_the_model(&server);
    assert_eq!(results[0], "\"seen\"");
    for refused in &results[1..] {
        assert!(refused.contains("at most 1 time"), "{refused}");
    }
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn approval_is_asked_for_one_call_at_a_time_and_the_calls_still_overlap() {
    let server = calls_to("look", 3).await;
    let gauge = Gauge::default();
    let asked = gauge.clone();
    let ai = pointed_at(&server, "parallel-approval")
        .on_tool_approval(move |_invocation| {
            let gauge = asked.clone();
            async move {
                gauge.measure().await;
                ApprovalDecision::Approve
            }
        })
        .launch()
        .await
        .expect("launch");
    let all_running = Arc::new(Barrier::new(3));

    let prompt = ai
        .prompt("go")
        .with_tool(definition("look").parallel(), move |_args| {
            let all_running = all_running.clone();
            async move {
                all_running.wait().await;
                Ok(Value::Null)
            }
        });
    collect(prompt).await;

    assert_eq!(gauge.most(), 1);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn nothing_overlaps_under_a_strict_trail() {
    let directory = tempfile::tempdir().expect("a directory");
    let trail = AuditConfig::new(directory.path().join("audit.jsonl"))
        .with_durability(AuditDurability::Strict);
    let server = calls_to("look", 3).await;
    let ai = pointed_at(&server, "parallel-strict")
        .audit(trail)
        .launch()
        .await
        .expect("launch");
    let gauge = Gauge::default();

    let measured = gauge.clone();
    let look = definition("look").parallel().idempotent();
    let prompt = ai.prompt("go").with_tool(look, move |_args| {
        let gauge = measured.clone();
        async move {
            gauge.measure().await;
            Ok(Value::Null)
        }
    });
    collect(prompt).await;

    assert_eq!(gauge.most(), 1);
    ai.shutdown().await.expect("shutdown");
}

/// Three calls that never return: how many are running, and how many have
/// been let go of.
#[derive(Clone)]
struct Hanging {
    running: Arc<Semaphore>,
    dropped: Arc<Semaphore>,
}

impl Hanging {
    fn new() -> Self {
        Self {
            running: Arc::new(Semaphore::new(0)),
            dropped: Arc::new(Semaphore::new(0)),
        }
    }

    async fn hang(self) -> Result<Value, ToolError> {
        let _held = CountOnDrop(self.dropped);
        self.running.add_permits(1);
        std::future::pending().await
    }

    async fn count(what: &Semaphore, calls: u32) {
        timeout(PATIENCE, what.acquire_many(calls))
            .await
            .expect("not every call got there")
            .expect("the semaphore stays open")
            .forget();
    }
}

#[tokio::test]
async fn dropping_a_prompt_stops_every_call_it_was_making() {
    let server = calls_to("hang", 3).await;
    let ai = runtime_pointed_at(&server, "parallel-drop").await;
    let hanging = Hanging::new();

    let tool = hanging.clone();
    let turn = tokio::spawn(
        ai.prompt("go")
            .with_tool(definition("hang").parallel(), move |_args| {
                tool.clone().hang()
            })
            .collect(),
    );
    Hanging::count(&hanging.running, 3).await;
    turn.abort();

    Hanging::count(&hanging.dropped, 3).await;
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_call_that_panics_ends_the_turn_and_stops_the_others() {
    let server = calls_to("hang", 3).await;
    let ai = runtime_pointed_at(&server, "parallel-panic").await;
    let hanging = Hanging::new();

    let tool = hanging.clone();
    let turn = ai
        .prompt("go")
        .with_tool(definition("hang").parallel(), move |args| {
            let tool = tool.clone();
            async move {
                if args["n"] == 2 {
                    // Not before the others are under way.
                    Hanging::count(&tool.running, 2).await;
                    panic!("the tool blew up");
                }
                tool.hang().await
            }
        })
        .collect();
    let error = timeout(PATIENCE, tokio::spawn(turn))
        .await
        .expect("the caller must hear")
        .expect_err("the panic belongs to the caller");

    assert_eq!(
        error.into_panic().downcast_ref::<&str>(),
        Some(&"the tool blew up")
    );
    Hanging::count(&hanging.dropped, 2).await;
    ai.shutdown().await.expect("shutdown");
}

/// Hears which tool calls finish.
#[acton_actor]
struct FinishSpy;

#[tokio::test]
async fn an_agent_is_executing_until_its_last_tool_is_done() {
    let round =
        Round::tool_call("slow", "hang", json!({})).with_tool_call("fast", "look", json!({}));
    let server = MockServer::start(vec![round]).await;
    let hanging = Hanging::new();
    let tool = hanging.clone();
    let ai = pointed_at(&server, "parallel-agent")
        .with_tool(definition("hang").parallel(), move |_args| {
            tool.clone().hang()
        })
        .with_tool(definition("look").parallel(), |_args| async {
            Ok(Value::Null)
        })
        .launch()
        .await
        .expect("launch");
    let finished = Arc::new(Mutex::new(Vec::new()));
    let heard = Arc::new(Notify::new());
    let (log, bell) = (finished.clone(), heard.clone());
    let mut spy = ai.runtime().clone().new_actor::<FinishSpy>();
    spy.mutate_on_sync::<TurnLifecycle>(move |_actor, ctx| {
        if let TurnLifecycle::ToolFinished { tool_call_id, .. } = ctx.message() {
            log.lock().unwrap().push(tool_call_id.clone());
            bell.notify_one();
        }
    });
    spy.handle().subscribe::<TurnLifecycle>().await;
    spy.start().await;
    let config = AgentConfig::new("Look around.").with_tools(&["hang", "look"]);
    let agent = Agent::create(&ai, config).expect("an agent").start().await;

    agent.send(UserPrompt::new("go")).await;
    Hanging::count(&hanging.running, 1).await;
    timeout(PATIENCE, heard.notified())
        .await
        .expect("the fast tool finishes");
    // The agent has the same news in its mailbox once the broker is done.
    ai.runtime()
        .broker()
        .ask(FlushBroadcasts)
        .await
        .expect("the broker answers");
    let status = agent.ask(GetStatus).await.expect("the agent answers");

    assert_eq!(*finished.lock().unwrap(), ["fast"]);
    assert_eq!(status.state, AgentState::Executing.to_string());
    ai.shutdown().await.expect("shutdown");
}
