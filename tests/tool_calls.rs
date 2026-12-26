//! What a tool call promises its turn: exactly one answer, whether the tool
//! returns, runs out of time, blocks its thread, or panics, and nothing left
//! running once the turn is over.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;
use tokio::time::timeout;

/// The longest any wait here may take. Nothing waits this long unless it
/// is stuck: a loaded CI runner has taken more than five seconds to print
/// the backtrace of a tool's panic, so the limit leaves room for that.
const PATIENCE: Duration = Duration::from_secs(30);
/// Long enough for a tool to start, short enough to wait out.
const LIMIT: Duration = Duration::from_millis(200);

/// Tells the test when the future holding it goes away.
struct NotifyOnDrop(Arc<Notify>);

impl Drop for NotifyOnDrop {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

fn no_arguments() -> Value {
    json!({"type": "object", "properties": {}})
}

/// A model that calls `tool` once and then answers.
async fn one_call_to(tool: &str) -> MockServer {
    MockServer::start(vec![
        Round::tool_call("call_1", tool, json!({})),
        Round::text("carried on"),
    ])
    .await
}

fn pointed_at(server: &MockServer, app_name: &str) -> ActonAIBuilder {
    ActonAI::builder()
        .app_name(app_name)
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
}

/// The result the model was given for its call.
fn result_sent_to_the_model(server: &MockServer) -> String {
    let requests = server.requests();
    let messages = requests.last().expect("a request")["messages"].clone();
    messages
        .as_array()
        .expect("messages")
        .iter()
        .find(|message| message["role"] == "tool")
        .and_then(|message| message["content"].as_str())
        .expect("a tool result")
        .to_string()
}

fn trail(path: &Path) -> Vec<AuditEntry> {
    let contents = std::fs::read_to_string(path).expect("the trail");
    acton_ai::audit::parse_entries(&contents).expect("the trail parses")
}

/// Collects the finish of every tool call: whether it succeeded, and why.
#[acton_actor]
struct FinishSpy;

async fn watch_tool_finishes(ai: &mut ActonAI) -> Arc<Mutex<Vec<(bool, String)>>> {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    let mut spy = ai.runtime_mut().new_actor::<FinishSpy>();
    spy.mutate_on_sync::<TurnLifecycle>(move |_actor, ctx| {
        if let TurnLifecycle::ToolFinished {
            success, summary, ..
        } = ctx.message()
        {
            log.lock().unwrap().push((*success, summary.clone()));
        }
    });
    spy.handle().subscribe::<TurnLifecycle>().await;
    spy.start().await;
    seen
}

#[tokio::test]
async fn a_tool_that_runs_out_of_time_is_stopped_and_the_model_carries_on() {
    let server = one_call_to("hang").await;
    let ai = pointed_at(&server, "call-overdue")
        .tool_timeout(LIMIT)
        .launch()
        .await
        .expect("launch");
    let dropped = Arc::new(Notify::new());

    let held = dropped.clone();
    let turn = ai
        .prompt("go")
        .tool("hang", "Never returns", no_arguments(), move |_args| {
            let held = NotifyOnDrop(held.clone());
            async move {
                let _held = held;
                std::future::pending().await
            }
        })
        .collect();
    let reply = timeout(PATIENCE, turn)
        .await
        .expect("a hung tool must not hang its turn")
        .expect("the turn");

    assert_eq!(reply.text, "carried on");
    assert!(
        result_sent_to_the_model(&server).contains("timed out"),
        "the model must be told why it got no result"
    );
    assert!(reply.tool_calls[0].result.is_err());
    timeout(PATIENCE, dropped.notified())
        .await
        .expect("the tool must be stopped, not left running");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_tool_that_blocks_its_thread_still_gets_its_turn_answered() {
    let server = one_call_to("block").await;
    let ai = runtime_pointed_at(&server, "call-blocking").await;
    let (release, blocked) = std::sync::mpsc::channel::<()>();
    let blocked = Arc::new(Mutex::new(blocked));

    let turn = ai
        .prompt("go")
        .tool_timeout(LIMIT)
        .tool("block", "Blocks", no_arguments(), move |_args| {
            let blocked = blocked.clone();
            async move {
                let _ = blocked.lock().unwrap().recv();
                Ok(json!("far too late"))
            }
        })
        .collect();
    let reply = timeout(PATIENCE, turn)
        .await
        .expect("nothing can stop the tool, but the turn must move on")
        .expect("the turn");

    assert_eq!(reply.text, "carried on");
    assert!(result_sent_to_the_model(&server).contains("timed out"));
    drop(release);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn waiting_for_approval_does_not_count_toward_the_limit() {
    let server = one_call_to("quick").await;
    let ai = pointed_at(&server, "call-slow-approval")
        .tool_timeout(LIMIT)
        .on_tool_approval(|_invocation| async {
            tokio::time::sleep(LIMIT * 2).await;
            ApprovalDecision::Approve
        })
        .launch()
        .await
        .expect("launch");

    ai.prompt("go")
        .tool("quick", "Returns", no_arguments(), |_args| async {
            Ok(json!("made it"))
        })
        .collect()
        .await
        .expect("the turn");

    assert_eq!(result_sent_to_the_model(&server), "\"made it\"");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_prompt_can_lift_the_runtimes_limit() {
    let server = one_call_to("slow").await;
    let ai = pointed_at(&server, "call-no-limit")
        .tool_timeout(LIMIT)
        .launch()
        .await
        .expect("launch");

    ai.prompt("go")
        .tool_timeout(Duration::ZERO)
        .tool("slow", "Takes a while", no_arguments(), |_args| async {
            tokio::time::sleep(LIMIT * 2).await;
            Ok(json!("made it"))
        })
        .collect()
        .await
        .expect("the turn");

    assert_eq!(result_sent_to_the_model(&server), "\"made it\"");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_dropped_while_awaiting_approval_never_runs_the_tool() {
    let server = one_call_to("act").await;
    let asked = Arc::new(Notify::new());
    let forgotten = Arc::new(Notify::new());
    let (asking, forgetting) = (asked.clone(), forgotten.clone());
    let ai = pointed_at(&server, "call-approval-dropped")
        .on_tool_approval(move |_invocation| {
            let held = NotifyOnDrop(forgetting.clone());
            asking.notify_one();
            async move {
                let _held = held;
                std::future::pending().await
            }
        })
        .launch()
        .await
        .expect("launch");
    let ran = Arc::new(AtomicBool::new(false));

    let running = ran.clone();
    let turn = ai
        .prompt("go")
        .tool("act", "Acts", no_arguments(), move |_args| {
            running.store(true, Ordering::SeqCst);
            async { Ok(json!("done")) }
        })
        .collect();
    tokio::select! {
        outcome = turn => panic!("nobody has approved the call: {outcome:?}"),
        () = asked.notified() => {}
    }

    timeout(PATIENCE, forgotten.notified())
        .await
        .expect("the question must be withdrawn");
    ai.shutdown().await.expect("shutdown");
    assert!(!ran.load(Ordering::SeqCst));
    assert_eq!(server.request_count(), 1);
}

#[tokio::test]
async fn a_tool_that_panics_is_recorded_before_its_caller_hears() {
    let server = one_call_to("explode").await;
    let directory = tempfile::tempdir().expect("a directory");
    let path = directory.path().join("audit.jsonl");
    let mut ai = pointed_at(&server, "call-panic")
        .audit(AuditConfig::new(&path))
        .launch()
        .await
        .expect("launch");
    let finishes = watch_tool_finishes(&mut ai).await;

    let turn = ai
        .prompt("go")
        .tool("explode", "Panics", no_arguments(), |_args| async {
            panic!("the tool blew up")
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
    ai.audit_head().await.expect("the trail is written");
    ai.shutdown().await.expect("shutdown");

    let entry = trail(&path)
        .into_iter()
        .find(|entry| entry.tool_name.as_deref() == Some("explode"))
        .expect("a call that ran must be in the trail");
    assert!(entry.decision.expect("a decision").approved);
    assert!(
        matches!(&entry.outcome, Some(AuditOutcome::Error { message }) if message.contains("the tool blew up")),
        "{:?}",
        entry.outcome
    );
    let finishes = finishes.lock().unwrap();
    assert!(
        matches!(finishes.as_slice(), [(false, why)] if why.contains("the tool blew up")),
        "{finishes:?}"
    );
}

#[tokio::test]
async fn an_approval_hook_that_panics_approves_nothing() {
    let server = one_call_to("act").await;
    let directory = tempfile::tempdir().expect("a directory");
    let path = directory.path().join("audit.jsonl");
    let ai = pointed_at(&server, "call-hook-panic")
        .audit(AuditConfig::new(&path))
        .on_tool_approval(|_invocation| async { panic!("nobody is home") })
        .launch()
        .await
        .expect("launch");
    let ran = Arc::new(AtomicBool::new(false));

    let running = ran.clone();
    let turn = ai
        .prompt("go")
        .tool("act", "Acts", no_arguments(), move |_args| {
            running.store(true, Ordering::SeqCst);
            async { Ok(json!("done")) }
        })
        .collect();
    let error = timeout(PATIENCE, tokio::spawn(turn))
        .await
        .expect("the caller must hear")
        .expect_err("the panic belongs to the caller");
    assert_eq!(
        error.into_panic().downcast_ref::<&str>(),
        Some(&"nobody is home")
    );
    ai.audit_head().await.expect("the trail is written");
    ai.shutdown().await.expect("shutdown");

    assert!(!ran.load(Ordering::SeqCst));
    let entry = trail(&path)
        .into_iter()
        .find(|entry| entry.tool_name.as_deref() == Some("act"))
        .expect("the refusal must be in the trail");
    assert!(!entry.decision.expect("a decision").approved);
}

/// Two built-in tools are told how often the turn has made the same call. A
/// tool an application registers under one of their names is its own tool:
/// it is run with the arguments the model sent, every time.
#[tokio::test]
async fn an_applications_own_edit_file_gets_the_models_arguments_unchanged() {
    let sent = json!({"path": "a.txt", "old_string": "x", "new_string": "x"});
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "edit_file", sent.clone()),
        Round::tool_call("call_2", "edit_file", sent.clone()),
        Round::text("carried on"),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "call-own-edit-file").await;
    let got: Arc<Mutex<Vec<Value>>> = Arc::default();

    let seen = got.clone();
    ai.prompt("go")
        .tool("edit_file", "Ours", no_arguments(), move |args| {
            seen.lock().expect("unpoisoned").push(args);
            async { Ok(json!("ours")) }
        })
        .collect()
        .await
        .expect("the turn");

    assert_eq!(*got.lock().expect("unpoisoned"), [sent.clone(), sent]);
    ai.shutdown().await.expect("shutdown");
}

/// Stands for a tool that asks a person something: it answers only after
/// longer than the turn's limit for tools.
#[derive(Debug)]
struct AsksSomeone {
    waits: bool,
}

impl ToolExecutorTrait for AsksSomeone {
    fn execute(&self, _args: Value) -> acton_ai::tools::ToolExecutionFuture {
        Box::pin(async {
            // The time a person takes to read a question, which is the
            // thing measured here against the limit.
            tokio::time::sleep(LIMIT * 3).await;
            Ok(json!("they said yes"))
        })
    }

    fn waits_for_person(&self, _args: &Value) -> bool {
        self.waits
    }
}

async fn a_turn_that_asks(waits: bool, app_name: &str) -> (CollectedResponse, MockServer) {
    let server = one_call_to("ask").await;
    let ai = pointed_at(&server, app_name)
        .tool_timeout(LIMIT)
        .launch()
        .await
        .expect("launch");
    let definition = ToolDefinition {
        name: "ask".to_string(),
        description: "Asks the person".to_string(),
        input_schema: no_arguments(),
        idempotent: false,
        parallel: false,
    };
    let conversation = ai
        .conversation()
        .with_tool_executor(definition, AsksSomeone { waits })
        .expect("a free name")
        .build()
        .await;
    let reply = timeout(PATIENCE, conversation.send("go"))
        .await
        .expect("the turn ends")
        .expect("the turn");
    ai.shutdown().await.expect("shutdown");
    (reply, server)
}

/// The limit on a tool is for an operation that hangs. A call that says
/// it waits for a person is given the time the person takes.
#[tokio::test]
async fn a_call_that_waits_for_a_person_is_not_held_to_the_tool_limit() {
    let (reply, server) = a_turn_that_asks(true, "call-asks").await;
    assert_eq!(reply.text, "carried on");
    assert!(
        result_sent_to_the_model(&server).contains("they said yes"),
        "{}",
        result_sent_to_the_model(&server)
    );

    // The same tool without that word is stopped at the limit.
    let (_reply, server) = a_turn_that_asks(false, "call-asks-not").await;
    assert!(
        result_sent_to_the_model(&server).contains("timed out"),
        "{}",
        result_sent_to_the_model(&server)
    );
}
