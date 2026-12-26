//! A conversation that keeps each turn's tool work in its history.
//!
//! With `keep_tool_rounds(true)` the model's requests for tool calls and
//! what each returned stay between a message and its answer, so a later
//! turn is sent what an earlier one read or ran. Every test here drives a
//! real conversation against a scripted server and reads what the server
//! was sent.

mod mock_llm;

use acton_ai::prelude::*;
use acton_ai::types::ToolCallId;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Notify;
use tokio::time::timeout;

/// The longest any wait here may take. Nothing waits this long unless it
/// is stuck.
const PATIENCE: Duration = Duration::from_secs(30);

/// What a call that had started when its turn was stopped is answered
/// with in the history.
const STOPPED: &str = "stopped before it finished; it may have partly run";

fn definition(name: &str) -> ToolDefinition {
    ToolDefinition {
        name: name.to_string(),
        description: "For this test".to_string(),
        input_schema: json!({"type": "object", "properties": {}}),
        idempotent: false,
        parallel: false,
    }
}

async fn soon<T>(what: &str, future: impl std::future::Future<Output = T>) -> T {
    timeout(PATIENCE, future)
        .await
        .unwrap_or_else(|_| panic!("{what} took too long"))
}

/// A tool that says when it starts and returns only once released.
#[derive(Clone, Default)]
struct Gate {
    entered: Arc<Notify>,
    dropped: Arc<Notify>,
}

struct NotifyOnDrop(Arc<Notify>);

impl Drop for NotifyOnDrop {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

/// A conversation with a `look` tool that answers at once, a `wait` tool
/// that stops at `gate` for good, and an `explode` tool that panics.
async fn conversation(ai: &ActonAI, gate: &Gate, keep: bool) -> Conversation {
    let gate = gate.clone();
    ai.conversation()
        .keep_tool_rounds(keep)
        .with_tool(definition("look"), |_args| async {
            Ok(json!({ "seen": "the file's contents" }))
        })
        .expect("the name is free")
        .with_tool(definition("wait"), move |_args| {
            let gate = gate.clone();
            async move {
                let _held = NotifyOnDrop(gate.dropped);
                gate.entered.notify_one();
                std::future::pending::<()>().await;
                Ok(json!("never"))
            }
        })
        .expect("the name is free")
        .with_tool(definition("explode"), |_args| async {
            panic!("the tool blew up")
        })
        .expect("the name is free")
        .build()
        .await
}

/// Each message of a history as `role`, with the ids of the calls an
/// assistant message asks for, or the id and text of a tool result.
fn shape(history: &[Message]) -> Vec<String> {
    history
        .iter()
        .map(|message| match message.role {
            MessageRole::Tool => format!("tool: {}", message.text()),
            MessageRole::Assistant if message.tool_calls.is_some() => format!(
                "assistant calls {}",
                message
                    .tool_calls
                    .iter()
                    .flatten()
                    .map(|call| call.name.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
            role => format!("{role}: {}", message.text()),
        })
        .collect()
}

/// The ids of the calls in a history, and of the results, each in order.
fn call_ids(history: &[Message]) -> (Vec<String>, Vec<String>) {
    let asked = history
        .iter()
        .flat_map(|message| message.tool_calls.iter().flatten())
        .map(|call| call.id.clone())
        .collect();
    let answered = history
        .iter()
        .filter_map(|message| message.tool_call_id.clone())
        .collect();
    (asked, answered)
}

fn messages(request: &Value) -> &Vec<Value> {
    request["messages"].as_array().expect("messages")
}

#[tokio::test]
async fn a_conversation_keeps_only_the_answer_unless_asked_to_keep_more() {
    let server = MockServer::start(vec![
        Round::tool_call("provider_1", "look", json!({})),
        Round::text("It says hello."),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "tool-history-off").await;
    let conversation = conversation(&ai, &Gate::default(), false).await;

    conversation
        .send("What is in it?")
        .await
        .expect("an answer");

    assert_eq!(
        shape(&conversation.history()),
        ["user: What is in it?", "assistant: It says hello."]
    );
    // And the call keeps the provider's own id.
    let second = &server.requests()[1];
    assert_eq!(messages(second)[1]["tool_calls"][0]["id"], "provider_1");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_finished_turn_leaves_its_rounds_and_the_next_turn_is_sent_them() {
    let server = MockServer::start(vec![
        Round::tool_call("provider_1", "look", json!({})),
        Round::tool_call("provider_2", "look", json!({})),
        Round::text("It says hello."),
        Round::text("As I read before."),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "tool-history-kept").await;
    let conversation = conversation(&ai, &Gate::default(), true).await;

    conversation
        .send("What is in it?")
        .await
        .expect("an answer");

    let history = conversation.history();
    assert_eq!(
        shape(&history),
        [
            "user: What is in it?",
            "assistant calls look",
            "tool: {\"seen\":\"the file's contents\"}",
            "assistant calls look",
            "tool: {\"seen\":\"the file's contents\"}",
            "assistant: It says hello.",
        ]
    );
    // Every call is named with an id of ours, and answered under it.
    let (asked, answered) = call_ids(&history);
    assert_eq!(asked, answered);
    assert_eq!(asked.len(), 2);
    for id in &asked {
        ToolCallId::parse(id).unwrap_or_else(|error| panic!("{id}: {error}"));
    }

    conversation.send("And again?").await.expect("an answer");

    // The next turn's request carries the rounds, and carries them as the
    // turn that made them did: the same messages, so a provider's cache of
    // that request's start still holds.
    let requests = server.requests();
    let within = messages(&requests[2]);
    let after = messages(&requests[3]);
    assert_eq!(within.len(), 5, "{within:?}");
    assert_eq!(&after[..5], &within[..]);
    assert_eq!(after[5]["content"], "It says hello.");
    assert_eq!(after[6]["content"], "And again?");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_stopped_inside_a_round_keeps_what_had_started() {
    // Three calls in one round: the first returns, the second never does,
    // and the third is never reached.
    let server = MockServer::start(vec![
        Round::tool_call("provider_1", "look", json!({}))
            .with_tool_call("provider_2", "wait", json!({}))
            .with_tool_call("provider_3", "look", json!({})),
        Round::text("I had read it and was waiting."),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "tool-history-stopped").await;
    let gate = Gate::default();
    let conversation = conversation(&ai, &gate, true).await;

    tokio::select! {
        _ = conversation.send("Do all three") => panic!("the tool never returned"),
        () = gate.entered.notified() => {}
    }
    soon("stopping the tool", gate.dropped.notified()).await;
    conversation
        .sync()
        .await
        .expect("the conversation is running");

    let history = conversation.history();
    assert_eq!(
        shape(&history),
        [
            "user: Do all three".to_string(),
            "assistant calls look wait".to_string(),
            "tool: {\"seen\":\"the file's contents\"}".to_string(),
            format!("tool: {STOPPED}"),
        ]
    );
    let (asked, answered) = call_ids(&history);
    assert_eq!(asked, answered);

    // The next turn is sent that work, and the provider accepts it: a call
    // without a result would have been refused or dropped.
    let reply = soon("the next send", conversation.send("What happened?"))
        .await
        .expect("an answer");
    assert_eq!(reply.text, "I had read it and was waiting.");
    let sent = messages(&server.requests()[1]).clone();
    let roles: Vec<&str> = sent
        .iter()
        .map(|message| message["role"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(roles, ["user", "assistant", "tool", "tool", "user"]);
    assert_eq!(sent[3]["content"], STOPPED);
    assert_eq!(sent[1]["tool_calls"].as_array().map(Vec::len), Some(2));
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_that_fails_keeps_the_rounds_it_had_done() {
    let server = MockServer::start(vec![
        Round::tool_call("provider_1", "look", json!({})),
        Round::tool_call("provider_2", "explode", json!({})),
        Round::text("The second step failed."),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "tool-history-failed").await;
    let conversation = conversation(&ai, &Gate::default(), true).await;

    let error = soon("the failure", conversation.send("Look, then explode"))
        .await
        .expect_err("the tool panicked");
    assert!(error.to_string().contains("the tool blew up"), "{error}");

    // The round that finished is whole. The call that panicked had started
    // and has no result of its own.
    let history = conversation.history();
    assert_eq!(
        shape(&history),
        [
            "user: Look, then explode".to_string(),
            "assistant calls look".to_string(),
            "tool: {\"seen\":\"the file's contents\"}".to_string(),
            "assistant calls explode".to_string(),
            format!("tool: {STOPPED}"),
        ]
    );
    let (asked, answered) = call_ids(&history);
    assert_eq!(asked, answered);

    let reply = conversation
        .send("What happened?")
        .await
        .expect("a second turn");
    assert_eq!(reply.text, "The second step failed.");
    assert_eq!(conversation.history().len(), history.len() + 2);
    ai.shutdown().await.expect("shutdown");
}
