//! What a conversation promises while one of its turns is running.
//!
//! The turn runs off the conversation's mailbox, so the conversation can be
//! cancelled and shut down in the middle of it. Everything else has to wait
//! its turn all the same.

mod mock_llm;

use acton_ai::prelude::*;
use acton_ai::providers::ProviderLocation;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Notify;
use tokio::time::timeout;

/// The longest any wait here may take. Nothing waits this long unless it
/// is stuck: a loaded CI runner has taken more than five seconds to print
/// the backtrace of a tool's panic, so the limit leaves room for that.
const PATIENCE: Duration = Duration::from_secs(30);

/// A tool that says when it starts, when it is let go of, and that returns
/// only once released.
#[derive(Clone, Default)]
struct Gate {
    entered: Arc<Notify>,
    released: Arc<Notify>,
    dropped: Arc<Notify>,
}

struct NotifyOnDrop(Arc<Notify>);

impl Drop for NotifyOnDrop {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

fn definition(name: &str) -> ToolDefinition {
    ToolDefinition {
        name: name.to_string(),
        description: "For this test".to_string(),
        input_schema: json!({"type": "object", "properties": {}}),
        idempotent: false,
        parallel: false,
    }
}

/// A conversation whose `wait` tool stops at `gate`.
async fn gated(ai: &ActonAI, gate: &Gate) -> Conversation {
    let gate = gate.clone();
    ai.conversation()
        .with_tool(definition("wait"), move |_args| {
            let gate = gate.clone();
            async move {
                let _held = NotifyOnDrop(gate.dropped);
                gate.entered.notify_one();
                gate.released.notified().await;
                Ok(json!("released"))
            }
        })
        .expect("the name is free")
        .build()
        .await
}

async fn soon<T>(what: &str, future: impl std::future::Future<Output = T>) -> T {
    timeout(PATIENCE, future)
        .await
        .unwrap_or_else(|_| panic!("{what} took too long"))
}

/// What the model was sent in `request`, as `role: content`.
fn transcript(request: &Value) -> Vec<String> {
    request["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .map(|message| {
            let text = |key: &str| message[key].as_str().unwrap_or_default().to_string();
            format!("{}: {}", text("role"), text("content"))
        })
        .collect()
}

fn texts(conversation: &Conversation) -> Vec<String> {
    let history = conversation.history();
    history
        .into_iter()
        .map(|message| message.text().into_owned())
        .collect()
}

#[tokio::test]
async fn the_answer_is_in_the_history_by_the_time_the_caller_has_it() {
    let rounds = (0..20).map(|_| Round::text("answer")).collect();
    let server = MockServer::start(rounds).await;
    let ai = runtime_pointed_at(&server, "conversation-history").await;
    let conversation = ai.conversation().build().await;

    for sent in 1..=20 {
        conversation.send("question").await.expect("an answer");
        assert_eq!(conversation.len(), sent * 2);
        assert_eq!(conversation.history().len(), sent * 2);
    }
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn whatever_arrives_during_a_turn_is_applied_after_it_and_in_order() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "wait", json!({})),
        Round::text("first answer"),
        Round::text("second answer"),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "conversation-order").await;
    let gate = Gate::default();
    let conversation = gated(&ai, &gate).await;

    let first = {
        let conversation = conversation.clone();
        tokio::spawn(async move { conversation.send("first").await })
    };
    soon("the tool", gate.entered.notified()).await;

    conversation.clear().await;
    conversation.set_system_prompt("Be brief.").await;
    let synced = conversation.sync();
    tokio::pin!(synced);
    assert!(
        timeout(Duration::from_millis(50), &mut synced)
            .await
            .is_err(),
        "nothing behind the running turn has been applied yet"
    );
    assert_eq!(texts(&conversation), ["first"]);
    assert_eq!(conversation.system_prompt(), None);

    gate.released.notify_one();
    soon("the sync", synced).await.expect("applied");
    assert!(conversation.is_empty());
    assert_eq!(conversation.system_prompt().as_deref(), Some("Be brief."));
    let first = soon("the first answer", first).await.expect("no panic");
    assert_eq!(first.expect("an answer").text, "first answer");

    conversation.send("second").await.expect("an answer");
    let requests = server.requests();
    assert_eq!(
        transcript(&requests[2]),
        ["system: Be brief.", "user: second"]
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn dropping_a_send_stops_its_turn_and_leaves_the_conversation_usable() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "wait", json!({})),
        Round::text("second answer"),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "conversation-cancel").await;
    let gate = Gate::default();
    let conversation = gated(&ai, &gate).await;

    tokio::select! {
        _ = conversation.send("first") => panic!("the tool never returned"),
        () = gate.entered.notified() => {}
    }
    soon("stopping the tool", gate.dropped.notified()).await;

    let second = soon("the next send", conversation.send("second")).await;
    assert_eq!(second.expect("an answer").text, "second answer");
    // The stopped turn's call had started, so it is kept and says so.
    assert_eq!(
        texts(&conversation),
        [
            "first",
            "",
            "stopped before it finished; it may have partly run",
            "second",
            "second answer"
        ]
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_send_abandoned_in_line_is_never_sent() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "wait", json!({})),
        Round::text("first answer"),
        Round::text("third answer"),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "conversation-abandon").await;
    let gate = Gate::default();
    let conversation = gated(&ai, &gate).await;

    let first = {
        let conversation = conversation.clone();
        tokio::spawn(async move { conversation.send("first").await })
    };
    soon("the tool", gate.entered.notified()).await;
    let abandoned = timeout(Duration::from_millis(50), conversation.send("second")).await;
    assert!(abandoned.is_err(), "the first turn is still running");

    gate.released.notify_one();
    let first = soon("the first answer", first).await.expect("no panic");
    first.expect("an answer");
    conversation.send("third").await.expect("an answer");

    assert_eq!(server.request_count(), 3);
    assert_eq!(
        texts(&conversation),
        [
            "first",
            "",
            "\"released\"",
            "first answer",
            "third",
            "third answer"
        ]
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_tool_that_panics_fails_the_send_and_not_the_conversation() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "explode", json!({})),
        Round::text("still here"),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "conversation-panic").await;
    let conversation = ai
        .conversation()
        .with_tool(definition("explode"), |_args| async {
            panic!("the tool blew up")
        })
        .expect("the name is free")
        .build()
        .await;

    let error = soon("the failure", conversation.send("go"))
        .await
        .expect_err("the tool panicked");
    assert!(error.to_string().contains("the tool blew up"), "{error}");
    let reply = conversation.send("again").await.expect("a second turn");
    assert_eq!(reply.text, "still here");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_shutdown_answers_the_running_send_and_the_ones_in_line() {
    let server = MockServer::start(vec![Round::tool_call("call_1", "wait", json!({}))]).await;
    let ai = runtime_pointed_at(&server, "conversation-shutdown").await;
    let gate = Gate::default();
    let conversation = gated(&ai, &gate).await;

    let send = |content: &'static str| {
        let conversation = conversation.clone();
        tokio::spawn(async move { conversation.send(content).await })
    };
    let running = send("first");
    soon("the tool", gate.entered.notified()).await;
    let waiting = send("second");
    assert!(
        timeout(Duration::from_millis(50), conversation.sync())
            .await
            .is_err(),
        "the first turn is still running"
    );

    soon("the shutdown", ai.shutdown()).await.expect("shutdown");
    soon("stopping the tool", gate.dropped.notified()).await;
    for caller in [running, waiting] {
        let answer = soon("an answer", caller).await.expect("no panic");
        assert_eq!(answer, Err(ActonAIError::runtime_shutdown()));
    }
    assert_eq!(server.request_count(), 1);
}

/// A conversation moved to another provider sends its next message there,
/// with the history as it stands, and a turn sent before the move went to
/// the provider it had then.
#[tokio::test]
async fn a_conversation_moved_to_another_provider_sends_its_next_message_there() {
    let first = MockServer::start(vec![Round::text("from the first")]).await;
    let second = MockServer::start(vec![Round::text("from the second")]).await;
    let runtime = ActonAI::builder()
        .app_name("provider-moved")
        .provider_named(
            "small",
            ProviderConfig::openai_compatible(first.base_url(), "small-model"),
        )
        .provider_named(
            "large",
            ProviderConfig::openai_compatible(second.base_url(), "large-model"),
        )
        .default_provider("small")
        .launch()
        .await
        .expect("the runtime starts");
    let chat = runtime.conversation().build().await;

    let answer = chat.send("One").await.expect("answered");
    assert_eq!(answer.text, "from the first");

    // A name the runtime does not have changes nothing and says which it has.
    let refused = chat.set_provider("huge").await.expect_err("not a provider");
    assert!(refused.to_string().contains("large, small"), "{refused}");

    // Sent, not waited for: the next message is behind it in the mailbox.
    chat.set_provider("large").await.expect("a provider");
    let answer = chat.send("Two").await.expect("answered");
    assert_eq!(answer.text, "from the second");
    runtime.shutdown().await.expect("a clean shutdown");

    assert_eq!(first.requests().len(), 1);
    let moved = second.requests();
    assert_eq!(moved.len(), 1);
    assert_eq!(moved[0]["model"], "large-model");
    let said: Vec<&str> = moved[0]["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter_map(|message| message["content"].as_str())
        .collect();
    assert_eq!(
        said,
        ["One", "from the first", "Two"],
        "the history went along"
    );
}

/// What a model picker lists: every provider with its model, whether a
/// conversation sent to it leaves this machine, its window and the efforts
/// a request to it carries. The default comes first, then the rest by name,
/// and the names are the ones `set_provider` takes.
#[tokio::test]
async fn a_runtime_lists_its_providers_for_someone_choosing_one() {
    let server = MockServer::start(vec![Round::text("from the large one")]).await;
    let runtime = ActonAI::builder()
        .app_name("provider-list")
        .provider_named(
            "small",
            ProviderConfig::openai_compatible(server.base_url(), "small-model"),
        )
        .provider_named(
            "large",
            ProviderConfig::openai_compatible(server.base_url(), "large-model"),
        )
        .provider_named(
            "claude",
            ProviderConfig::anthropic("sk-ant-not-a-real-key").with_model("claude-opus-5-6"),
        )
        .default_provider("small")
        .launch()
        .await
        .expect("the runtime starts");

    let listed = runtime.providers();
    let names: Vec<&str> = listed.iter().map(|one| one.name.as_str()).collect();
    assert_eq!(names, ["small", "claude", "large"]);

    let small = &listed[0];
    assert!(small.is_default);
    assert_eq!(small.model, "small-model");
    assert_eq!(small.location, ProviderLocation::ThisMachine);
    assert_eq!(small.reasoning_efforts.len(), 7);
    assert!(small.context_window.is_some());

    let claude = &listed[1];
    assert!(!claude.is_default);
    assert_eq!(claude.location.hosted_host(), Some("api.anthropic.com"));
    // The model's own, not every level there is.
    let levels: Vec<&str> = claude
        .reasoning_efforts
        .iter()
        .map(|level| level.as_str())
        .collect();
    assert_eq!(levels, ["low", "medium", "high", "xhigh", "max"]);
    assert!(
        !format!("{listed:?}").contains("sk-ant-not-a-real-key"),
        "no key is in the list"
    );
    assert_eq!(runtime.provider_info("nobody"), None);

    // A listed name is one a conversation can be moved to.
    let chat = runtime.conversation().build().await;
    chat.set_provider(&listed[2].name)
        .await
        .expect("a provider");
    let answer = chat.send("Hello").await.expect("answered");
    assert_eq!(answer.text, "from the large one");
    runtime.shutdown().await.expect("a clean shutdown");
    assert_eq!(server.requests()[0]["model"], "large-model");
}
