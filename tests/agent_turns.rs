//! What an [`Agent`] promises whoever prompts it.
//!
//! Every prompt gets exactly one [`AgentAnswer`], whatever became of its turn,
//! and the agent keeps answering other messages while the turn runs.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{runtime_pointed_at, tool_named, MockServer, Round};
use serde_json::{json, Value};
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Notify;
use tokio::task::JoinHandle;
use tokio::time::timeout;

/// The longest any wait here may take. Nothing waits this long unless it
/// is stuck: a loaded CI runner has taken more than five seconds to print
/// the backtrace of a tool's panic, so the limit leaves room for that.
const PATIENCE: Duration = Duration::from_secs(30);

/// A tool that says when it starts and when it is let go of, and never
/// returns.
#[derive(Clone, Default)]
struct Hang {
    entered: Arc<Notify>,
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

/// A runtime with three tools: `echo`, `hang`, and `secret`, which no agent
/// here is given.
async fn runtime_with_tools(server: &MockServer, hang: &Hang) -> ActonAI {
    let hang = hang.clone();
    ActonAI::builder()
        .app_name("agent-turns")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .with_tool(definition("echo"), |_args| async { Ok(json!("echoed")) })
        .with_tool(definition("secret"), |_args| async {
            panic!("no agent was given this tool")
        })
        .with_tool(definition("hang"), move |_args| {
            let hang = hang.clone();
            async move {
                let _held = NotifyOnDrop(hang.dropped);
                hang.entered.notify_one();
                std::future::pending().await
            }
        })
        .launch()
        .await
        .expect("launching the runtime must succeed")
}

async fn agent(ai: &ActonAI, tools: &[&str]) -> ActorHandle {
    let config = AgentConfig::new("Be helpful.").with_tools(tools);
    Agent::create(ai, config)
        .expect("the runtime has these tools")
        .start()
        .await
}

async fn soon<T>(what: &str, future: impl Future<Output = T>) -> T {
    timeout(PATIENCE, future)
        .await
        .unwrap_or_else(|_| panic!("{what} took too long"))
}

async fn ask(agent: &ActorHandle, content: &str) -> AgentAnswer {
    agent
        .ask_with_timeout(UserPrompt::new(content), PATIENCE)
        .await
        .expect("every prompt is answered")
}

fn ask_in_background(agent: &ActorHandle, prompt: UserPrompt) -> JoinHandle<AgentAnswer> {
    let agent = agent.clone();
    tokio::spawn(async move {
        agent
            .ask_with_timeout(prompt, PATIENCE)
            .await
            .expect("every prompt is answered")
    })
}

async fn wait_for_state(agent: &ActorHandle, state: AgentState) {
    let reached = async {
        loop {
            let status = agent.ask(GetStatus).await.expect("the agent answers");
            if status.state == state.to_string() {
                return;
            }
            tokio::task::yield_now().await;
        }
    };
    soon("the agent's state", reached).await;
}

fn error_of(answer: AgentAnswer) -> AgentErrorKind {
    answer.result.expect_err("there is no answer").kind
}

/// What the model was sent in `request`, as `role: content`.
fn transcript(request: &Value) -> Vec<String> {
    let text = |message: &Value, key: &str| message[key].as_str().unwrap_or_default().to_string();
    request["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .map(|message| format!("{}: {}", text(message, "role"), text(message, "content")))
        .collect()
}

#[tokio::test]
async fn an_agent_answers_and_remembers() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "echo", json!({})),
        Round::text("first answer"),
        Round::text("second answer"),
    ])
    .await;
    let ai = runtime_with_tools(&server, &Hang::default()).await;
    let agent = agent(&ai, &["echo"]).await;

    let prompt = UserPrompt::new("first");
    let correlation_id = prompt.correlation_id.clone();
    let answer = soon("the answer", ask_in_background(&agent, prompt)).await;
    let answer = answer.expect("no panic");
    assert_eq!(answer.correlation_id, correlation_id);
    let response = answer.result.expect("an answer");
    assert_eq!(response.text, "first answer");
    assert_eq!(response.tool_calls.len(), 1);

    ask(&agent, "second").await.result.expect("an answer");
    assert_eq!(
        transcript(&server.requests()[2]),
        [
            "system: Be helpful.",
            "user: first",
            "assistant: first answer",
            "user: second"
        ]
    );
    let status = agent.ask(GetStatus).await.expect("a status");
    assert_eq!(
        (status.state.as_str(), status.conversation_length),
        ("idle", 4)
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_tool_the_model_made_up_does_not_leave_the_agent_hanging() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "imaginary", json!({})),
        Round::text("never mind"),
    ])
    .await;
    let ai = runtime_with_tools(&server, &Hang::default()).await;
    let agent = agent(&ai, &["echo"]).await;

    let response = ask(&agent, "go").await.result.expect("an answer");
    assert_eq!(response.text, "never mind");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn an_agent_can_neither_see_nor_use_tools_it_was_not_given() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "secret", json!({})),
        Round::text("I could not"),
    ])
    .await;
    let ai = runtime_with_tools(&server, &Hang::default()).await;
    let agent = agent(&ai, &["echo"]).await;

    // `secret` panics if it runs, which would fail the prompt.
    let response = ask(&agent, "go").await.result.expect("an answer");
    assert_eq!(response.text, "I could not");
    let requests = server.requests();
    assert!(tool_named(&requests[0], "echo").is_some());
    assert!(tool_named(&requests[0], "secret").is_none());
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn an_agent_cannot_be_given_a_tool_the_runtime_does_not_have() {
    let server = MockServer::start(vec![]).await;
    let ai = runtime_with_tools(&server, &Hang::default()).await;

    let config = AgentConfig::new("Be helpful.").with_tools(&["echo", "bash"]);
    let error = Agent::create(&ai, config).expect_err("the runtime has no bash");

    let message = error.to_string();
    assert!(message.contains("'bash'"), "{message}");
    assert!(message.contains("echo, hang, secret"), "{message}");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn built_in_tools_an_app_registers_by_hand_can_still_be_given_to_an_agent() {
    let server = MockServer::start(vec![Round::text("done")]).await;
    let ai = ActonAI::builder()
        .app_name("agent-manual-builtins")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .with_builtins()
        .manual_builtins()
        .launch()
        .await
        .expect("launching the runtime must succeed");
    let agent = agent(&ai, &["calculate"]).await;

    ask(&agent, "go").await.result.expect("an answer");
    let request = &server.requests()[0];
    assert!(tool_named(request, "calculate").is_some());
    assert!(tool_named(request, "bash").is_none());
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_busy_agent_refuses_a_prompt_and_can_be_cancelled() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "hang", json!({})),
        Round::text("ready again"),
    ])
    .await;
    let hang = Hang::default();
    let ai = runtime_with_tools(&server, &hang).await;
    let agent = agent(&ai, &["hang"]).await;

    let prompt = UserPrompt::new("first");
    let correlation_id = prompt.correlation_id.clone();
    let first = ask_in_background(&agent, prompt);
    soon("the tool", hang.entered.notified()).await;
    wait_for_state(&agent, AgentState::Executing).await;

    let refused = error_of(ask(&agent, "second").await);
    assert!(
        matches!(&refused, AgentErrorKind::InvalidState { current, .. } if current == "executing"),
        "{refused:?}"
    );

    // Somebody else's prompt is not this agent's to cancel.
    let correlation_ids = [CorrelationId::new(), correlation_id];
    for correlation_id in correlation_ids {
        assert!(!first.is_finished());
        agent.send(CancelPrompt { correlation_id }).await;
    }
    let first = soon("the cancelled prompt", first).await.expect("no panic");
    assert_eq!(error_of(first), AgentErrorKind::Cancelled);
    soon("stopping the tool", hang.dropped.notified()).await;

    let response = ask(&agent, "third").await.result.expect("an answer");
    assert_eq!(response.text, "ready again");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn stopping_an_agent_answers_its_prompt_and_stops_its_tool() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "hang", json!({})),
        Round::text("unharmed"),
    ])
    .await;
    let hang = Hang::default();
    let ai = runtime_with_tools(&server, &hang).await;
    let (stopped, other) = (agent(&ai, &["hang"]).await, agent(&ai, &[]).await);

    let prompt = ask_in_background(&stopped, UserPrompt::new("go"));
    soon("the tool", hang.entered.notified()).await;
    soon("the stop", stopped.stop()).await.expect("stopped");

    let answer = soon("an answer", prompt).await.expect("no panic");
    assert_eq!(error_of(answer), AgentErrorKind::Stopping);
    soon("stopping the tool", hang.dropped.notified()).await;
    let response = ask(&other, "still there?").await.result;
    assert_eq!(response.expect("an answer").text, "unharmed");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_failed_turn_says_why_and_the_agent_carries_on() {
    let server =
        MockServer::start(vec![Round::server_error(), Round::text("better this time")]).await;
    let ai = runtime_pointed_at(&server, "agent-failure").await;
    let agent = agent(&ai, &[]).await;

    let failure = error_of(ask(&agent, "first").await);
    assert!(
        matches!(failure, AgentErrorKind::TurnFailed { .. }),
        "{failure:?}"
    );
    let response = ask(&agent, "second").await.result.expect("an answer");
    assert_eq!(response.text, "better this time");
    assert_eq!(server.request_count(), 2);
    ai.shutdown().await.expect("shutdown");
}

/// An actor that prompts an agent and handles the answer as a message.
#[acton_actor]
struct Coordinator {
    agent: Option<ActorHandle>,
}

#[acton_message]
struct Delegate;

#[tokio::test]
async fn another_actor_hears_the_answer_as_a_message() {
    let server = MockServer::start(vec![Round::text("for the coordinator")]).await;
    let ai = runtime_pointed_at(&server, "agent-coordinator").await;
    let worker = agent(&ai, &[]).await;
    let (answers, mut heard) = tokio::sync::mpsc::unbounded_channel();

    let mut coordinator = ai.runtime().clone().new_actor::<Coordinator>();
    coordinator.model.agent = Some(worker);
    coordinator.mutate_on::<Delegate>(|actor, ctx| {
        let agent = actor.model.agent.as_ref().expect("wired above");
        let request = ctx.new_envelope(&agent.reply_address());
        Reply::pending(async move { request.send(UserPrompt::new("go")).await })
    });
    coordinator.mutate_on_sync::<AgentAnswer>(move |_actor, ctx| {
        let _ = answers.send(ctx.message().clone());
    });
    coordinator.start().await.send(Delegate).await;

    let answer = soon("the answer", heard.recv()).await.expect("an answer");
    assert_eq!(answer.result.expect("no error").text, "for the coordinator");
    ai.shutdown().await.expect("shutdown");
}
