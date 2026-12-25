//! One agent calling another as a tool.
//!
//! Every test drives the real stack against a scripted model: the caller's
//! turn, the tool call that carries the task, the called agent, and its turn.
//! The server hands out rounds in the order the requests arrive, so a script
//! reads top to bottom as the conversation between the agents went.

mod mock_llm;

use acton_ai::audit::{AuditEntry, AuditEntryKind};
use acton_ai::prelude::*;
use mock_llm::{provider_toml, runtime_pointed_at, tool_named, MockServer, Round};
use serde_json::{json, Value};
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, Notify, Semaphore};
use tokio::time::timeout;

const PATIENCE: Duration = Duration::from_secs(15);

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
    ToolDefinition::new(
        name,
        "For this test",
        json!({"type": "object", "properties": {}}),
    )
}

/// A builder for a runtime with two tools: `echo`, and `hang`, which never
/// returns.
fn builder(server: &MockServer, hang: &Hang) -> ActonAIBuilder {
    let hang = hang.clone();
    ActonAI::builder()
        .app_name("delegation")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .with_tool(definition("echo"), |_args| async { Ok(json!("echoed")) })
        .with_tool(definition("hang"), move |_args| {
            let hang = hang.clone();
            async move {
                let _held = NotifyOnDrop(hang.dropped);
                hang.entered.notify_one();
                std::future::pending().await
            }
        })
}

async fn runtime(server: &MockServer) -> ActonAI {
    launch(builder(server, &Hang::default())).await
}

async fn launch(builder: ActonAIBuilder) -> ActonAI {
    builder
        .launch()
        .await
        .expect("launching the runtime must succeed")
}

/// Starts an agent called `name` with these tools and delegates.
async fn agent(ai: &ActonAI, name: &str, tools: &[&str], delegates: Vec<Delegate>) -> ActorHandle {
    let mut config = AgentConfig::new(format!("You are the {name}."))
        .with_name(name)
        .with_tools(tools);
    for delegate in delegates {
        config = config.with_delegate(delegate);
    }
    Agent::create(ai, config)
        .expect("the agent's tools and delegates are in order")
        .start()
        .await
}

fn delegate(name: &str, agent: &ActorHandle) -> Delegate {
    Delegate::new(name, format!("Ask the {name}."), agent)
}

fn task(id: &str, agent: &str, task: &str) -> Round {
    Round::tool_call(id, agent, json!({ "task": task }))
}

async fn soon<T>(what: &str, future: impl Future<Output = T>) -> T {
    timeout(PATIENCE, future)
        .await
        .unwrap_or_else(|_| panic!("{what} took too long"))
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

/// The last tool result the model was sent in `request`.
fn last_tool_result(request: &Value) -> String {
    request["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .rfind(|message| message["role"] == "tool")
        .and_then(|message| message["content"].as_str())
        .expect("a tool result")
        .to_string()
}

// =============================================================================
// A task runs
// =============================================================================

#[tokio::test]
async fn a_delegated_task_runs_on_the_agent_and_its_answer_is_the_tool_result() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "How many moons has Mars?"),
        Round::tool_call("call_2", "echo", json!({})),
        Round::text("Mars has two moons."),
        Round::text("Two."),
    ])
    .await;
    let ai = runtime(&server).await;
    let researcher = agent(&ai, "researcher", &["echo"], vec![]).await;

    let response = ai
        .prompt("Moons of Mars?")
        .with_delegate(delegate("researcher", &researcher))
        .collect()
        .await
        .expect("an answer");

    assert_eq!(response.text, "Two.");
    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(response.tool_calls[0].name, "researcher");
    assert_eq!(
        response.tool_calls[0].result,
        Ok(json!({"answer": "Mars has two moons.", "truncated": false}))
    );

    let requests = server.requests();
    // The caller is offered the agent as a tool that takes a task.
    let offered = tool_named(&requests[0], "researcher").expect("the agent is offered");
    assert_eq!(
        offered["function"]["parameters"]["required"],
        json!(["task"])
    );
    // The agent sees its own prompt, the task, its own tools, and nothing of
    // the caller's conversation.
    assert_eq!(
        transcript(&requests[1]),
        [
            "system: You are the researcher.",
            "user: How many moons has Mars?"
        ]
    );
    assert!(tool_named(&requests[1], "echo").is_some());
    assert!(tool_named(&requests[1], "researcher").is_none());
    assert_eq!(
        serde_json::from_str::<Value>(&last_tool_result(&requests[3])).expect("JSON"),
        json!({"answer": "Mars has two moons.", "truncated": false})
    );
    assert_eq!(server.request_count(), 4);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn every_task_starts_from_a_clean_context() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "first task"),
        Round::text("first answer"),
        task("call_2", "researcher", "second task"),
        Round::text("second answer"),
        Round::text("done"),
    ])
    .await;
    let ai = runtime(&server).await;
    let researcher = agent(&ai, "researcher", &[], vec![]).await;

    let lead = agent(&ai, "lead", &[], vec![delegate("researcher", &researcher)]).await;
    let answer = lead
        .ask_with_timeout(UserPrompt::new("go"), PATIENCE)
        .await
        .expect("an answer");
    assert_eq!(answer.result.expect("a response").text, "done");

    assert_eq!(
        transcript(&server.requests()[3]),
        ["system: You are the researcher.", "user: second task"]
    );
    // Running tasks leaves the agent's own conversation alone.
    let status = researcher.ask(GetStatus).await.expect("a status");
    assert_eq!(
        (status.state.as_str(), status.conversation_length),
        ("idle", 0)
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn an_answer_cut_off_by_the_token_limit_says_so() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "write a lot"),
        Round::text("It began").with_finish_reason("length"),
        Round::text("noted"),
    ])
    .await;
    let ai = runtime(&server).await;
    let researcher = agent(&ai, "researcher", &[], vec![]).await;

    let response = ai
        .prompt("go")
        .with_delegate(delegate("researcher", &researcher))
        .collect()
        .await
        .expect("an answer");

    assert_eq!(
        response.tool_calls[0].result,
        Ok(json!({"answer": "It began", "truncated": true}))
    );
    ai.shutdown().await.expect("shutdown");
}

// =============================================================================
// A task fails
// =============================================================================

#[tokio::test]
async fn a_task_that_fails_is_a_tool_error_the_caller_can_carry_on_from() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "look it up"),
        Round::server_error(),
        Round::text("I could not find out."),
    ])
    .await;
    let ai = runtime(&server).await;
    let researcher = agent(&ai, "researcher", &[], vec![]).await;

    let response = ai
        .prompt("go")
        .with_delegate(delegate("researcher", &researcher))
        .collect()
        .await
        .expect("the caller's turn goes on");

    assert_eq!(response.text, "I could not find out.");
    let error = response.tool_calls[0]
        .result
        .clone()
        .expect_err("it failed");
    assert!(error.contains("researcher"), "error = {error}");
    assert!(last_tool_result(&server.requests()[2]).starts_with("Error: "));
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_call_without_a_task_is_refused_before_it_reaches_the_agent() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "researcher", json!({"question": "?"})),
        Round::text("oops"),
    ])
    .await;
    let ai = runtime(&server).await;
    let researcher = agent(&ai, "researcher", &[], vec![]).await;

    let response = ai
        .prompt("go")
        .with_delegate(delegate("researcher", &researcher))
        .collect()
        .await
        .expect("an answer");

    let error = response.tool_calls[0].result.clone().expect_err("no task");
    assert!(error.contains("`task`"), "error = {error}");
    assert_eq!(server.request_count(), 2);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn an_agent_that_has_stopped_is_a_tool_error() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "anything"),
        Round::text("nobody there"),
    ])
    .await;
    let ai = runtime(&server).await;
    let researcher = agent(&ai, "researcher", &[], vec![]).await;
    researcher.stop().await.expect("the agent stops");

    let response = ai
        .prompt("go")
        .with_delegate(delegate("researcher", &researcher))
        .collect()
        .await
        .expect("an answer");

    let error = response.tool_calls[0]
        .result
        .clone()
        .expect_err("nobody ran it");
    assert!(error.contains("not running"), "error = {error}");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn an_agent_stopping_mid_task_answers_the_call_and_stops_its_tool() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "wait"),
        Round::tool_call("call_2", "hang", json!({})),
        Round::text("it went away"),
    ])
    .await;
    let hang = Hang::default();
    let ai = launch(builder(&server, &hang)).await;
    let researcher = agent(&ai, "researcher", &["hang"], vec![]).await;

    let prompt = ai
        .prompt("go")
        .with_delegate(delegate("researcher", &researcher));
    let waiting = tokio::spawn(prompt.collect());
    soon("the tool starting", hang.entered.notified()).await;
    researcher.stop().await.expect("the agent stops");

    soon("the tool being let go", hang.dropped.notified()).await;
    let response = soon("the answer", waiting)
        .await
        .expect("no panic")
        .expect("an answer");
    let error = response.tool_calls[0]
        .result
        .clone()
        .expect_err("it stopped");
    assert!(error.contains("stopped"), "error = {error}");
    ai.shutdown().await.expect("shutdown");
}

// =============================================================================
// Time and cancellation
// =============================================================================

#[tokio::test]
async fn a_task_that_runs_out_of_time_stops_the_agents_tool_and_tells_the_caller() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "take forever"),
        Round::tool_call("call_2", "hang", json!({})),
        Round::text("it took too long"),
    ])
    .await;
    let hang = Hang::default();
    let ai = launch(builder(&server, &hang)).await;
    let researcher = agent(&ai, "researcher", &["hang"], vec![]).await;
    let limited = delegate("researcher", &researcher).timeout(Duration::from_secs(1));

    let response = soon(
        "the answer",
        ai.prompt("go").with_delegate(limited).collect(),
    )
    .await
    .expect("an answer");

    let error = response.tool_calls[0].result.clone().expect_err("too slow");
    assert!(error.contains("timed out"), "error = {error}");
    soon("the tool being let go", hang.dropped.notified()).await;
    assert_eq!(response.text, "it took too long");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn an_agents_limit_replaces_the_callers_tool_timeout() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "think"),
        Round::tool_call("call_2", "slow", json!({})),
        Round::text("thought"),
        Round::text("done"),
    ])
    .await;
    let ai = launch(builder(&server, &Hang::default()).with_tool(
        definition("slow"),
        |_args| async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            Ok(json!("slept"))
        },
    ))
    .await;
    let researcher = agent(&ai, "researcher", &["slow"], vec![]).await;

    // The caller's limit is for one operation. The task is a whole turn, and
    // the agent's own limit, ten minutes unless set, is what it gets.
    let response = ai
        .prompt("go")
        .tool_timeout(Duration::from_millis(50))
        .with_delegate(delegate("researcher", &researcher))
        .collect()
        .await
        .expect("an answer");

    assert!(response.tool_calls[0].result.is_ok());
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn time_spent_waiting_on_an_approval_is_not_the_tasks() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "ask first"),
        Round::tool_call("call_2", "echo", json!({})),
        Round::text("approved and done"),
        Round::text("done"),
    ])
    .await;
    let ai = launch(builder(&server, &Hang::default()).on_tool_approval(
        |invocation: ToolInvocation| async move {
            // Longer than the task is given. Only the agent's tool waits.
            if invocation.tool_name == "echo" {
                tokio::time::sleep(Duration::from_millis(2500)).await;
            }
            ApprovalDecision::Approve
        },
    ))
    .await;
    let researcher = agent(&ai, "researcher", &["echo"], vec![]).await;
    let limited = delegate("researcher", &researcher).timeout(Duration::from_millis(1500));

    let response = ai
        .prompt("go")
        .with_delegate(limited)
        .collect()
        .await
        .expect("an answer");

    assert_eq!(
        response.tool_calls[0].result,
        Ok(json!({"answer": "approved and done", "truncated": false}))
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_caller_that_stops_waiting_stops_everything_below_it() {
    let server = MockServer::start(vec![
        task("call_1", "lead", "pass it on"),
        task("call_2", "researcher", "wait"),
        Round::tool_call("call_3", "hang", json!({})),
    ])
    .await;
    let hang = Hang::default();
    let ai = launch(builder(&server, &hang)).await;
    let researcher = agent(&ai, "researcher", &["hang"], vec![]).await;
    let lead = agent(&ai, "lead", &[], vec![delegate("researcher", &researcher)]).await;

    let prompt = ai.prompt("go").with_delegate(delegate("lead", &lead));
    let waiting = tokio::spawn(prompt.collect());
    soon("the tool starting", hang.entered.notified()).await;
    waiting.abort();

    // Two agents down, the tool is let go of.
    soon("the tool being let go", hang.dropped.notified()).await;
    assert_eq!(server.request_count(), 3);
    ai.shutdown().await.expect("shutdown");
}

// =============================================================================
// Approval and the tool policy
// =============================================================================

#[tokio::test]
async fn the_approval_hook_covers_the_agents_tools_and_is_told_who_asks() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "use your tool"),
        Round::tool_call("call_2", "echo", json!({})),
        Round::text("I was not allowed"),
        Round::text("done"),
    ])
    .await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let hook_seen = Arc::clone(&seen);
    let ai = launch(builder(&server, &Hang::default()).on_tool_approval(
        move |invocation: ToolInvocation| {
            let seen = Arc::clone(&hook_seen);
            async move {
                let refuse = invocation.tool_name == "echo";
                seen.lock().expect("no panic").push(invocation);
                if refuse {
                    ApprovalDecision::deny("not today")
                } else {
                    ApprovalDecision::Approve
                }
            }
        },
    ))
    .await;
    let researcher = agent(&ai, "researcher", &["echo"], vec![]).await;

    let response = ai
        .prompt("go")
        .with_delegate(delegate("researcher", &researcher))
        .collect()
        .await
        .expect("an answer");

    let seen = seen.lock().expect("no panic").clone();
    assert_eq!(seen.len(), 2);
    // The delegation itself is a tool call like any other.
    assert_eq!(seen[0].tool_name, "researcher");
    assert_eq!((&seen[0].agent, &seen[0].delegated_by), (&None, &None));
    assert_eq!(seen[0].turn_id, response.turn_id);
    // The agent's call names the agent and the turn that delegated to it.
    assert_eq!(seen[1].tool_name, "echo");
    assert_eq!(seen[1].agent.as_deref(), Some("researcher"));
    assert_eq!(seen[1].delegated_by.as_ref(), Some(&response.turn_id));
    assert!(last_tool_result(&server.requests()[2]).contains("not today"));
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_per_turn_cap_counts_the_caller_and_the_agent_together() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "echo", json!({})),
        task("call_2", "researcher", "echo twice"),
        Round::tool_call("call_3", "echo", json!({})),
        Round::tool_call("call_4", "echo", json!({})),
        Round::text("one of two"),
        Round::tool_call("call_5", "echo", json!({})),
        Round::text("done"),
    ])
    .await;
    let policy = ToolPolicy::new().cap_per_turn("echo", 2);
    let ai = launch(builder(&server, &Hang::default()).tool_policy(policy)).await;
    let researcher = agent(&ai, "researcher", &["echo"], vec![]).await;

    let response = ai
        .prompt("go")
        .with_delegate(delegate("researcher", &researcher))
        .collect()
        .await
        .expect("an answer");

    let requests = server.requests();
    // The caller used one, so the agent's first is the second and last.
    assert!(last_tool_result(&requests[3]).contains("echoed"));
    assert!(last_tool_result(&requests[4]).contains("was not executed"));
    // Back in the caller, the agent's call has used up the cap.
    assert!(last_tool_result(&requests[6]).contains("was not executed"));
    assert!(response.tool_calls[2].result.is_err());
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn an_agent_may_have_tools_its_caller_was_not_given() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "echo"),
        Round::tool_call("call_2", "echo", json!({})),
        Round::text("echoed it"),
        Round::text("done"),
    ])
    .await;
    let ai = runtime(&server).await;
    let researcher = agent(&ai, "researcher", &["echo"], vec![]).await;
    let lead = agent(&ai, "lead", &[], vec![delegate("researcher", &researcher)]).await;

    let answer = lead
        .ask_with_timeout(UserPrompt::new("go"), PATIENCE)
        .await
        .expect("an answer");
    answer.result.expect("a response");

    let requests = server.requests();
    assert!(tool_named(&requests[0], "echo").is_none());
    assert!(last_tool_result(&requests[2]).contains("echoed"));
    ai.shutdown().await.expect("shutdown");
}

// =============================================================================
// Spending
// =============================================================================

#[tokio::test]
async fn a_budget_that_runs_out_stops_the_agent_before_it_spends() {
    // The caller's first request spends $3.00 against a $2.00 cap. The
    // agent's request is the next one, and it is the one refused.
    let server = MockServer::start(vec![
        task("call_1", "researcher", "spend").with_usage(1_000_000, 0),
        Round::text("never sent"),
    ])
    .await;
    let toml = format!(
        "{}[providers.claude.pricing]\ninput_per_mtok = 3.0\noutput_per_mtok = 15.0\n\
         [budget]\ntotal_usd = 2.00\n",
        provider_toml("claude", &server, "sonnet-mock")
    );
    let config = acton_ai::config::from_str(&toml).expect("the config must parse");
    let ai = launch(
        ActonAI::builder()
            .app_name("delegation-budget")
            .apply_config(config)
            .expect("the config must apply"),
    )
    .await;
    let researcher = agent(&ai, "researcher", &[], vec![]).await;

    let error = ai
        .prompt("go")
        .with_delegate(delegate("researcher", &researcher))
        .collect()
        .await
        .expect_err("the cap is spent");

    assert!(error.is_budget_exceeded(), "error = {error}");
    assert_eq!(server.request_count(), 1);
    ai.shutdown().await.expect("shutdown");
}

// =============================================================================
// Agents that call each other
// =============================================================================

#[tokio::test]
async fn agents_that_call_each_other_stop_at_the_depth_limit() {
    let server = MockServer::start(vec![
        task("call_1", "writer", "draft"),        // the caller
        task("call_2", "critic", "review"),       // writer, one deep
        task("call_3", "writer", "redraft"),      // critic, two deep
        task("call_4", "critic", "review again"), // writer, three deep: refused
        Round::text("third"),
        Round::text("second"),
        Round::text("first"),
        Round::text("done"),
    ])
    .await;
    let ai = runtime(&server).await;
    let critic = agent(&ai, "critic", &[], vec![]).await;
    let writer = agent(&ai, "writer", &[], vec![delegate("critic", &critic)]).await;
    // Neither existed when the other was configured.
    let added = critic
        .ask(AddDelegate::new(delegate("writer", &writer)))
        .await
        .expect("the agent answers");
    added.result.expect("the name is free");

    let response = ai
        .prompt("go")
        .with_delegate(delegate("writer", &writer))
        .collect()
        .await
        .expect("an answer");

    assert_eq!(response.text, "done");
    let requests = server.requests();
    let refusal = last_tool_result(&requests[4]);
    assert!(refusal.contains("4 agents deep"), "refusal = {refusal}");
    assert_eq!(server.request_count(), 8);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_delegate_cannot_take_the_name_of_a_tool_or_of_another_delegate() {
    let server = MockServer::start(vec![]).await;
    let ai = runtime_pointed_at(&server, "delegation-names").await;
    let researcher = agent(&ai, "researcher", &[], vec![]).await;

    let clash = AgentConfig::new("Be helpful.")
        .with_delegate(delegate("researcher", &researcher))
        .with_delegate(delegate("researcher", &researcher));
    let error = Agent::create(&ai, clash).expect_err("the name is taken");
    assert!(
        error.to_string().contains("'researcher'"),
        "error = {error}"
    );

    let lead = agent(&ai, "lead", &[], vec![delegate("researcher", &researcher)]).await;
    let added = lead
        .ask(AddDelegate::new(delegate("researcher", &researcher)))
        .await
        .expect("the agent answers");
    assert!(added.result.is_err());
    ai.shutdown().await.expect("shutdown");
}

// =============================================================================
// Pausing
// =============================================================================

#[tokio::test]
async fn a_turn_that_is_already_running_may_still_delegate_while_paused() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "pause", json!({})),
        task("call_2", "researcher", "carry on"),
        Round::text("carried on"),
        Round::text("done"),
    ])
    .await;
    let ai = runtime(&server).await;
    let researcher = agent(&ai, "researcher", &[], vec![]).await;

    let pausing = ai.clone();
    let response = ai
        .prompt("go")
        .with_tool(definition("pause"), move |_args| {
            let state = pausing.pause();
            async move { Ok(json!(state.as_str())) }
        })
        .with_delegate(delegate("researcher", &researcher))
        .collect()
        .await
        .expect("the running turn finishes");

    assert_eq!(response.text, "done");
    assert!(response.tool_calls[1].result.is_ok());
    // A new turn is still refused.
    let refused = ai.prompt("another").collect().await.expect_err("paused");
    assert!(refused.to_string().contains("paused"), "error = {refused}");
    ai.resume();
    ai.shutdown().await.expect("shutdown");
}

// =============================================================================
// The audit trail and the run record
// =============================================================================

#[tokio::test]
async fn the_audit_trail_shows_whose_work_each_entry_was_and_still_verifies() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "look"),
        Round::tool_call("call_2", "echo", json!({})),
        Round::text("found"),
        Round::text("done"),
    ])
    .await;
    let dir = tempfile::tempdir().expect("a temporary directory");
    let path = dir.path().join("audit.jsonl");
    let ai = launch(builder(&server, &Hang::default()).audit_to(&path)).await;
    let researcher = agent(&ai, "researcher", &["echo"], vec![]).await;

    let response = ai
        .prompt("go")
        .with_delegate(delegate("researcher", &researcher))
        .collect()
        .await
        .expect("an answer");
    // The head is an ask on the audit actor, so every entry is written first.
    let head = ai.audit_head().await.expect("a head");
    ai.shutdown().await.expect("shutdown");

    let contents = std::fs::read_to_string(&path).expect("the trail");
    let entries = acton_ai::audit::parse_entries(&contents).expect("the trail parses");
    let verified = acton_ai::audit::verify_chain(&entries).expect("the chain verifies");
    assert_eq!(verified.sequence, head.sequence);

    let whose = |entry: &AuditEntry| {
        (
            entry.kind(),
            entry.tool_name.clone().unwrap_or_default(),
            entry.agent.clone(),
            entry.delegated_by.clone(),
        )
    };
    let lead = response.turn_id.clone();
    let agent = Some("researcher".to_string());
    assert_eq!(
        entries.iter().map(whose).collect::<Vec<_>>(),
        [
            // In the order the work finished: the agent's tool, the agent's
            // turn, the call that delegated it, the caller's turn.
            (
                AuditEntryKind::Invocation,
                "echo".to_string(),
                agent.clone(),
                Some(lead.clone())
            ),
            (
                AuditEntryKind::Turn,
                String::new(),
                agent,
                Some(lead.clone())
            ),
            (
                AuditEntryKind::Invocation,
                "researcher".to_string(),
                None,
                None
            ),
            (AuditEntryKind::Turn, String::new(), None, None),
        ]
    );
    assert_eq!(entries[3].turn_id, lead);
    // Entries that are nobody's delegated work are written as they always
    // were.
    let callers_own: Value =
        serde_json::from_str(contents.lines().nth(2).expect("a line")).expect("JSON");
    assert!(callers_own.get("agent").is_none());
    assert!(callers_own.get("delegated_by").is_none());
}

#[tokio::test]
async fn a_run_record_holds_the_delegated_work_and_links_it_to_the_caller() {
    let server = MockServer::start(vec![
        task("call_1", "researcher", "look"),
        Round::tool_call("call_2", "echo", json!({})),
        Round::text("found"),
        Round::text("done"),
    ])
    .await;
    let ai = runtime(&server).await;
    let researcher = agent(&ai, "researcher", &["echo"], vec![]).await;

    let recorder = ai.record_run().await;
    let response = ai
        .prompt("go")
        .with_delegate(delegate("researcher", &researcher))
        .record(&recorder)
        .collect()
        .await
        .expect("an answer");
    let record = recorder.snapshot().await.expect("the recorder is running");

    let lead = response.turn_id.to_string();
    let whose: Vec<_> = record
        .rounds
        .iter()
        .map(|round| (round.agent.as_deref(), round.delegated_by.as_deref()))
        .collect();
    assert_eq!(
        whose,
        [
            (None, None),
            (Some("researcher"), Some(lead.as_str())),
            (Some("researcher"), Some(lead.as_str())),
            (None, None),
        ]
    );
    assert_eq!(record.rounds[0].turn_id, lead);
    assert_ne!(record.rounds[1].turn_id, lead);

    // The run's answer and conversation are the caller's own.
    assert_eq!(record.final_text(), "done");
    assert_eq!(record.messages.first().expect("a message").content, "go");
    assert_eq!(record.messages.last().expect("a message").content, "done");
    // Each turn's requests rebuild from its own rounds.
    let callers_second = record.request_messages(3).expect("the round");
    assert_eq!(callers_second.len(), 3);
    assert_eq!(callers_second[0].content, "go");
    let agents_second = record.request_messages(2).expect("the round");
    assert_eq!(agents_second[1].content, "look");

    let calls: Vec<_> = record
        .tool_calls
        .iter()
        .map(|call| (call.name.as_str(), call.agent.as_deref(), call.round))
        .collect();
    assert_eq!(
        calls,
        [
            ("echo", Some("researcher"), Some(1)),
            ("researcher", None, Some(0))
        ]
    );
    assert_eq!(
        record.tool_calls[0].delegated_by.as_deref(),
        Some(lead.as_str())
    );
    ai.shutdown().await.expect("shutdown");
}

// =============================================================================
// Tasks sent as messages
#[tokio::test]
async fn a_refused_call_gives_its_place_back_before_the_next_call_claims_one() {
    // A race, so it is run many times: the refused call's place has to be
    // back before the turn, hearing the call is over, starts the next.
    for attempt in 0..150 {
        let server = MockServer::start(vec![
            Round::tool_call("call_1", "echo", json!({"n": 1})).with_tool_call(
                "call_2",
                "echo",
                json!({"n": 2}),
            ),
            Round::text("done"),
        ])
        .await;
        let policy = ToolPolicy::new().cap_per_turn("echo", 1);
        let ai = launch(
            builder(&server, &Hang::default())
                .tool_policy(policy)
                .on_tool_approval(|invocation: ToolInvocation| async move {
                    if invocation.arguments["n"] == 1 {
                        ApprovalDecision::deny("not the first")
                    } else {
                        ApprovalDecision::Approve
                    }
                }),
        )
        .await;

        let response = ai.prompt("go").collect().await.expect("an answer");

        assert!(response.tool_calls[0].result.is_err());
        assert_eq!(
            response.tool_calls[1].result,
            Ok(json!("echoed")),
            "attempt {attempt}: the cap of one was still free"
        );
        ai.shutdown().await.expect("shutdown");
    }
}

#[tokio::test]
async fn agents_working_side_by_side_share_one_cap() {
    // Each agent asks for `count` twice. The first of each is held until
    // both agents have asked, so the two turns overlap.
    let twice =
        || Round::tool_call("a", "count", json!({})).with_tool_call("b", "count", json!({}));
    let server = MockServer::start(vec![
        task("call_1", "first", "count twice").with_tool_call(
            "call_2",
            "second",
            json!({ "task": "count twice" }),
        ),
        twice(),
        twice(),
        Round::text("counted"),
        Round::text("counted"),
        Round::text("done"),
    ])
    .await;
    let ran = Arc::new(AtomicUsize::new(0));
    let gate = Arc::new(Semaphore::new(0));
    let (counting, held) = (Arc::clone(&ran), Arc::clone(&gate));
    let policy = ToolPolicy::new().cap_per_turn("count", 2);
    let ai = launch(
        builder(&server, &Hang::default())
            .with_tool(definition("count"), move |_args| {
                let (ran, gate) = (Arc::clone(&counting), Arc::clone(&held));
                async move {
                    ran.fetch_add(1, Ordering::SeqCst);
                    let _open = gate.acquire().await;
                    Ok(json!("counted"))
                }
            })
            .tool_policy(policy),
    )
    .await;
    let first = agent(&ai, "first", &["count"], vec![]).await;
    let second = agent(&ai, "second", &["count"], vec![]).await;

    let prompt = ai
        .prompt("go")
        .with_delegate(delegate("first", &first).parallel())
        .with_delegate(delegate("second", &second).parallel());
    let answer = tokio::spawn(prompt.collect());
    soon("both agents asking", async {
        while server.request_count() < 3 || ran.load(Ordering::SeqCst) < 2 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    gate.add_permits(8);
    soon("the answer", answer)
        .await
        .expect("no panic")
        .expect("an answer");

    // Four were asked for across the two turns, and the cap is two.
    assert_eq!(ran.load(Ordering::SeqCst), 2);
    let refused = server
        .requests()
        .iter()
        .flat_map(|request| mock_llm::tool_results(request))
        .filter(|result| result.contains("was not executed"))
        .count();
    assert_eq!(refused, 2);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_wait_that_is_torn_down_gives_the_callers_above_their_clocks_back() {
    let server = MockServer::start(vec![
        task("call_1", "writer", "write it"),
        task("call_2", "critic", "check it"),
        Round::tool_call("call_3", "echo", json!({})),
        Round::tool_call("call_4", "hang", json!({})),
        Round::text("done"),
    ])
    .await;
    let asked = Arc::new(Notify::new());
    let hook_asked = Arc::clone(&asked);
    let ai = launch(builder(&server, &Hang::default()).on_tool_approval(
        move |invocation: ToolInvocation| {
            let asked = Arc::clone(&hook_asked);
            async move {
                // Nobody ever answers for the critic's tool.
                if invocation.tool_name == "echo" {
                    asked.notify_one();
                    std::future::pending::<()>().await;
                }
                ApprovalDecision::Approve
            }
        },
    ))
    .await;
    let critic = agent(&ai, "critic", &["echo"], vec![]).await;
    let writer = agent(&ai, "writer", &["hang"], vec![delegate("critic", &critic)]).await;
    let limited = delegate("writer", &writer).timeout(Duration::from_secs(2));

    let prompt = ai.prompt("go").with_delegate(limited);
    let answer = tokio::spawn(prompt.collect());
    // The writer's clock is stopped while the critic's tool waits. The
    // critic goes away with the wait still open.
    soon("the hook being asked", asked.notified()).await;
    critic.stop().await.expect("the critic stops");

    // The writer carries on into a tool that never returns, and its limit
    // has to be what ends that.
    let response = soon("the writer running out of time", answer)
        .await
        .expect("no panic")
        .expect("an answer");
    let error = response.tool_calls[0].result.clone().unwrap_err();
    assert!(error.contains("timed out"), "error = {error}");
    ai.shutdown().await.expect("shutdown");
}

// =============================================================================

/// What a listener on the broker heard about a task.
#[derive(Debug, PartialEq)]
enum Heard {
    Accepted,
    Completed(Value),
    Failed(String),
}

#[derive(Debug, Default)]
struct Listener;

/// An actor that passes on what agents broadcast about their tasks.
async fn listener(ai: &ActonAI) -> mpsc::UnboundedReceiver<Heard> {
    let (heard, receiver) = mpsc::unbounded_channel();
    let mut actors = ai.runtime().clone();
    let mut listener = actors.new_actor::<Listener>();
    let (accepted, completed, failed) = (heard.clone(), heard.clone(), heard);
    listener.mutate_on_sync::<TaskAccepted>(move |_actor, _ctx| {
        let _ = accepted.send(Heard::Accepted);
    });
    listener.mutate_on_sync::<TaskCompleted>(move |_actor, ctx| {
        let _ = completed.send(Heard::Completed(ctx.message().result.clone()));
    });
    listener.mutate_on_sync::<TaskFailed>(move |_actor, ctx| {
        let _ = failed.send(Heard::Failed(ctx.message().error.clone()));
    });
    listener.handle().subscribe::<TaskAccepted>().await;
    listener.handle().subscribe::<TaskCompleted>().await;
    listener.handle().subscribe::<TaskFailed>().await;
    listener.start().await;
    receiver
}

async fn hear(receiver: &mut mpsc::UnboundedReceiver<Heard>) -> Heard {
    soon("news of the task", receiver.recv())
        .await
        .expect("the listener is alive")
}

#[tokio::test]
async fn a_task_sent_as_a_message_runs_and_its_result_is_broadcast() {
    let server = MockServer::start(vec![Round::text("reviewed")]).await;
    let ai = runtime(&server).await;
    let mut heard = listener(&ai).await;
    let reviewer = agent(&ai, "reviewer", &[], vec![]).await;

    let sent = IncomingTask::new(AgentId::new(), "code_review", json!("fn main() {}"));
    reviewer.send(sent).await;

    assert_eq!(hear(&mut heard).await, Heard::Accepted);
    assert_eq!(
        hear(&mut heard).await,
        Heard::Completed(json!({"answer": "reviewed", "truncated": false}))
    );
    assert_eq!(
        transcript(&server.requests()[0]),
        [
            "system: You are the reviewer.",
            "user: code_review\n\nfn main() {}"
        ]
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_task_sent_as_a_message_fails_out_loud_when_its_deadline_passes() {
    let server = MockServer::start(vec![Round::tool_call("call_1", "hang", json!({}))]).await;
    let hang = Hang::default();
    let ai = launch(builder(&server, &hang)).await;
    let mut heard = listener(&ai).await;
    let reviewer = agent(&ai, "reviewer", &["hang"], vec![]).await;

    let sent = IncomingTask::new(AgentId::new(), "review", Value::Null)
        .with_deadline(Duration::from_secs(1));
    reviewer.send(sent).await;

    assert_eq!(hear(&mut heard).await, Heard::Accepted);
    let Heard::Failed(error) = hear(&mut heard).await else {
        panic!("the task cannot have completed");
    };
    assert!(error.contains("ran out of the time"), "error = {error}");
    soon("the tool being let go", hang.dropped.notified()).await;
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_second_task_with_the_id_of_a_running_one_is_ignored() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "hang", json!({})),
        Round::text("another"),
    ])
    .await;
    let hang = Hang::default();
    let ai = launch(builder(&server, &hang)).await;
    let mut heard = listener(&ai).await;
    let reviewer = agent(&ai, "reviewer", &["hang"], vec![]).await;

    let sent = IncomingTask::new(AgentId::new(), "review", Value::Null);
    reviewer.send(sent.clone()).await;
    assert_eq!(hear(&mut heard).await, Heard::Accepted);
    soon("the tool starting", hang.entered.notified()).await;

    // The same task again, then a different one. Only the different one
    // starts, and the first is still running.
    reviewer.send(sent).await;
    reviewer
        .send(IncomingTask::new(AgentId::new(), "other", Value::Null))
        .await;
    assert_eq!(hear(&mut heard).await, Heard::Accepted);
    assert_eq!(
        hear(&mut heard).await,
        Heard::Completed(json!({"answer": "another", "truncated": false}))
    );
    assert_eq!(server.request_count(), 2);
    ai.shutdown().await.expect("shutdown");
    soon(
        "the first task's tool being let go",
        hang.dropped.notified(),
    )
    .await;
}
