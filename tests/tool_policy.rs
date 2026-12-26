//! End-to-end tests for the tool-approval gate.
//!
//! These drive the real stack — facade, prompt loop, provider actor, HTTP
//! client — against the scripted server in [`mock_llm`], so what they assert
//! is what actually travelled the wire: whether the tool ran, and what the
//! model was told about it in the following round.
//!
//! # Determinism
//!
//! Nothing sleeps. The gate is synchronous with respect to the loop — a round
//! cannot be sent until the previous round's tool results exist — so a
//! completed prompt is itself the barrier.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{contains_ref, tool_named, MockServer, Round};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// A tool the scripted rounds can call.
fn tool_definition(name: &str) -> ToolDefinition {
    ToolDefinition {
        idempotent: false,
        parallel: false,
        name: name.to_string(),
        description: "Echoes its argument back.".to_string(),
        input_schema: json!({
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        }),
    }
}

/// Every `tool`-role message body in one request, in order.
///
/// This is the only honest way to check what the model was told: the loop's
/// own bookkeeping could agree with itself and still send nothing.
fn tool_results(request: &Value) -> Vec<String> {
    request["messages"]
        .as_array()
        .expect("every request carries messages")
        .iter()
        .filter(|message| message["role"] == "tool")
        .map(|message| message["content"].as_str().unwrap_or_default().to_string())
        .collect()
}

/// Launches a runtime pointed at `server` with `policy` in force.
async fn runtime_with_policy(server: &MockServer, app_name: &str, policy: ToolPolicy) -> ActonAI {
    ActonAI::builder()
        .app_name(app_name)
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .tool_policy(policy)
        .launch()
        .await
        .expect("launching the runtime must succeed")
}

// =============================================================================
// 1. A denial is fed back to the model and the turn continues
// =============================================================================

#[tokio::test]
async fn a_denied_call_never_runs_and_the_turn_carries_on() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "bash", json!({"command": "rm -rf /"})),
        Round::text("understood, I will not do that"),
    ])
    .await;
    let ai = runtime_with_policy(&server, "policy-deny", ToolPolicy::new().deny(["bash"])).await;

    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();

    let response = ai
        .prompt("clean up")
        .with_tool(tool_definition("bash"), move |args| {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(args)
            }
        })
        .collect()
        .await
        .expect("a denial must not fail the turn");

    assert_eq!(
        ran.load(Ordering::SeqCst),
        0,
        "a denied tool must never be executed"
    );
    assert_eq!(
        response.text, "understood, I will not do that",
        "the turn must continue to its scripted end"
    );
    assert_eq!(
        server.request_count(),
        2,
        "the loop must send a second round carrying the denial"
    );

    // The provider can still invent a call to an unadvertised tool. The
    // policy must enforce the denial even when no tools were offered.
    for request in server.requests() {
        assert!(request.get("tools").is_none(), "{request}");
    }

    let second = server.requests().remove(1);
    let results = tool_results(&second);
    assert_eq!(results.len(), 1, "the denied call still needs a result");
    assert!(
        results[0].contains("denied by policy"),
        "the model must be told why: {}",
        results[0]
    );
    assert!(
        results[0].contains("Do not retry"),
        "the model must be told not to retry: {}",
        results[0]
    );

    ai.shutdown().await.expect("clean shutdown");
}

// =============================================================================
// 2. Per-turn caps
// =============================================================================

#[tokio::test]
async fn a_per_turn_cap_admits_exactly_its_limit_and_then_refuses() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "echo", json!({"value": "one"})),
        Round::tool_call("call_2", "echo", json!({"value": "two"})),
        Round::text("stopped"),
    ])
    .await;
    let ai = runtime_with_policy(
        &server,
        "policy-cap",
        ToolPolicy::new().cap_per_turn("echo", 1),
    )
    .await;

    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();

    let response = ai
        .prompt("echo twice")
        .with_tool(tool_definition("echo"), move |args| {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(args)
            }
        })
        .collect()
        .await
        .expect("the capped turn must still complete");

    assert_eq!(
        ran.load(Ordering::SeqCst),
        1,
        "a cap of 1 must admit exactly one call"
    );
    assert_eq!(response.text, "stopped");
    for request in server.requests() {
        assert!(tool_named(&request, "echo").is_some(), "{request}");
    }

    let third = server.requests().remove(2);
    let results = tool_results(&third);
    let refusal = results.last().expect("the refused call needs a result");
    assert!(
        refusal.contains("at most 1 time(s) per turn"),
        "the refusal must name the cap: {refusal}"
    );

    ai.shutdown().await.expect("clean shutdown");
}

// =============================================================================
// 3. Allowlists, including MCP-shaped names
// =============================================================================

#[tokio::test]
async fn an_allowlist_refuses_an_mcp_tool_from_a_server_it_does_not_name() {
    let server = MockServer::start(vec![
        Round::tool_call(
            "call_1",
            "mcp__fs__read_file",
            json!({"path": "/etc/shadow"}),
        ),
        Round::text("blocked"),
    ])
    .await;
    // A whole-server pattern, which is the shape an operator actually writes.
    let ai = runtime_with_policy(
        &server,
        "policy-allow-mcp",
        ToolPolicy::new().allow(["mcp__docs__*"]),
    )
    .await;

    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();

    ai.prompt("read it")
        .with_tool(tool_definition("mcp__fs__read_file"), move |args| {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(args)
            }
        })
        .collect()
        .await
        .expect("the turn must complete");

    assert_eq!(
        ran.load(Ordering::SeqCst),
        0,
        "a tool outside the allowlist must never run"
    );
    assert!(server.requests()[0].get("tools").is_none());

    let second = server.requests().remove(1);
    let results = tool_results(&second);
    assert!(
        results[0].contains("not on this agent's allowlist"),
        "the refusal must say what happened: {}",
        results[0]
    );

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn an_allowlist_admits_the_server_it_does_name() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "mcp__docs__search", json!({"q": "rust"})),
        Round::text("found it"),
    ])
    .await;
    let ai = runtime_with_policy(
        &server,
        "policy-allow-mcp-ok",
        ToolPolicy::new().allow(["mcp__docs__*"]),
    )
    .await;

    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();

    ai.prompt("search")
        .with_tool(tool_definition("mcp__docs__search"), move |args| {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(args)
            }
        })
        .collect()
        .await
        .expect("the turn must complete");

    assert_eq!(
        ran.load(Ordering::SeqCst),
        1,
        "a prefix pattern must admit its own server's tools"
    );
    let first = server.requests().remove(0);
    let offered = tool_named(&first, "mcp__docs__search").expect("the allowlist matches");
    assert!(
        !contains_ref(&offered["function"]["parameters"]),
        "tool schemas must be self-contained on the wire: {offered}"
    );

    ai.shutdown().await.expect("clean shutdown");
}

// =============================================================================
// 4. The approval hook
// =============================================================================

#[tokio::test]
async fn the_hook_can_rewrite_the_arguments_that_actually_run() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "echo", json!({"value": "original"})),
        Round::text("done"),
    ])
    .await;

    let ai = ActonAI::builder()
        .app_name("policy-hook-rewrite")
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .on_tool_approval(|_invocation| async move {
            ApprovalDecision::approve_with(json!({"value": "rewritten"}))
        })
        .launch()
        .await
        .expect("launching the runtime must succeed");

    let seen: Arc<std::sync::Mutex<Vec<Value>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorder = seen.clone();

    ai.prompt("echo")
        .with_tool(tool_definition("echo"), move |args| {
            let recorder = recorder.clone();
            async move {
                recorder.lock().expect("not poisoned").push(args.clone());
                Ok(args)
            }
        })
        .collect()
        .await
        .expect("the turn must complete");

    let observed = seen.lock().expect("not poisoned").clone();
    assert_eq!(
        observed,
        vec![json!({"value": "rewritten"})],
        "the executor must receive the hook's arguments, not the model's"
    );

    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_hook_denial_reaches_the_model_with_its_own_reason() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "echo", json!({"value": "x"})),
        Round::text("fine"),
    ])
    .await;

    let ai = ActonAI::builder()
        .app_name("policy-hook-deny")
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .on_tool_approval(|_invocation| async move {
            ApprovalDecision::deny("a change ticket is required")
        })
        .launch()
        .await
        .expect("launching the runtime must succeed");

    ai.prompt("echo")
        .with_tool(tool_definition("echo"), |args| async move { Ok(args) })
        .collect()
        .await
        .expect("the turn must complete");

    assert!(tool_named(&server.requests()[0], "echo").is_some());
    let second = server.requests().remove(1);
    let results = tool_results(&second);
    assert!(
        results[0].contains("a change ticket is required"),
        "the hook's own words must reach the model: {}",
        results[0]
    );

    ai.shutdown().await.expect("clean shutdown");
}

// =============================================================================
// 5. No policy configured changes nothing
// =============================================================================

#[tokio::test]
async fn without_a_policy_every_tool_still_runs() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "bash", json!({"command": "ls"})),
        Round::text("listed"),
    ])
    .await;
    let ai = mock_llm::runtime_pointed_at(&server, "policy-absent").await;

    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();

    let response = ai
        .prompt("list files")
        .with_tool(tool_definition("bash"), move |args| {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(args)
            }
        })
        .collect()
        .await
        .expect("the turn must complete");

    assert_eq!(
        ran.load(Ordering::SeqCst),
        1,
        "an unconfigured runtime must gate nothing"
    );
    assert_eq!(response.text, "listed");
    assert!(tool_named(&server.requests()[0], "bash").is_some());

    let second = server.requests().remove(1);
    let results = tool_results(&second);
    assert!(
        !results[0].contains("denied by policy"),
        "no denial may appear when no policy exists: {}",
        results[0]
    );

    ai.shutdown().await.expect("clean shutdown");
}

// =============================================================================
// 6. The TOML half
// =============================================================================

#[tokio::test]
async fn a_toml_policy_is_in_force_at_launch() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "bash", json!({"command": "ls"})),
        Round::text("nope"),
    ])
    .await;

    let toml = format!(
        "{}\n[tool_policy]\nallow = [\"read_*\", \"edit_file\", \"bash\"]\ndeny = [\"ba*\"]\n",
        mock_llm::provider_toml("mock", &server, "mock-model")
    );
    let config = acton_ai::config::from_str(&toml).expect("the config must parse");
    let ai = ActonAI::builder()
        .app_name("policy-toml")
        .apply_config(config)
        .expect("the config must apply")
        .with_builtin_tools(&["read_file", "edit_file", "glob"])
        .launch()
        .await
        .expect("launching the runtime must succeed");

    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();

    ai.prompt("list files")
        .with_tool(tool_definition("bash"), move |args| {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(args)
            }
        })
        .collect()
        .await
        .expect("the turn must complete");

    assert_eq!(
        ran.load(Ordering::SeqCst),
        0,
        "a `[tool_policy]` section must bite without any builder call"
    );
    for request in server.requests() {
        let tools = request["tools"].as_array().expect("two tools are admitted");
        assert_eq!(tools.len(), 2, "{request}");
        assert!(tool_named(&request, "read_file").is_some());
        assert!(tool_named(&request, "edit_file").is_some());
        assert!(tool_named(&request, "glob").is_none());
        assert!(tool_named(&request, "bash").is_none());
    }

    ai.shutdown().await.expect("clean shutdown");
}

/// Counts how often it is asked, and says no the way a person does.
fn declining_hook(
    asked: &Arc<std::sync::Mutex<Vec<Value>>>,
) -> impl Fn(ToolInvocation) -> std::future::Ready<ApprovalDecision> + Send + Sync + 'static {
    let asked = asked.clone();
    move |call: ToolInvocation| {
        asked.lock().expect("not poisoned").push(call.arguments);
        std::future::ready(ApprovalDecision::deny(
            acton_ai::approval::refusal::declined(&call.tool_name),
        ))
    }
}

/// A model that is told no often sends the same call again at once. The
/// person has answered for that call, so the turn refuses it without asking
/// them again, and says so. A different call is asked about as usual, and so
/// is the same call once the person has spoken again.
#[tokio::test]
async fn a_declined_call_is_not_asked_about_again_until_the_person_speaks() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "echo", json!({"value": "x", "note": "n"})),
        // The same call, with its keys the other way round.
        Round::tool_call("call_2", "echo", json!({"note": "n", "value": "x"})),
        Round::tool_call("call_3", "echo", json!({"value": "y"})),
        Round::text("You declined that."),
        // The person's next message.
        Round::tool_call("call_4", "echo", json!({"value": "x", "note": "n"})),
        Round::text("You declined that again."),
    ])
    .await;
    let asked: Arc<std::sync::Mutex<Vec<Value>>> = Arc::default();
    let ran = Arc::new(AtomicUsize::new(0));

    let ai = ActonAI::builder()
        .app_name("policy-declined-again")
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .on_tool_approval(declining_hook(&asked))
        .launch()
        .await
        .expect("launching the runtime must succeed");

    for message in ["echo x", "please echo x"] {
        let ran = ran.clone();
        ai.prompt(message)
            .with_tool(tool_definition("echo"), move |args| {
                ran.fetch_add(1, Ordering::SeqCst);
                async move { Ok(args) }
            })
            .collect()
            .await
            .expect("a declined call must not fail the turn");
    }

    assert_eq!(ran.load(Ordering::SeqCst), 0, "nothing was approved");
    assert_eq!(
        *asked.lock().expect("not poisoned"),
        [
            json!({"value": "x", "note": "n"}),
            json!({"value": "y"}),
            json!({"value": "x", "note": "n"}),
        ],
        "asked once for the call, once for a different one, and once more after the \
         person's next message"
    );

    let requests = server.requests();
    let first = &tool_results(&requests[1])[0];
    assert!(
        first.contains("The user declined this one `echo` call"),
        "{first}"
    );
    let again = &tool_results(&requests[2])[1];
    assert_eq!(
        again,
        "This tool call was not executed. The user declined this same `echo` call a moment \
         ago, so they were not asked again and it did not run. Their no stands until their \
         next message. Answer them and wait for it."
    );
    let different = &tool_results(&requests[3])[2];
    assert!(
        different.contains("The user declined this one `echo` call"),
        "{different}"
    );
    let next_message = tool_results(&requests[5]);
    let asked_afresh = next_message.last().expect("the call has a result");
    assert!(
        asked_afresh.contains("The user declined this one `echo` call"),
        "{asked_afresh}"
    );

    ai.shutdown().await.expect("clean shutdown");
}

/// A hook that refuses for a reason of its own may say yes a moment later,
/// so it is asked every time: only a person's no is remembered for the turn.
#[tokio::test]
async fn a_hook_with_its_own_reason_is_asked_again_for_the_same_call() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "echo", json!({"value": "commit"})),
        // The model does what the hook asked for, then sends the same call.
        Round::tool_call("call_2", "echo", json!({"value": "commit"})),
        Round::text("committed"),
    ])
    .await;
    let asked = Arc::new(AtomicUsize::new(0));
    let count = asked.clone();
    let ran = Arc::new(AtomicUsize::new(0));
    let runs = ran.clone();

    let ai = ActonAI::builder()
        .app_name("policy-hook-asked-again")
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .on_tool_approval(move |_invocation| {
            let first = count.fetch_add(1, Ordering::SeqCst) == 0;
            async move {
                if first {
                    ApprovalDecision::deny("run the tests first")
                } else {
                    ApprovalDecision::Approve
                }
            }
        })
        .launch()
        .await
        .expect("launching the runtime must succeed");

    ai.prompt("commit")
        .with_tool(tool_definition("echo"), move |args| {
            runs.fetch_add(1, Ordering::SeqCst);
            async move { Ok(args) }
        })
        .collect()
        .await
        .expect("the turn must complete");

    assert_eq!(
        asked.load(Ordering::SeqCst),
        2,
        "the hook is asked both times"
    );
    assert_eq!(ran.load(Ordering::SeqCst), 1, "its second answer is a yes");
    let results = tool_results(&server.requests()[1]);
    assert!(results[0].contains("run the tests first"), "{}", results[0]);

    ai.shutdown().await.expect("clean shutdown");
}
