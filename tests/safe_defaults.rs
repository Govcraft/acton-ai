//! The safe defaults an application gets from one builder call, and what it
//! is given to ask a person about a tool call.
//!
//! The model is a scripted server. In each test it asks for a tool and then
//! answers, and the second request shows what the model was told about its
//! call.

mod mock_llm;

use acton_ai::approval::{needs_approval, question_parts, refusal, ChangeKind};
use acton_ai::config::ActonAIConfig;
use acton_ai::prelude::*;
use acton_ai::safe_defaults::SafeDefaults;
use mock_llm::{MockServer, Round};
use serde_json::json;
use std::sync::{Arc, Mutex};

/// A model that asks for one tool call and then says it is done.
async fn model_that_calls(tool: &str, arguments: serde_json::Value) -> MockServer {
    MockServer::start(vec![
        Round::tool_call("call_1", tool, arguments),
        Round::text("done"),
    ])
    .await
}

/// A configuration that knows only the scripted model, plus `extra` TOML.
fn config(server: &MockServer, extra: &str) -> ActonAIConfig {
    let toml = format!(
        "default_provider = \"mock\"\n{}\n{extra}",
        server.provider_toml("mock", "mock-model")
    );
    toml::from_str(&toml).expect("the configuration parses")
}

/// Everything the model was sent as tool results in its second request.
fn told_the_model(server: &MockServer) -> String {
    let requests = server.requests();
    let last = requests.last().expect("a second request");
    last["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter(|message| message["role"] == "tool")
        .map(|message| message["content"].to_string())
        .collect()
}

async fn run(ai: &ActonAI) {
    ai.prompt("please").collect().await.expect("the turn ends");
    ai.clone().shutdown().await.expect("shuts down");
}

#[tokio::test]
async fn with_nobody_to_ask_a_change_is_refused_and_the_model_is_told_why() {
    let folder = tempfile::tempdir().expect("a folder");
    let server = model_that_calls(
        "write_file",
        json!({"path": "note.txt", "content": "hello\n"}),
    )
    .await;

    let ai = ActonAI::builder()
        .app_name("safe-defaults-refuse")
        .with_safe_defaults(config(&server, ""), SafeDefaults::new(folder.path()))
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    assert_eq!(ai.workspace(), Some(folder.path()));
    run(&ai).await;

    assert!(!folder.path().join("note.txt").exists());
    let told = told_the_model(&server);
    assert!(
        told.contains("`write_file` is not approved for this run"),
        "{told}"
    );
    assert_eq!(
        refusal::not_approved("write_file"),
        "`write_file` is not approved for this run, so it did not run. Do not retry it. \
         Continue without it, or say what you could not do."
    );
}

#[tokio::test]
async fn with_nobody_to_ask_reading_still_runs() {
    let folder = tempfile::tempdir().expect("a folder");
    std::fs::write(folder.path().join("note.txt"), "the words in the note\n").expect("written");
    let server = model_that_calls("read_file", json!({"path": "note.txt"})).await;

    let ai = ActonAI::builder()
        .app_name("safe-defaults-read")
        .with_safe_defaults(config(&server, ""), SafeDefaults::new(folder.path()))
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    run(&ai).await;

    let told = told_the_model(&server);
    assert!(told.contains("the words in the note"), "{told}");
    assert!(!needs_approval("read_file"));
    assert!(needs_approval("write_file"));
    assert!(needs_approval("a_tool_nobody_here_knows"));
}

#[tokio::test]
async fn the_application_is_asked_and_its_no_reaches_the_model() {
    let folder = tempfile::tempdir().expect("a folder");
    let server = model_that_calls(
        "edit_file",
        json!({"path": "calc.py", "old_string": "a\nb\n", "new_string": "a\nc\n"}),
    )
    .await;
    let asked: Arc<Mutex<Vec<ToolInvocation>>> = Arc::default();
    let seen = asked.clone();

    let ai = ActonAI::builder()
        .app_name("safe-defaults-ask")
        .with_safe_defaults(
            config(&server, ""),
            SafeDefaults::new(folder.path()).ask(move |call: ToolInvocation| {
                let seen = seen.clone();
                async move {
                    let reason = refusal::declined(&call.tool_name);
                    seen.lock().expect("unpoisoned").push(call);
                    ApprovalDecision::deny(reason)
                }
            }),
        )
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    run(&ai).await;

    let asked = asked.lock().expect("unpoisoned");
    assert_eq!(asked.len(), 1);
    // What a window would draw for this call.
    let parts = question_parts(&asked[0]);
    assert_eq!(parts.fields_text(), "path: calc.py");
    let change = parts.change.expect("an edit has a change");
    assert!(change.is_edit && change.whole);
    let rows: Vec<(ChangeKind, &str)> = change
        .rows
        .iter()
        .map(|row| (row.kind, row.text.as_str()))
        .collect();
    assert_eq!(
        rows,
        [
            (ChangeKind::Kept, "a"),
            (ChangeKind::Removed, "b"),
            (ChangeKind::Added, "c"),
        ]
    );

    let told = told_the_model(&server);
    assert!(
        told.contains("The user declined this `edit_file` call"),
        "{told}"
    );
}

#[tokio::test]
async fn an_allowlist_in_the_configuration_takes_the_place_of_asking() {
    let folder = tempfile::tempdir().expect("a folder");
    std::fs::write(folder.path().join("note.txt"), "the words in the note\n").expect("written");
    let server = model_that_calls("read_file", json!({"path": "note.txt"})).await;
    let asked = Arc::new(Mutex::new(0_u32));
    let count = asked.clone();

    let ai = ActonAI::builder()
        .app_name("safe-defaults-allowlist")
        .with_safe_defaults(
            config(&server, "[tool_policy]\nallow = [\"read_file\"]\n"),
            SafeDefaults::new(folder.path()).ask(move |_: ToolInvocation| {
                *count.lock().expect("unpoisoned") += 1;
                async move { ApprovalDecision::deny("never reached") }
            }),
        )
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    run(&ai).await;

    assert_eq!(*asked.lock().expect("unpoisoned"), 0);
    assert!(told_the_model(&server).contains("the words in the note"));
}

#[tokio::test]
async fn only_the_named_built_in_tools_are_offered() {
    let folder = tempfile::tempdir().expect("a folder");
    let server = MockServer::start(vec![Round::text("done")]).await;

    let ai = ActonAI::builder()
        .app_name("safe-defaults-tools")
        .with_safe_defaults(
            config(&server, ""),
            SafeDefaults::new(folder.path()).builtin_tools(["read_file", "not_a_tool"]),
        )
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    run(&ai).await;

    let requests = server.requests();
    let offered: Vec<&str> = requests[0]["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .filter_map(|tool| tool["function"]["name"].as_str())
        .collect();
    assert_eq!(offered, ["read_file"]);
}

#[test]
fn what_is_shown_is_made_safe_and_long_values_keep_both_ends() {
    let call = ToolInvocation {
        tool_name: "bash".to_string(),
        arguments: json!({
            "timeout": 5,
            "command": format!("echo \u{202E}hidden\u{1b}[2J\n{}", "x".repeat(3000)),
        }),
        tool_call_id: "call_1".to_string(),
        correlation_id: CorrelationId::new(),
        turn_id: TurnId::new(),
        agent: None,
        delegated_by: None,
    };
    let parts = question_parts(&call);
    assert!(parts.change.is_none());
    assert_eq!(parts.fields[0].label, "command");
    assert_eq!(parts.fields[1].label, "timeout");
    let command = &parts.fields[0].text;
    assert!(command.starts_with("echo \u{FFFD}hidden\u{FFFD}[2J\n"));
    assert!(command.contains("characters not shown ...]"));
    assert!(command.ends_with("xxx"));
}
