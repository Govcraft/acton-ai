//! Drive the CLI against a scripted provider and inspect the tools on the wire.
mod mock_llm;

use acton_ai::tools::builtins::BuiltinTools;
use mock_llm::{provider_toml, tool_named, MockServer, Round};
use serde_json::{json, Value};
use std::process::{Output, Stdio};

async fn run_job(server: &MockServer, config: &str, name: &str) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("acton-ai.toml");
    std::fs::write(
        &file,
        format!("{}\n{config}", provider_toml("local", server, "mock-model")),
    )
    .unwrap();
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .arg("--config")
        .arg(file)
        .args(["run-job", name])
        .env_remove("ACTON_SESSION")
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .unwrap()
}

/// Every built-in but the web search and the release lookup, which a job
/// gets only by naming them: what they return changes from day to day.
fn builtins_a_job_is_offered() -> Vec<&'static str> {
    BuiltinTools::available()
        .into_iter()
        .filter(|name| !matches!(*name, "web_search" | "latest_release"))
        .collect()
}

fn assert_offered(request: &Value, names: &[&str]) {
    if names.is_empty() {
        assert!(request.get("tools").is_none(), "{request}");
        return;
    }
    assert_eq!(request["tools"].as_array().unwrap().len(), names.len());
    for name in names {
        assert!(tool_named(request, name).is_some(), "missing {name}");
    }
}

#[tokio::test]
async fn jobs_only_register_their_own_tools_for_every_round() {
    let config = r#"
        [jobs.edit]
        system_prompt = "Edit a document."
        message_template = "Apply one change."
        tools = ["read_file", "edit_file"]

        [jobs.judge]
        system_prompt = "Score a change."
        message_template = "Score this change."
        tools = []
    "#;
    let server = MockServer::start(vec![
        // A provider is free to invent a call. It must not reach an executor.
        Round::tool_call("extra", "calculate", json!({"expression": "6 * 7"})),
        Round::text("done"),
        Round::text("ok"),
        Round::text("ok"),
    ])
    .await;

    for job in ["edit", "judge"] {
        let output = run_job(&server, config, job).await;
        assert!(output.status.success(), "{output:?}");
    }

    // An explicit empty list should produce the same request as a library
    // caller who never enabled built-ins, including no tool_choice field.
    let ai = mock_llm::runtime_pointed_at(&server, "no-job-tools").await;
    ai.prompt("Score this change.")
        .system("Score a change.")
        .collect()
        .await
        .unwrap();
    ai.shutdown().await.unwrap();

    let requests = server.requests();
    assert_eq!(requests.len(), 4);
    for request in &requests[..2] {
        assert_offered(request, &["read_file", "edit_file"]);
    }
    assert!(tool_result(&requests[1], "extra").contains("not found"));
    assert_offered(&requests[2], &[]);
    assert_eq!(requests[2], requests[3]);
}

fn tool_result<'a>(request: &'a Value, id: &str) -> &'a str {
    request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["role"] == "tool" && message["tool_call_id"] == id)
        .expect("every call must have a result")["content"]
        .as_str()
        .unwrap()
}

#[tokio::test]
async fn wildcard_selects_builtins_and_omission_keeps_injected_tools_too() {
    let config = r#"
        [skills]
        paths = ["examples/skills"]

        [jobs.default]
        system_prompt = "Help."
        message_template = "Hello."

        [jobs.all]
        system_prompt = "Help."
        message_template = "Hello."
        tools = ["*"]

        [jobs.skill]
        system_prompt = "Help."
        message_template = "Hello."
        tools = ["list_skills", "calculate"]
    "#;
    let server = MockServer::start(vec![Round::text("ok"); 3]).await;
    for job in ["default", "all", "skill"] {
        let output = run_job(&server, config, job).await;
        assert!(output.status.success(), "{output:?}");
    }
    let requests = server.requests();
    let mut defaults = builtins_a_job_is_offered();
    defaults.extend(["list_skills", "activate_skill"]);
    assert_offered(&requests[0], &defaults);
    assert_offered(&requests[1], &builtins_a_job_is_offered());
    assert_offered(&requests[2], &["list_skills", "calculate"]);
}

#[tokio::test]
async fn unknown_job_tool_fails_before_contacting_the_model() {
    let server = MockServer::start(vec![Round::text("unexpected")]).await;
    let output = run_job(
        &server,
        r#"
            [jobs.typo]
            system_prompt = "Edit a document."
            message_template = "Apply one change."
            tools = ["edit_flie"]
        "#,
        "typo",
    )
    .await;
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("edit_flie"));
    assert_eq!(server.request_count(), 0);
}

#[cfg(unix)]
#[tokio::test]
async fn a_job_can_select_one_mcp_tool_by_its_provider_name() {
    // The provider sees the sanitized, server-scoped alias. The remote
    // tool's original name still has to reach the server.
    let script = r#"
        while IFS= read -r line; do
            id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
            case "$line" in
                *'"method":"initialize"'*)
                    result='{"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"docs","version":"1"}}' ;;
                *'"method":"notifications/initialized"'*) continue ;;
                *'"method":"tools/list"'*)
                    result='{"tools":[{"name":"get.page","inputSchema":{"type":"object"}},{"name":"delete","inputSchema":{"type":"object"}}]}' ;;
                *'"method":"tools/call"'*'"name":"get.page"'*)
                    result='{"content":[{"type":"text","text":"document"}]}' ;;
                *) exit 1 ;;
            esac
            printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$id" "$result"
        done
    "#;
    let config = format!(
        r#"
        [mcp_servers.docs]
        command = "sh"
        args = ["-c", '''{script}''']

        [jobs.fetch]
        system_prompt = "Help."
        message_template = "Fetch one document."
        tools = ["mcp__docs__get_page"]

        [jobs.default]
        system_prompt = "Help."
        message_template = "Hello."
        "#,
    );
    let server = MockServer::start(vec![
        Round::tool_call("get", "mcp__docs__get_page", json!({})).with_tool_call(
            "extra",
            "mcp__docs__delete",
            json!({}),
        ),
        Round::text("ok"),
        Round::text("ok"),
    ])
    .await;
    for job in ["fetch", "default"] {
        let output = run_job(&server, &config, job).await;
        assert!(output.status.success(), "{output:?}");
    }
    let requests = server.requests();
    for request in &requests[..2] {
        assert_offered(request, &["mcp__docs__get_page"]);
    }
    assert!(tool_result(&requests[1], "get").contains("document"));
    assert!(tool_result(&requests[1], "extra").contains("not found"));
    let mut defaults = builtins_a_job_is_offered();
    defaults.extend(["mcp__docs__get_page", "mcp__docs__delete"]);
    assert_offered(&requests[2], &defaults);
}
