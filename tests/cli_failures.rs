//! How the real binary reports a run that failed, to a script that has to
//! decide what to do about it: one JSON object on stdout under `--json`, and
//! an exit code that says what kind of failure it was.
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Output, Stdio};
use tempfile::TempDir;

/// A project whose config points at the scripted model.
fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key = "sk-test"

        [jobs.work]
        system_prompt = "Do the work."
        message_template = "Go."
        tools = ["calculate"]

        [jobs.answer]
        system_prompt = "Answer."
        message_template = "Go."
        "#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

async fn acton(dir: &Path, args: &[&str]) -> Output {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ACTON_RECORD")
        .env_remove("ACTON_TRAJECTORY")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .output()
        .await
        .expect("the binary runs")
}

/// The one JSON object a failed `--json` run prints on stdout.
fn error_on_stdout(output: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 1, "exactly one line on stdout: {stdout:?}");
    let value: Value = serde_json::from_str(lines[0]).expect("the line is JSON");
    assert_eq!(value["schemaVersion"], 2);
    assert_eq!(
        value["error"]["exit_code"],
        output.status.code().expect("the process exited"),
        "the object names the code the process exited with"
    );
    value["error"].clone()
}

#[tokio::test]
async fn a_provider_failure_is_json_on_stdout_and_exits_5() {
    let server = MockServer::start(vec![Round::server_error(); 8]).await;
    let dir = project(&server);

    let output = acton(dir.path(), &["--json", "run-job", "answer"]).await;

    assert_eq!(output.status.code(), Some(5), "{output:?}");
    let error = error_on_stdout(&output);
    assert_eq!(error["kind"], "provider");
    assert!(error["message"].is_string());
    // The line for a person reading the log is still there.
    assert!(String::from_utf8_lossy(&output.stderr).contains("error:"));
}

#[tokio::test]
async fn running_out_of_tool_rounds_exits_6() {
    let call = || Round::tool_call("call_1", "calculate", json!({ "expression": "1 + 1" }));
    let server = MockServer::start(vec![call(), call(), call()]).await;
    let dir = project(&server);

    let output = acton(
        dir.path(),
        &["--json", "run-job", "work", "--max-rounds", "2"],
    )
    .await;

    assert_eq!(output.status.code(), Some(6), "{output:?}");
    let error = error_on_stdout(&output);
    assert_eq!(error["kind"], "limit_reached");
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|message| message.contains("exceeded maximum tool rounds (2)")),
        "{error}"
    );
}

#[tokio::test]
async fn a_job_that_does_not_exist_exits_4_with_a_hint() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server);

    let output = acton(dir.path(), &["--json", "run-job", "nope"]).await;

    assert_eq!(output.status.code(), Some(4), "{output:?}");
    let error = error_on_stdout(&output);
    assert_eq!(error["kind"], "configuration");
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|message| message.contains("available jobs:")),
        "{error}"
    );
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn without_json_a_failure_prints_nothing_on_stdout() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server);

    let output = acton(dir.path(), &["run-job", "nope"]).await;

    assert_eq!(output.status.code(), Some(4), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
}
