//! Exercise completion metadata at the CLI boundary with real streamed requests.
mod mock_llm;

use mock_llm::{provider_toml, runtime_pointed_at, MockServer, Round};
use serde_json::{json, Value};
use std::process::Stdio;

const JOB: &[&str] = &["run-job", "write"];
/// The session is named, so the answer does not depend on what the
/// directory this checkout sits in is called.
const CHAT: &[&str] = &["chat", "--session", "main", "-m", "Write a story."];

async fn invoke(args: &[&str], rounds: Vec<Round>) -> String {
    let expected_requests = rounds.len();
    let server = MockServer::start(rounds).await;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("acton-ai.toml");
    let provider = provider_toml("local", &server, "mock-model");
    let job = r#"
        [jobs.write]
        system_prompt = "You are a writer."
        message_template = "Write a story."
        tools = ["calculate"]
    "#;
    std::fs::write(&file, format!("{provider}\n{job}")).unwrap();
    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .arg("--config")
        .arg(file)
        .args(args)
        .env_remove("ACTON_SESSION")
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(server.request_count(), expected_requests);
    String::from_utf8(output.stdout).unwrap()
}

async fn response(command: &[&str], rounds: Vec<Round>) -> Value {
    let args = [command, &["--json"]].concat();
    let stdout = invoke(&args, rounds).await;
    assert_eq!(stdout.lines().count(), 1);
    serde_json::from_str(&stdout).unwrap()
}

#[tokio::test]
async fn both_commands_match_the_collector_on_truncation_and_late_usage() {
    let truncated = Round::text("Once upon a")
        .with_reasoning("private reasoning", 3)
        .with_finish_reason("length")
        .with_usage(11, 7);
    let server = MockServer::start(vec![truncated.clone()]).await;
    let runtime = runtime_pointed_at(&server, "cli-truncation").await;
    let collected = runtime.prompt("Write a story.").collect().await.unwrap();
    runtime.shutdown().await.unwrap();
    assert!(collected.is_truncated());
    assert_eq!(collected.usage.output_tokens, 7);
    assert_eq!(collected.usage.reasoning_tokens, 3);

    for command in [JOB, CHAT] {
        let actual = response(command, vec![truncated.clone()]).await;
        assert_eq!(actual["schemaVersion"], 2, "{actual}");
        assert_eq!(actual["stop_reason"], "max_tokens");
        assert_eq!(actual["input_tokens"], collected.usage.input_tokens);
        assert_eq!(actual["output_tokens"], collected.usage.output_tokens);
        assert_eq!(actual["reasoning_tokens"], collected.usage.reasoning_tokens);
        assert_eq!(actual["text"], "Once upon a");
        assert!(!actual.to_string().contains("private reasoning"));
    }
}

#[tokio::test]
async fn job_uses_the_final_stop_reason_and_sums_usage_across_tool_rounds() {
    let call = Round::tool_call("sum", "calculate", json!({"expression": "40 + 2"}))
        .with_cached_usage(20, 6, 5)
        .with_reasoning("tool choice", 2);
    let answer = Round::text("42")
        .with_usage(15, 4)
        .with_reasoning("checking", 1);
    let actual = response(JOB, vec![call, answer]).await;
    assert_eq!(
        actual,
        json!({
            "schemaVersion": 2, "job": "write", "text": "42", "token_count": 1,
            "stop_reason": "end_turn", "input_tokens": 30, "cache_read_tokens": 5,
            "cache_creation_tokens": 0, "output_tokens": 10, "reasoning_tokens": 3
        })
    );
}

#[tokio::test]
async fn chat_preserves_stream_count_when_the_provider_reports_no_usage() {
    let actual = response(CHAT, vec![Round::text("Complete.")]).await;
    assert_eq!(
        actual,
        json!({
            "schemaVersion": 2, "session": "main", "role": "assistant",
            "text": "Complete.", "tokenCount": 1, "stop_reason": "end_turn",
            "input_tokens": 0, "cache_read_tokens": 0, "cache_creation_tokens": 0,
            "output_tokens": 0, "reasoning_tokens": 0
        })
    );
}

#[tokio::test]
async fn plain_output_stays_text_only() {
    for command in [JOB, CHAT] {
        let stdout = invoke(command, vec![Round::text("An answer.").with_usage(11, 3)]).await;
        assert_eq!(stdout, "An answer.\n");
    }
}
