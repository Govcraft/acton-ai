//! What a person is told when the token limit ends a reply early.
mod mock_llm;

use mock_llm::{MockServer, Round};
use std::path::Path;
use std::process::{Output, Stdio};

fn config(server: &MockServer) -> String {
    format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key = "sk-test"

        [sandbox]
        enabled = false

        [jobs.work]
        system_prompt = "Do the work."
        message_template = "Go."
        tools = ["calculate"]
        "#,
        server.base_url()
    )
}

async fn acton(dir: &Path, args: &[&str]) -> Output {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ACTON_RECORD")
        .env_remove("ACTON_TRAJECTORY")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .stdin(Stdio::null())
        .output()
        .await
        .expect("the binary runs")
}

/// Runs `args` on a model that answers with `script`. Returns what came of
/// it and how many requests it took.
async fn run(script: Vec<Round>, args: &[&str]) -> (Output, usize) {
    let server = MockServer::start(script).await;
    let dir = tempfile::tempdir().expect("a temp dir");
    std::fs::write(dir.path().join("acton-ai.toml"), config(&server)).expect("the config");
    let output = acton(dir.path(), args).await;
    (output, server.request_count())
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

const JOB: &[&str] = &["run-job", "work"];
const CHAT: &[&str] = &["chat", "--create", "--message", "Go."];

#[tokio::test]
async fn an_answer_that_was_cut_off_says_so_on_stderr() {
    for command in [JOB, CHAT] {
        let cut = Round::text("Half a").with_finish_reason("length");
        let (output, _) = run(vec![cut], command).await;

        assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
        assert_eq!(output.stdout, b"Half a\n");
        assert!(stderr(&output).contains("--max-tokens"), "{output:?}");

        let whole = Round::text("All of it.");
        let (output, _) = run(vec![whole], command).await;
        assert!(!stderr(&output).contains("token limit"), "{output:?}");
    }
}

#[tokio::test]
async fn quiet_and_json_say_nothing_on_stderr() {
    for more in ["--quiet", "--json"] {
        let cut = Round::text("Half a").with_finish_reason("length");
        let (output, _) = run(vec![cut], &[JOB, &[more]].concat()).await;

        assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
        assert!(!stderr(&output).contains("token limit"), "{output:?}");
    }
}

/// The provider was blamed, after six requests, five of them the same.
#[tokio::test]
async fn tool_calls_that_keep_being_cut_off_name_the_token_limit() {
    let cut = || Round::cut_off_tool_call("call", "calculate", r#"{"expression":"1 +"#);
    let (output, requests) = run(vec![cut(), cut(), cut(), cut()], JOB).await;

    let said = stderr(&output);
    assert_eq!(output.status.code(), Some(6), "{said}");
    assert_eq!(requests, 3, "{said}");
    assert!(said.contains("token limit"), "{said}");
    assert!(said.contains("raise max_tokens"), "{said}");
    assert!(!said.contains("check that its address"), "{said}");
}

/// Raising the limit does not help a model that breaks off by itself.
#[tokio::test]
async fn tool_calls_that_end_too_soon_by_themselves_do_not_blame_the_limit() {
    let broken = || {
        Round::cut_off_tool_call("call", "calculate", r#"{"expression":"1 +"#)
            .with_finish_reason("tool_calls")
    };
    let (output, requests) = run(vec![broken(), broken(), broken(), broken()], JOB).await;

    let said = stderr(&output);
    assert_eq!(output.status.code(), Some(7), "{said}");
    assert_eq!(requests, 3, "{said}");
    assert!(said.contains("in the middle of a tool call"), "{said}");
    assert!(!said.contains("reached its token limit"), "{said}");
}

/// A call whose arguments had not begun must not run with none.
#[tokio::test]
async fn a_call_that_was_cut_off_before_its_arguments_does_not_run() {
    let cut = Round::cut_off_tool_call("call", "calculate", "");
    let (output, requests) = run(vec![cut, Round::text("Shorter.")], JOB).await;

    assert_eq!(output.stdout, b"Shorter.\n", "{}", stderr(&output));
    assert_eq!(requests, 2);
}
