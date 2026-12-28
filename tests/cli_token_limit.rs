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
