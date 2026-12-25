//! Ctrl+C on the real binary while a command of the model's is running.
//!
//! The command runs in a process group of its own, out of the terminal's
//! reach, so the program has to stop it on its way out.
#![cfg(unix)]
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::json;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

async fn appears(path: &Path) {
    for _ in 0..600 {
        if path.exists() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the command never started");
}

async fn ctrl_c_ends_the_run_and_its_command(sandbox: bool, args: &[&str]) {
    let command = "(sleep 1.5; touch late) & touch started; sleep 20; touch late";
    let server = MockServer::start(vec![Round::tool_call(
        "call_1",
        "bash",
        json!({ "command": command }),
    )])
    .await;
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key = "sk-test"

        [sandbox]
        enabled = {sandbox}

        [jobs.work]
        system_prompt = "Do the work."
        message_template = "Go."
        tools = ["bash"]
        "#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");

    let mut run = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ACTON_RECORD")
        .env_remove("ACTON_TRAJECTORY")
        .env("HOME", dir.path())
        .env("XDG_CONFIG_HOME", dir.path().join(".config"))
        .env("XDG_DATA_HOME", dir.path().join(".data"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .expect("the binary starts");
    appears(&dir.path().join("started")).await;

    let pid = run.id().expect("it is running").to_string();
    let sent = std::process::Command::new("kill")
        .args(["-INT", &pid])
        .status()
        .expect("kill runs");
    assert!(sent.success());

    let status = tokio::time::timeout(Duration::from_secs(5), run.wait())
        .await
        .expect("it ends promptly")
        .expect("it is waited for");
    // What a shell reports for a program that Ctrl+C ended.
    assert_eq!(status.code(), Some(130));
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert!(!dir.path().join("late").exists(), "the command went on");
}

#[tokio::test]
async fn ctrl_c_ends_a_job_and_its_sandboxed_command() {
    ctrl_c_ends_the_run_and_its_command(true, &["run-job", "work"]).await;
}

#[tokio::test]
async fn ctrl_c_ends_a_job_and_its_command() {
    ctrl_c_ends_the_run_and_its_command(false, &["run-job", "work"]).await;
}

#[tokio::test]
async fn ctrl_c_ends_a_single_message_and_its_command() {
    let args = ["chat", "--create", "--approval", "auto", "--message", "go"];
    ctrl_c_ends_the_run_and_its_command(true, &args).await;
}
