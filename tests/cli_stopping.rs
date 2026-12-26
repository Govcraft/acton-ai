//! Ctrl+C and a closed terminal on the real binary while a command of the
//! model's is running.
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

/// A run of the binary, under `nohup` if asked, whose model calls `bash`.
async fn start(
    sandbox: bool,
    nohup: bool,
    args: &[&str],
    command: &str,
) -> (tokio::process::Child, tempfile::TempDir, MockServer) {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "bash", json!({ "command": command })),
        Round::text("done"),
    ])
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

    let binary = env!("CARGO_BIN_EXE_acton-ai");
    let mut program = tokio::process::Command::new(if nohup { "nohup" } else { binary });
    if nohup {
        program.arg(binary);
    }
    let run = program
        .current_dir(dir.path())
        // The config in this folder is the test's own, as a person's who
        // agreed to it. `tests/cli_project_config.rs` covers one they did not.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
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
    (run, dir, server)
}

fn send(signal: &str, run: &tokio::process::Child) {
    let pid = run.id().expect("it is running").to_string();
    let sent = std::process::Command::new("kill")
        .args([signal, &pid])
        .status()
        .expect("kill runs");
    assert!(sent.success());
}

async fn the_signal_ends_the_run_and_its_command(
    signal: &str,
    code: i32,
    sandbox: bool,
    args: &[&str],
) {
    let command = "(sleep 1.5; touch late) & touch started; sleep 20; touch late";
    let (mut run, dir, _server) = start(sandbox, false, args, command).await;
    send(signal, &run);

    let status = tokio::time::timeout(Duration::from_secs(5), run.wait())
        .await
        .expect("it ends promptly")
        .expect("it is waited for");
    // What a shell reports for a program that the signal ended.
    assert_eq!(status.code(), Some(code));
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert!(!dir.path().join("late").exists(), "the command went on");
}

#[tokio::test]
async fn ctrl_c_ends_a_job_and_its_sandboxed_command() {
    the_signal_ends_the_run_and_its_command("-INT", 130, true, &["run-job", "work"]).await;
}

#[tokio::test]
async fn ctrl_c_ends_a_job_and_its_command() {
    the_signal_ends_the_run_and_its_command("-INT", 130, false, &["run-job", "work"]).await;
}

#[tokio::test]
async fn ctrl_c_ends_a_single_message_and_its_command() {
    let args = ["chat", "--create", "--approval", "auto", "--message", "go"];
    the_signal_ends_the_run_and_its_command("-INT", 130, true, &args).await;
}

#[tokio::test]
async fn closing_the_terminal_ends_a_job_and_its_sandboxed_command() {
    the_signal_ends_the_run_and_its_command("-HUP", 129, true, &["run-job", "work"]).await;
}

#[tokio::test]
async fn closing_the_terminal_ends_a_job_and_its_command() {
    the_signal_ends_the_run_and_its_command("-HUP", 129, false, &["run-job", "work"]).await;
}

/// `nohup` asks for a run that outlives its terminal.
#[tokio::test]
async fn a_job_under_nohup_survives_the_closing_of_its_terminal() {
    let command = "touch started; sleep 1.5; touch finished";
    let (mut run, dir, _server) = start(true, true, &["run-job", "work"], command).await;
    send("-HUP", &run);
    let status = tokio::time::timeout(Duration::from_secs(30), run.wait())
        .await
        .expect("it ends")
        .expect("it is waited for");
    assert_eq!(status.code(), Some(0));
    assert!(dir.path().join("finished").exists());
}
