//! Several runs started at the same moment share one session database.
//!
//! An eval starts many processes together. Each opens the database, and the
//! first ones find it empty and set the schema up. SQLite lets one process
//! write at a time, so the others have to wait their turn; before they did,
//! about one start in twelve failed with "database is locked".
pub mod mock_llm;

use mock_llm::{provider_toml, MockServer, Round};
use std::path::Path;
use std::process::{Output, Stdio};

/// More starts than a container has cores, so they really do overlap.
const STARTS: usize = 16;

fn fixture(settings: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("acton-ai.toml"), settings).unwrap();
    root
}

/// Starts the command now and returns the wait for it, so that a batch of
/// these is a batch of processes already running side by side.
fn invoke(root: &Path, args: &[&str]) -> impl std::future::Future<Output = Output> {
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    command
        // The session database goes next to a config named this way, so the
        // test owns it wherever the platform keeps its data directory.
        .current_dir(root)
        .args(["--config", "acton-ai.toml"])
        .args(args)
        .env_remove("ACTON_PROVIDER")
        .env_remove("ACTON_SESSION")
        .env("OPENAI_API_KEY", "test-key")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let child = command.spawn().expect("the command starts");
    async move { child.wait_with_output().await.expect("the command ends") }
}

fn failures(outputs: &[Output]) -> Vec<String> {
    outputs
        .iter()
        .filter(|output| !output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stderr).into_owned())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn commands_started_together_against_a_new_database_all_succeed() {
    let root = fixture("");

    let runs = (0..STARTS).map(|_| invoke(root.path(), &["session", "list"]));
    let outputs = futures::future::join_all(runs).await;

    let failed = failures(&outputs);
    assert!(
        failed.is_empty(),
        "{} of {STARTS} failed: {failed:#?}",
        failed.len()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn chats_started_together_against_a_new_database_all_answer_and_are_all_saved() {
    let server = MockServer::start(vec![Round::text("ok"); STARTS]).await;
    let root = fixture(&format!(
        "default_provider = \"mock\"\n{}",
        provider_toml("mock", &server, "test-model")
    ));

    let names: Vec<String> = (0..STARTS).map(|number| format!("run-{number}")).collect();
    let runs = names.iter().map(|name| {
        invoke(
            root.path(),
            &["chat", "--session", name, "--create", "-m", "hello"],
        )
    });
    let outputs = futures::future::join_all(runs).await;

    let failed = failures(&outputs);
    assert!(
        failed.is_empty(),
        "{} of {STARTS} failed: {failed:#?}",
        failed.len()
    );

    // Every run wrote its question and its answer, none on top of another.
    let listed = invoke(root.path(), &["--json", "session", "list"]).await;
    assert!(listed.status.success(), "{listed:?}");
    let sessions: serde_json::Value = serde_json::from_slice(&listed.stdout).unwrap();
    let sessions = sessions.as_array().expect("a list of sessions");
    assert_eq!(sessions.len(), STARTS, "{sessions:#?}");
    for session in sessions {
        assert_eq!(session["message_count"], 2, "{session:#?}");
    }
}
