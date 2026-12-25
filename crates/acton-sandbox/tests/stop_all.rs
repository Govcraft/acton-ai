//! `stop_all` closes the whole process to new commands, so it has a test
//! program of its own.
#![cfg(unix)]

use acton_sandbox::{stop_all, RunningCommand};
use std::io::ErrorKind;
use std::path::Path;
use std::time::Duration;
use tokio::process::Command;

fn shell(script: &str, dir: &Path) -> Command {
    let mut command = Command::new("sh");
    command.args(["-c", script]).current_dir(dir);
    command
}

#[tokio::test]
async fn stops_what_runs_and_lets_nothing_start_but_keeps_what_was_left_running() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let finished = RunningCommand::spawn(&mut shell("(sleep 1; touch kept) &", dir.path()))
        .expect("sh starts");
    finished.finish().await.expect("it finishes");
    let running = RunningCommand::spawn(&mut shell(
        "(sleep 1; touch late) & sleep 1; touch late",
        dir.path(),
    ))
    .expect("sh starts");

    stop_all();
    let after = RunningCommand::spawn(&mut shell("touch late", dir.path()));
    assert!(after.is_err_and(|error| error.kind() == ErrorKind::Interrupted));

    tokio::time::sleep(Duration::from_secs(3)).await;
    assert!(!dir.path().join("late").exists(), "a command went on");
    assert!(
        dir.path().join("kept").exists(),
        "a finished one was stopped"
    );
    drop(running);
}
