//! A command that is no longer waited for ends with everything it started,
//! and one that finishes keeps what it left running.
//!
//! Each command would create a file a moment later if a part of it survived.

#![cfg(unix)] // every case drives a POSIX bash

use std::future::Future;
use std::path::Path;
use std::time::Duration;

use acton_ai::tools::builtins::BashTool;
use acton_ai::tools::sandbox::{
    HardeningMode, ProcessSandboxConfig, ProcessSandboxFactory, SandboxFactory,
};
use acton_ai::tools::ToolExecutorTrait;
use serde_json::{json, Value};

/// How long a survivor waits before it leaves its file.
const LATER: &str = "1.5";

/// Long enough for a survivor to have left its file.
const LONG_ENOUGH: Duration = Duration::from_secs(3);

/// Commands whose second half runs in different places: the shell itself,
/// its child, the background, and a process group of its own.
fn commands(started: &Path, survived: &Path) -> Vec<(&'static str, String)> {
    let started = started.display();
    let survived = survived.display();
    let late = format!("sleep {LATER}; touch {survived}");
    let mut commands = vec![
        ("the shell", format!("touch {started}; {late}")),
        (
            "a child",
            format!("touch {started}; bash -c '{late}'; true"),
        ),
        (
            "the background",
            format!("({late}) & touch {started}; sleep 20"),
        ),
        (
            "the background, with its output elsewhere",
            format!("({late}) >/dev/null 2>&1 & touch {started}; sleep 20"),
        ),
    ];
    if cfg!(target_os = "linux") {
        // `timeout` moves itself and its command to a new process group.
        commands.push((
            "a group of its own",
            format!("touch {started}; timeout 20 bash -c '{late}'; true"),
        ));
        commands.push((
            "a job of its own",
            format!("set -m; (touch {started}; {late}) & wait"),
        ));
    }
    commands
}

async fn appears(path: &Path) {
    for _ in 0..200 {
        if path.exists() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the command never started");
}

/// Runs each command, stops waiting once it is under way, and checks that
/// nothing of it was left.
async fn stopping_ends<F, Fut>(run: F)
where
    F: Fn(Value) -> Fut,
    Fut: Future<Output = ()> + Send + 'static,
{
    let dir = tempfile::tempdir().expect("a directory");
    let mut survivors = Vec::new();
    for (index, _) in commands(dir.path(), dir.path()).iter().enumerate() {
        let started = dir.path().join(format!("started-{index}"));
        let survived = dir.path().join(format!("survived-{index}"));
        let (part, command) = commands(&started, &survived).swap_remove(index);
        let running = tokio::spawn(run(json!({ "command": command })));
        appears(&started).await;
        running.abort();
        assert!(running.await.is_err_and(|error| error.is_cancelled()));
        survivors.push((part, survived));
    }
    tokio::time::sleep(LONG_ENOUGH).await;
    for (part, survived) in survivors {
        assert!(!survived.exists(), "{part} went on after the stop");
    }
}

/// Runs each command into the time limit `run` has, and checks that nothing
/// of it was left.
async fn a_time_limit_ends<F, Fut>(run: F)
where
    F: Fn(Value) -> Fut,
    Fut: Future<Output = Result<Value, String>>,
{
    let dir = tempfile::tempdir().expect("a directory");
    let mut survivors = Vec::new();
    for (index, _) in commands(dir.path(), dir.path()).iter().enumerate() {
        let started = dir.path().join(format!("started-{index}"));
        let survived = dir.path().join(format!("survived-{index}"));
        let (part, command) = commands(&started, &survived).swap_remove(index);
        let ended = run(json!({ "command": command, "timeout": 1 })).await;
        assert!(ended.is_err(), "{part} should have run out of time");
        assert!(started.exists(), "{part} never started");
        survivors.push((part, survived));
    }
    tokio::time::sleep(LONG_ENOUGH).await;
    for (part, survived) in survivors {
        assert!(!survived.exists(), "{part} went on after the time limit");
    }
}

/// Runs a command that leaves something running and finishes, and checks
/// that what it left was not stopped.
async fn finishing_keeps_the_background<Fut>(run: impl FnOnce(Value) -> Fut)
where
    Fut: Future<Output = Result<Value, String>>,
{
    let dir = tempfile::tempdir().expect("a directory");
    let kept = dir.path().join("kept");
    let command = format!(
        "(sleep 1; touch {}) >/dev/null 2>&1 & echo ready",
        kept.display()
    );
    let result = run(json!({ "command": command }))
        .await
        .expect("it finishes");
    assert_eq!(result["stdout"], "ready\n");
    assert!(!kept.exists(), "the command should not wait for it");
    appears(&kept).await;
}

async fn unsandboxed(args: Value) -> Result<Value, String> {
    BashTool::new()
        .execute(args)
        .await
        .map_err(|error| error.to_string())
}

/// In the sandbox, whose own limit is `limit`.
async fn sandboxed_within(limit: Duration, args: Value) -> Result<Value, String> {
    let config = ProcessSandboxConfig::new()
        .with_timeout(limit)
        // Hardening confines the child to its own directory, where these
        // commands do not leave their files.
        .with_hardening(HardeningMode::Off);
    let exe = env!("CARGO_BIN_EXE_acton-ai").into();
    let sandbox = ProcessSandboxFactory::with_exe(exe, config)
        .expect("a factory")
        .create()
        .await
        .expect("a sandbox");
    sandbox
        .execute("bash", args)
        .await
        .map_err(|error| error.to_string())
}

async fn sandboxed(args: Value) -> Result<Value, String> {
    sandboxed_within(Duration::from_secs(30), args).await
}

#[tokio::test]
async fn a_stopped_command_ends_with_everything_it_started() {
    stopping_ends(|args| async { drop(unsandboxed(args).await) }).await;
}

#[tokio::test]
async fn a_stopped_sandboxed_command_ends_with_everything_it_started() {
    stopping_ends(|args| async { drop(sandboxed(args).await) }).await;
}

#[tokio::test]
async fn a_command_out_of_time_ends_with_everything_it_started() {
    a_time_limit_ends(unsandboxed).await;
}

#[tokio::test]
async fn a_sandboxed_command_out_of_time_ends_with_everything_it_started() {
    a_time_limit_ends(sandboxed).await;
}

#[tokio::test]
async fn a_sandbox_out_of_time_ends_with_everything_it_started() {
    a_time_limit_ends(|mut args| {
        // Leaves the limit to the sandbox instead of the tool.
        args["timeout"] = json!(60);
        sandboxed_within(Duration::from_secs(1), args)
    })
    .await;
}

#[tokio::test]
async fn a_finished_command_keeps_what_it_left_running() {
    finishing_keeps_the_background(unsandboxed).await;
}

#[tokio::test]
async fn a_finished_sandboxed_command_keeps_what_it_left_running() {
    finishing_keeps_the_background(sandboxed).await;
}

/// Reading one stream to its end before the other would leave this command
/// waiting for its output to be read until the time limit.
#[tokio::test]
async fn a_command_can_fill_its_error_output_first() {
    let result = unsandboxed(json!({
        "command": "head -c 300000 /dev/zero | tr '\\0' x >&2; echo done",
        "timeout": 10,
    }))
    .await
    .expect("it finishes");
    assert_eq!(result["stdout"], "done\n");
}
