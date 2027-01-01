//! A program that is killed leaves no command of its sandbox behind.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use acton_sandbox::{ProcessSandbox, ProcessSandboxConfig};
use serde_json::json;

/// Set for this program's own tests, started once more, to be the one that
/// is killed. It names the folder to work in.
const WORKS_IN: &str = "ACTON_AI_TEST_WORKS_IN";

/// Where a letter more is written every moment: in the background, in a
/// process group of its own, and by the command itself.
const FILES: [&str; 3] = ["behind", "apart", "front"];

const WRITES: &str = "each() { while :; do printf x >> $1; sleep 0.05; done; }; \
                      export -f each; each behind & \
                      timeout 60 bash -c 'each apart' & \
                      each front";

/// Not a test by itself: the program that the other one kills.
#[tokio::test]
async fn the_program_that_is_killed() {
    let Some(folder) = std::env::var_os(WORKS_IN) else {
        return;
    };
    let runner = PathBuf::from(env!("CARGO_BIN_EXE_acton-ai"));
    let config = ProcessSandboxConfig {
        timeout: Duration::from_secs(60),
        ..ProcessSandboxConfig::default()
    };
    let sandbox = ProcessSandbox::new(runner, config);
    let asked = json!({ "command": WRITES, "timeout": 60 });
    let ended = sandbox.execute_in(Some(Path::new(&folder)), "bash", asked);
    panic!("it ended by itself: {:?}", ended.await);
}

#[test]
fn a_command_ends_with_the_program_that_was_killed() {
    let dir = tempfile::tempdir().expect("a folder");
    let mut program = Command::new(std::env::current_exe().expect("this program"))
        .args(["--exact", "the_program_that_is_killed"])
        .env(WORKS_IN, dir.path())
        .stdout(Stdio::null())
        .spawn()
        .expect("started");
    let written = |name: &str| std::fs::metadata(dir.path().join(name)).map_or(0, |it| it.len());
    let all = || FILES.map(written);
    let since = Instant::now();
    while all().iter().any(|letters| *letters < 3) {
        assert_eq!(program.try_wait().expect("known"), None, "it ended");
        assert!(since.elapsed() < Duration::from_secs(30), "nothing runs");
        std::thread::sleep(Duration::from_millis(20));
    }
    // On Unix this is `kill -9`.
    program.kill().expect("killed");
    program.wait().expect("gone");

    std::thread::sleep(Duration::from_millis(700));
    let then = all();
    std::thread::sleep(Duration::from_millis(700));
    assert_eq!(all(), then, "a command goes on");
}
