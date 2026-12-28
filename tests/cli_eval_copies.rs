//! `acton-ai eval --copy`, through the real binary: each trial works in a
//! fresh copy with the sandbox around its commands, the person's own files
//! stay as they are, and what a killed program leaves is cleared.
#![cfg(unix)]

mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tempfile::TempDir;
use tokio::process::Command;

/// A repository with a job that runs commands, one case for it, and a folder
/// of its own for temporary files.
async fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let work = dir.path().join("work");
    for folder in ["work", "tmp"] {
        std::fs::create_dir(dir.path().join(folder)).expect("made");
    }
    let config = format!(
        "[providers.local]\ntype = \"openai-compatible\"\nmodel = \"mock-model\"\n\
         base_url = \"{}\"\napi_key = \"sk-test\"\n\
         [jobs.support]\nsystem_prompt = \"Answer.\"\ntools = [\"bash\"]\n",
        server.base_url()
    );
    let case = json!({ "id": "one", "input": "Well?", "expect": { "contains": "yes" } });
    std::fs::write(work.join("acton-ai.toml"), config).expect("written");
    std::fs::write(work.join("cases.jsonl"), case.to_string()).expect("written");
    std::fs::write(work.join("notes.txt"), "as it was\n").expect("written");
    for arguments in [
        &["init", "--quiet"][..],
        &["add", "."],
        &["commit", "--quiet", "-m", "first"],
    ] {
        let git = Command::new("git")
            .current_dir(&work)
            .args(["-c", "user.name=A Person"])
            .args(["-c", "user.email=person@example.invalid"])
            .args(arguments)
            .status();
        assert!(git.await.expect("git runs").success());
    }
    dir
}

fn eval(dir: &Path, flags: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    command
        .current_dir(dir.join("work"))
        .args(["eval", "support", "--dataset", "cases.jsonl"])
        .args(flags)
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TMPDIR", dir.join("tmp"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    command
}

/// The folders with copies among the temporary files.
fn copies(dir: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(dir.join("tmp")).expect("it is there");
    let paths = entries.map(|entry| entry.expect("read").path());
    paths
        .filter(|path| path.to_string_lossy().contains("acton-ai-eval-"))
        .collect()
}

/// A command that reads all of git's history and changes a file, then a yes.
fn rounds() -> Vec<Round> {
    let command = "find .git/objects -type f -exec cat {} + > read.bin \
                   && echo 'a model was here' >> notes.txt";
    vec![
        Round::tool_call("call_1", "bash", json!({ "command": command })),
        Round::text("yes"),
    ]
}

#[tokio::test]
async fn each_trial_has_a_fresh_copy_with_its_history() {
    let server = MockServer::start_looping(rounds()).await;
    let dir = project(&server).await;
    let looks = "test -s read.bin && git log --format=%s | grep -qx first \
                 && test $(grep -c 'a model was here' notes.txt) = 1";
    let flags = ["--copy", "--trials", "3", "--grader", looks];

    let ran = eval(dir.path(), &flags).output().await.expect("it runs");

    let stderr = String::from_utf8_lossy(&ran.stderr);
    let stdout = String::from_utf8_lossy(&ran.stdout);
    let told = server.requests();
    assert_eq!(ran.status.code(), Some(0), "{stdout}{stderr}{told:#?}");
    let says = "each trial works in a fresh copy of the repository";
    assert!(stderr.contains(says), "{stderr}");
    let window = "Could not learn the context window";
    assert_eq!(stderr.matches(window).count(), 1, "{stderr}");
    // A small one takes no room worth a word.
    assert!(!stderr.contains("A copy takes"), "{stderr}");
    let notes = std::fs::read_to_string(dir.path().join("work/notes.txt"));
    assert_eq!(notes.expect("read"), "as it was\n");
    assert_eq!(copies(dir.path()), Vec::<PathBuf>::new());

    // Without copies the second trial finds what the first one did.
    let ran = eval(dir.path(), &flags[1..]).output().await;
    let ran = ran.expect("it runs");
    let stderr = String::from_utf8_lossy(&ran.stderr);
    assert_ne!(ran.status.code(), Some(0), "{stderr}");
    let says = "the trials work in your own files and see what earlier ones did there. With \
                --copy each starts from the same files";
    assert!(stderr.contains(says), "{stderr}");
}

#[tokio::test]
async fn the_next_evaluation_clears_what_a_killed_one_left() {
    let slow = Round::text_by_word(&"word ".repeat(100_000)).paced(Duration::from_millis(20));
    let server = MockServer::start([vec![slow], rounds()].concat()).await;
    let dir = project(&server).await;
    let mut killed = eval(dir.path(), &["--copy"]).spawn().expect("it runs");
    while server.request_count() == 0 {
        assert!(killed.try_wait().expect("it can be asked").is_none());
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    killed.kill().await.expect("it is killed");
    let left = copies(dir.path());
    assert_eq!(left.len(), 1, "{left:?}");

    let ran = eval(dir.path(), &["--copy"]).output().await;

    let ran = ran.expect("it runs");
    let stderr = String::from_utf8_lossy(&ran.stderr);
    assert_eq!(ran.status.code(), Some(0), "{stderr}");
    assert_eq!(copies(dir.path()), Vec::<PathBuf>::new());
}
