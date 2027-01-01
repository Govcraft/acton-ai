//! `acton-ai chat` keeps the files its tools change, and closes what it
//! keeps to those tools.

mod mock_llm;

use mock_llm::{provider_toml, MockServer, Round};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

/// A project with its configuration, chosen by name, so that the session
/// database is in the project too.
fn project(server: &MockServer, cli: &str) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = provider_toml("local", server, "scripted");
    let config = format!("default_provider = \"local\"\n{config}\n[cli]\n{cli}\n");
    std::fs::write(dir.path().join("setup.toml"), config).expect("config is written");
    std::fs::write(dir.path().join("a.txt"), "one").expect("a file");
    dir
}

async fn acton(dir: &Path, args: &[&str]) -> String {
    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .args(["--config", "setup.toml"])
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env("HOME", dir.join("home"))
        .env("XDG_CONFIG_HOME", dir.join("home/.config"))
        .env("XDG_DATA_HOME", dir.join("home/.data"))
        .stdin(std::process::Stdio::null())
        .output()
        .await
        .expect("it runs");
    let said = String::from_utf8_lossy(&output.stdout).to_string();
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{said}\n{errors}");
    format!("{said}{errors}")
}

async fn chat(dir: &Path) -> String {
    let asks = ["--session", "work", "--create", "-m", "go"];
    let mut args = vec!["chat", "--approval", "auto"];
    args.extend(asks);
    acton(dir, &args).await
}

fn tool(name: &str, arguments: Value) -> Round {
    Round::tool_call("call_1", name, arguments)
}

/// The contents that are kept, for every conversation.
fn kept(dir: &Path) -> Vec<String> {
    let folders = |path: PathBuf| std::fs::read_dir(path).into_iter().flatten().flatten();
    folders(dir.join("kept"))
        .flat_map(|chat| folders(chat.path().join("contents")))
        .map(|file| std::fs::read_to_string(file.path()).expect("it is readable"))
        .collect()
}

#[tokio::test]
async fn a_chat_keeps_what_it_changes_until_the_session_is_deleted() {
    let edit = json!({"path": "a.txt", "old_string": "one", "new_string": "two"});
    let server = MockServer::start(vec![tool("edit_file", edit), Round::text("done")]).await;
    let dir = project(&server, "");

    chat(dir.path()).await;

    let now = std::fs::read_to_string(dir.path().join("a.txt")).expect("it is there");
    assert_eq!(now, "two");
    assert_eq!(kept(dir.path()), ["one"]);

    let deleted = acton(dir.path(), &["session", "delete", "work", "--force"]).await;

    assert!(
        deleted.contains("So are the copies of the files its tools changed."),
        "{deleted}"
    );
    let left = std::fs::read_dir(dir.path().join("kept")).map_or(0, Iterator::count);
    assert_eq!(left, 0);
}

#[tokio::test]
async fn a_chat_that_is_told_not_to_keeps_nothing() {
    let edit = json!({"path": "a.txt", "old_string": "one", "new_string": "two"});
    let server = MockServer::start(vec![tool("edit_file", edit), Round::text("done")]).await;
    let dir = project(&server, "keep_changes = false");

    chat(dir.path()).await;

    assert!(!dir.path().join("kept").exists());
}

#[tokio::test]
async fn a_database_in_the_project_is_closed_to_the_tools_and_the_project_is_not() {
    let read = |path: &str| tool("read_file", json!({"path": path}));
    let write = |path: &str| tool("write_file", json!({"path": path, "content": "x"}));
    let server = MockServer::start(vec![
        read("acton-ai.db"),
        write("kept/x.txt"),
        write("typed/index.ts"),
        read("a.txt"),
        Round::text("done"),
    ])
    .await;
    let dir = project(&server, "");
    // The project's own folder has the name of one of the command's.
    std::fs::create_dir(dir.path().join("typed")).expect("a folder");
    std::fs::write(dir.path().join("typed/other.ts"), "").expect("a file");

    chat(dir.path()).await;

    let requests = server.requests();
    let last = requests.last().expect("a request");
    let results: Vec<&str> = last["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter(|message| message["role"] == "tool")
        .filter_map(|message| message["content"].as_str())
        .collect();
    assert!(dir.path().join("acton-ai.db").exists());
    assert!(results[0].contains("private folder"), "{results:?}");
    assert!(!dir.path().join("kept/x.txt").exists(), "{results:?}");
    assert!(dir.path().join("typed/index.ts").exists(), "{results:?}");
    assert!(results[3].contains("one"), "{results:?}");
}

/// With the sandbox on, the tool runs in a process of its own, and has to
/// hear what the chat knows all the same.
#[tokio::test]
async fn a_chat_does_not_replace_a_file_that_it_has_not_read() {
    let write = |path: &str| tool("write_file", json!({"path": path, "content": "new"}));
    for sandbox in ["", "\n[sandbox]\nhardening = \"besteffort\"\n"] {
        let server = MockServer::start(vec![
            write("a.txt"),
            tool("read_file", json!({"path": "a.txt"})),
            write("a.txt"),
            write("a.txt"),
            Round::text("done"),
        ])
        .await;
        let dir = project(&server, sandbox);

        chat(dir.path()).await;

        let requests = server.requests();
        let told = mock_llm::tool_results(requests.last().expect("a request"));
        assert!(told[0].contains("have not read it"), "{told:?}");
        assert!(told[2].contains("success"), "{told:?}");
        assert!(told[3].contains("success"), "{told:?}");
    }
}
