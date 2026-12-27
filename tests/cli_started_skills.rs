//! `/name` starts a skill, through the real binary: on both screens of the
//! chat, with `chat -m`, and in a chat that is opened again.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use mock_llm::{MockServer, Round};
use std::path::Path;
use std::process::Stdio;
use tempfile::TempDir;
use terminal::{at_a_prompt, on_a_terminal, words, Then};

const CTRL_D: Then = Then::Press(b"\x04");
const CTRL_O: Then = Then::Press(b"\x0f");
const ENTER: Then = Then::Press(b"\r");

/// A folder with two skills, one of them called like a command of the chat.
fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let skills = [
        (
            "release-notes",
            "Write the notes of $0.\n\nKeep them brief.",
        ),
        ("clear", "Clear the desk of !`date`."),
    ];
    for (name, text) in skills {
        let folder = dir.path().join("skills").join(name);
        std::fs::create_dir_all(&folder).expect("the folder is made");
        let file = format!("---\nname: {name}\ndescription: About {name}\n---\n{text}\n");
        std::fs::write(folder.join("SKILL.md"), file).expect("the skill is written");
    }
    let config = format!(
        "default_provider = \"local\"\n{}\n[skills]\npaths = [\"skills\"]\n\
         [persistence]\ndb_path = \"chats.db\"\n",
        server.provider_toml("local", "scripted")
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

fn chat(dir: &Path, args: &[&str]) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    command
        .current_dir(dir)
        .arg("--config")
        .arg(dir.join("acton-ai.toml"))
        .args(["chat", "--create", "--session", "saved"])
        .args(args)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    command
}

fn on(dir: &Path, screen: &str) -> tokio::process::Command {
    let mut command = chat(dir, &[]);
    command.env("ACTON_AI_CHAT_UI", screen);
    command
}

/// What the person's last message was in the request sent `at` that place.
fn asked(server: &MockServer, at: usize) -> String {
    let requests = server.requests();
    let messages = requests[at]["messages"].as_array().expect("messages");
    let last = messages.iter().rev().find(|said| said["role"] == "user");
    let last = last.expect("a message of the person");
    last["content"].as_str().expect("text").to_string()
}

#[tokio::test]
async fn a_skill_is_offered_sent_shown_and_shown_again_when_the_chat_is_reopened() {
    let server = MockServer::start(vec![
        Round::text("Notes are written."),
        Round::text("The desk is clear."),
    ])
    .await;
    let dir = project(&server);
    let drawn = on_a_terminal(
        on(dir.path(), "pinned"),
        &[
            (&["Message the model"], Then::Press(b"/rel")),
            // Tab completes the name.
            (&["About release-notes"], Then::Press(b"\t v1.2")),
            (&["/release-notes v1.2"], ENTER),
            (&["Notes are written.", "recorded"], CTRL_O),
            // Esc right before a `/` would be read as one key with it.
            (&["Keep them brief."], Then::Press(b"q")),
            (&["Message the model"], Then::Enter("/skill:clear")),
            (&["The desk is clear."], Then::Enter("/skill:nothing")),
            (&["There is no skill nothing."], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert!(shown.contains("skill release-notes · 3 lines"), "{shown}");
    assert!(shown.contains("the model reads them as text"), "{shown}");
    assert_eq!(server.requests().len(), 2, "{shown}");
    let first = asked(&server, 0);
    assert!(
        first.contains("Write the notes of v1.2.\n\nKeep them brief."),
        "{first}"
    );
    assert!(first.contains("/release-notes v1.2"), "{first}");
    assert!(asked(&server, 1).contains("Clear the desk of !`date`."));

    let drawn = on_a_terminal(on(dir.path(), "pinned"), &[(&["resumed"], CTRL_D)]).await;
    let shown = words(&drawn);
    assert!(shown.contains("/skill:clear"), "{shown}");
    assert!(shown.contains("skill clear · 1 line"), "{shown}");
    assert!(!shown.contains("Clear the desk"), "{shown}");
}

#[tokio::test]
async fn the_line_prompt_starts_a_skill_too() {
    let server = MockServer::start(vec![Round::text("Notes are written.")]).await;
    let dir = project(&server);
    let drawn = at_a_prompt(
        on(dir.path(), "classic"),
        &[
            (&["You"], Then::Enter("/release-notes v2")),
            (&["Notes are written."], Then::Enter("/exit")),
        ],
    )
    .await;
    assert_eq!(server.requests().len(), 1, "{}", words(&drawn));
    assert!(asked(&server, 0).contains("Write the notes of v2."));
}

#[tokio::test]
async fn one_message_starts_a_skill_and_leaves_any_other_path_alone() {
    let server = MockServer::start(vec![Round::text("One."), Round::text("Two.")]).await;
    let dir = project(&server);
    for message in ["/release-notes v3", "/etc/hosts holds what?"] {
        let mut command = chat(dir.path(), &["-m", message]);
        let done = command.output().await.expect("the program runs");
        assert!(done.status.success(), "{done:?}");
    }
    assert!(asked(&server, 0).contains("Write the notes of v3."));
    assert_eq!(asked(&server, 1), "/etc/hosts holds what?");
}
