//! What the chat does with a turn that was stopped, or that cannot be
//! saved, through the real binary on a real terminal.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use mock_llm::{MockServer, Round};
use serde_json::json;
use std::path::Path;
use std::time::Duration;
use tempfile::TempDir;
use terminal::{fill_the_disk, on_a_terminal, words, Then};

const CTRL_D: Then = Then::Press(b"\x04");

fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config =
        server.provider_toml("local", "scripted") + "\n[persistence]\ndb_path = \"chats.db\"\n";
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

fn chat(dir: &Path) -> tokio::process::Command {
    let mut chat = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    chat.current_dir(dir)
        .arg("--config")
        .arg(dir.join("acton-ai.toml"))
        .args(["chat", "--session", "saved"])
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .env("ACTON_AI_CHAT_UI", "pinned")
        .kill_on_drop(true);
    chat
}

#[tokio::test]
async fn a_stopped_answer_is_there_when_the_chat_is_opened_again_and_can_be_retried() {
    let long = "alpha beta gamma delta epsilon zeta eta theta iota kappa";
    let server = MockServer::start(vec![
        Round::text_by_word(long).paced(Duration::from_millis(400)),
        Round::text("The whole answer."),
    ])
    .await;
    let dir = project(&server);
    let mut first = chat(dir.path());
    first.arg("--create");
    on_a_terminal(
        first,
        &[
            (&["Message the model"], Then::Enter("count for me")),
            (&["gamma"], Then::Press(b"\x1b")),
            (&["stopped"], CTRL_D),
        ],
    )
    .await;

    let drawn = on_a_terminal(
        chat(dir.path()),
        &[
            (
                &["Message the model", "count for me"],
                Then::Enter("/retry"),
            ),
            (&["The whole answer.", "tokens"], CTRL_D),
        ],
    )
    .await;
    // What there was of the answer stays on one row, as it was written.
    let shown = words(&drawn);
    // A chat that ended as it should has nothing in the log to look at.
    assert!(!shown.contains("written to"), "{shown}");
    assert!(shown.contains("alpha beta gamma"), "{shown}");
    let requests = server.requests();
    assert_eq!(requests.len(), 2, "opening the chat sends nothing");
    let sent = requests[1]["messages"].to_string();
    assert_eq!(sent.matches("count for me").count(), 1, "{sent}");
}

#[tokio::test]
async fn a_chat_that_cannot_be_saved_stays_open_and_says_what_is_lost_on_leaving() {
    let server = MockServer::start(vec![
        Round::text("One."),
        Round::text("Two."),
        Round::text("Three."),
    ])
    .await;
    let dir = project(&server);
    let mut first = chat(dir.path());
    first.arg("--create");
    on_a_terminal(
        first,
        &[
            (&["Message the model"], Then::Enter("first question")),
            (&["One.", "tokens"], CTRL_D),
        ],
    )
    .await;
    fill_the_disk(&dir.path().join("chats.db")).await;

    let drawn = on_a_terminal(
        chat(dir.path()),
        &[
            (&["Message the model"], Then::Enter("second question")),
            (&["Two.", "Not saved yet"], Then::Enter("third question")),
            (&["Three."], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    let left = shown.rsplit("failed to save the turn").next().unwrap();
    assert!(shown.contains("failed to save the turn"), "{shown}");
    assert!(left.contains("the disk is full"), "{left}");
    for question in ["second question", "third question"] {
        assert!(left.contains(question), "{left}");
    }
}

/// Escape at a question says no to the call. The turn goes on with that, and
/// the next call that needs a yes is asked about like the first.
#[tokio::test]
async fn escape_at_a_question_says_no_and_the_next_call_is_asked_about() {
    let write = |name: &str| json!({ "path": name, "content": "made" });
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "write_file", write("one.txt")),
        Round::text("Not written."),
        Round::tool_call("call_2", "write_file", write("two.txt")),
        Round::text("It is there."),
    ])
    .await;
    let dir = project(&server);
    let mut chat = chat(dir.path());
    chat.arg("--create");
    on_a_terminal(
        chat,
        &[
            (&["Message the model"], Then::Enter("make one")),
            // A key counts once the question has been there for a moment.
            (&["one.txt"], Then::Answer(b"\x1b")),
            (&["Not written."], Then::Enter("make two")),
            (&["two.txt"], Then::Answer(b"y")),
            (&["It is there."], CTRL_D),
        ],
    )
    .await;
    assert!(!dir.path().join("one.txt").exists());
    assert!(dir.path().join("two.txt").exists());
}

/// Somebody closes the terminal's window with a message half written.
#[tokio::test]
async fn a_half_written_message_is_in_the_box_when_the_chat_is_opened_again() {
    let server = MockServer::start(vec![Round::text("The answer.")]).await;
    let dir = project(&server);
    let mut first = chat(dir.path());
    first.arg("--create");
    on_a_terminal(
        first,
        &[
            (&["Message the model"], Then::Press(b"why does the bu")),
            (&["why does the bu"], Then::Terminate),
        ],
    )
    .await;

    let drawn = on_a_terminal(
        chat(dir.path()),
        &[
            (
                &["why does the bu", "is back in the box"],
                Then::Press(b"ild fail?"),
            ),
            (&["why does the build fail?"], Then::Press(b"\r")),
            (&["The answer.", "tokens"], CTRL_D),
        ],
    )
    .await;
    let requests = server.requests();
    assert_eq!(requests.len(), 1, "{}", words(&drawn));
    let sent = requests[0]["messages"].to_string();
    assert!(sent.contains("why does the build fail?"), "{sent}");

    // It was sent, so the box is empty the next time.
    let drawn = on_a_terminal(chat(dir.path()), &[(&["Message the model"], CTRL_D)]).await;
    assert!(!drawn.contains("back in the box"), "{}", words(&drawn));
}
