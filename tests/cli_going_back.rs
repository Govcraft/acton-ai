//! `/back` through the real binary on a real terminal: the conversation and
//! the files go back, the chat goes on in the same window, and the files
//! can be had again.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use mock_llm::{MockServer, Round};
use serde_json::json;
use std::path::Path;
use tempfile::TempDir;
use terminal::{on_a_terminal, words, Then};

const CTRL_D: Then = Then::Press(b"\x04");
const ENTER: Then = Then::Press(b"\r");
const ESC: Then = Then::Press(b"\x1b");
const UP: Then = Then::Press(b"\x1b[A");

fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config =
        server.provider_toml("local", "scripted") + "\n[persistence]\ndb_path = \"chats.db\"\n";
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

fn command(dir: &Path) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    command
        .current_dir(dir)
        .arg("--config")
        .arg(dir.join("acton-ai.toml"))
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .env("ACTON_AI_CHAT_UI", "pinned")
        .kill_on_drop(true);
    command
}

fn new_chat(dir: &Path) -> tokio::process::Command {
    let mut chat = command(dir);
    chat.args(["chat", "--session", "saved", "--create"]);
    chat
}

fn write_one() -> Round {
    let one = json!({ "path": "one.txt", "content": "made" });
    Round::tool_call("call_1", "write_file", one)
}

#[tokio::test]
async fn the_chat_goes_on_from_the_earlier_message_with_the_files_as_they_were() {
    let server = MockServer::start(vec![
        write_one(),
        Round::text("Written."),
        Round::text("Second answer."),
        Round::text("Third answer."),
    ])
    .await;
    let dir = project(&server);
    let drawn = on_a_terminal(
        new_chat(dir.path()),
        &[
            (&["Message the model"], Then::Enter("make one")),
            (&["one.txt", " 1s"], Then::Press(b"y")),
            (&["Written.", "recorded"], Then::Enter("and then two")),
            (
                &["Second answer."],
                Then::Enter("/settings temperature 0.3 --session"),
            ),
            (&["0.3"], Then::Enter("/settings approval deny --session")),
            (&["refuses changes"], Then::Enter("/back")),
            // The last message is marked, and the one before is below it.
            (&["Go back to before"], Then::Press(b"\x1b[B")),
            (&["Go back to before", "make one"], ENTER),
            // Both the conversation and the files.
            (&["both"], Then::Press(b"\x1b[B\x1b[B")),
            (&["both"], ENTER),
            (
                &["The conversation went back.", "1 file put back."],
                // The message is in the box again, to be changed.
                Then::Enter(" more"),
            ),
            (&["Third answer."], CTRL_D),
        ],
    )
    .await;
    let shown = words(&drawn);
    assert!(shown.contains("saved-before-"), "{shown}");
    let (_, after) = shown
        .rsplit_once("The conversation went back.")
        .expect("it says so");
    assert!(after.contains("refuses changes"), "{after}");
    assert!(!after.contains("asks before changes"), "{after}");
    assert!(!dir.path().join("one.txt").exists());

    let requests = server.requests();
    let last = requests.last().expect("four were sent");
    // What was chosen in this chat still counts.
    assert_eq!(last["temperature"].to_string(), "0.3");
    let sent = last["messages"].to_string();
    assert!(sent.contains("make one more"), "{sent}");
    assert!(!sent.contains("and then two"), "{sent}");
    assert!(!sent.contains("Written."), "{sent}");

    // The up arrow still has what was typed before.
    let typed = std::fs::read_dir(dir.path().join("typed")).expect("it is kept");
    let typed: Vec<String> = typed
        .map(|file| std::fs::read_to_string(file.expect("it is there").path()).expect("it reads"))
        .collect();
    assert_eq!(typed.len(), 2);
    assert!(typed.iter().all(|kept| kept.contains("and then two")));
    let went_on = typed.iter().filter(|kept| kept.contains("make one more"));
    assert_eq!(went_on.count(), 1);

    // All that was said is still there.
    let listed = command(dir.path()).args(["session", "list"]).output();
    let listed = listed.await.expect("the sessions are listed").stdout;
    let listed = String::from_utf8_lossy(&listed);
    assert!(listed.contains("saved-before-"), "{listed}");
}

#[tokio::test]
async fn escape_twice_opens_the_list_and_files_that_went_back_can_be_had_again() {
    let server = MockServer::start(vec![write_one(), Round::text("Written.")]).await;
    let dir = project(&server);
    let drawn = on_a_terminal(
        new_chat(dir.path()),
        &[
            (&["Message the model"], Then::Enter("make one")),
            (&["one.txt", " 1s"], Then::Press(b"y")),
            (&["Written.", "recorded"], ESC),
            (&["Press Esc again"], ESC),
            (&["Go back to before", "make one"], ENTER),
            // Only the files.
            (&["both"], Then::Press(b"\x1b[B")),
            (&["both"], ENTER),
            (&["1 file put back.", "removed"], Then::Enter("/back")),
            (&["have the files again"], UP),
            (&["have the files again"], ENTER),
            (&["as before the last going back."], CTRL_D),
        ],
    )
    .await;
    assert!(dir.path().join("one.txt").exists(), "{}", words(&drawn));
    assert_eq!(server.requests().len(), 2, "going back sends nothing");
}

#[tokio::test]
async fn files_that_went_back_with_the_conversation_can_be_had_again() {
    let server = MockServer::start(vec![write_one(), Round::text("Written.")]).await;
    let dir = project(&server);
    let drawn = on_a_terminal(
        new_chat(dir.path()),
        &[
            (&["Message the model"], Then::Enter("make one")),
            (&["one.txt", " 1s"], Then::Press(b"y")),
            (&["Written.", "recorded"], Then::Enter("/back")),
            (&["Go back to before", "make one"], ENTER),
            (&["both"], Then::Press(b"\x1b[B\x1b[B")),
            (&["both"], ENTER),
            // The message is in the box again. Ctrl+C takes it out.
            (
                &["The conversation went back.", "1 file put back."],
                Then::Press(b"\x03"),
            ),
            (&["1 file put back."], Then::Enter("/back")),
            // The chat begins anew, so this is all there is to choose.
            (&["have the files again"], ENTER),
            (&["as before the last going back."], CTRL_D),
        ],
    )
    .await;
    assert!(dir.path().join("one.txt").exists(), "{}", words(&drawn));
    assert_eq!(server.requests().len(), 2, "going back sends nothing");
}

/// The chat that is opened again has the settings tool too, and a change the
/// model proposes there is put to the person.
#[tokio::test]
async fn after_going_back_the_model_still_reads_the_settings_and_proposes_a_change() {
    let propose = json!({ "setting": "effort", "value": "medium", "reason": "It is hard." });
    let server = MockServer::start(vec![
        Round::text("First answer."),
        Round::tool_call("call_1", "acton_settings", json!({})),
        Round::tool_call("call_2", "acton_settings", json!({ "propose": propose })),
        Round::text("Changed."),
        Round::text("With care."),
    ])
    .await;
    let dir = project(&server);
    let drawn = on_a_terminal(
        new_chat(dir.path()),
        &[
            (&["Message the model"], Then::Enter("think")),
            (&["First answer.", "recorded"], Then::Enter("/back")),
            (&["Go back to before"], ENTER),
            (&["comes back into the box"], ENTER),
            (&["The conversation went back."], Then::Enter(" harder")),
            (&["It is hard.", " 1s"], Then::Press(b"y")),
            (&["Changed."], Then::Enter("and now")),
            (&["With care."], CTRL_D),
        ],
    )
    .await;
    let requests = server.requests();
    assert_eq!(requests.len(), 5, "{}", words(&drawn));
    let read = requests[2]["messages"].to_string();
    assert!(read.contains("reasoning effort"), "{read}");
    assert_eq!(requests[4]["reasoning_effort"].as_str(), Some("medium"));
}
