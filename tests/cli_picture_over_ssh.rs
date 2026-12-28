//! Ctrl+V in a chat that runs over SSH, through the real binary on a real
//! terminal: the terminal is asked for the picture on the person's clipboard
//! and sends it in between their keys.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use mock_llm::{MockServer, Round};
use serde_json::json;
use std::path::Path;
use tempfile::TempDir;
use terminal::{at_a_prompt, on_a_terminal, words, Then};

const CTRL_D: Then = Then::Press(b"\x04");
const CTRL_V: Then = Then::Press(b"\x16");

/// The start of the terminal's question, and what it wants in the second.
const ASKED: &str = "\x1b]5522;type=read:id=paste_";
const FOR_PNG: &str = "aW1hZ2UvcG5n\x1b\\";

fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        "default_provider = \"local\"\n{}\n[persistence]\ndb_path = \"chats.db\"\n",
        server.provider_toml("local", "scripted")
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

fn chat(dir: &Path) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    command
        .current_dir(dir)
        .arg("--config")
        .arg(dir.join("acton-ai.toml"))
        .args(["chat"])
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .env("SSH_CONNECTION", "10.0.0.2 50000 10.0.0.1 22")
        .env("ACTON_AI_CHAT_UI", "pinned")
        .kill_on_drop(true);
    command
}

/// One pixel, with enough behind it that it takes many packets.
fn picture() -> Vec<u8> {
    let pixel = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
    let mut png = STANDARD.decode(pixel).expect("it is base64");
    png.resize(300_000, 7);
    png
}

/// `data` as a terminal hands it over.
fn handed_over(kind: &str, data: &[u8]) -> String {
    let kind = STANDARD.encode(kind);
    let mut answer = "\x1b]5522;type=read:status=OK\x1b\\".to_string();
    for part in data.chunks(4096) {
        let part = STANDARD.encode(part);
        answer.push_str(&format!(
            "\x1b]5522;type=read:status=DATA:mime={kind};{part}\x1b\\"
        ));
    }
    answer.push_str("\x1b]5522;type=read:status=DONE\x1b\\");
    answer
}

/// The steps of a test live as long as it does.
fn press(keys: String) -> Then {
    Then::Press(Box::leak(keys.into_bytes().into_boxed_slice()))
}

type Steps = [(&'static [&'static str], Then)];

fn steps<const N: usize>(steps: [(&'static [&'static str], Then); N]) -> &'static Steps {
    Box::leak(Box::new(steps))
}

#[tokio::test]
async fn the_terminal_hands_over_the_picture() {
    let server = MockServer::start(vec![Round::text("A pixel.")]).await;
    let dir = project(&server);
    let kinds = handed_over(".", b"text/plain image/png");
    // Typed while the picture is on its way.
    let picture_and_keys = format!("wh{}at", handed_over("image/png", &picture()));
    let drawn = on_a_terminal(
        chat(dir.path()),
        steps([
            (&["Message the model"], CTRL_V),
            (&[ASKED], press(kinds)),
            (&[FOR_PNG], press(picture_and_keys)),
            (&["copied picture", "1×1"], Then::Enter(" is it")),
            (&["A pixel.", "recorded"], CTRL_D),
        ]),
    )
    .await;
    let requests = server.requests();
    assert_eq!(requests.len(), 1, "{}", words(&drawn));
    let sent = requests[0]["messages"].to_string();
    assert!(sent.contains("what is it"), "{}", &sent[..2000]);
    assert!(sent.contains(&STANDARD.encode(picture())), "the picture");
}

#[tokio::test]
async fn an_answer_nobody_waits_for_any_more_is_not_typed() {
    let server = MockServer::start(vec![Round::text("Hello.")]).await;
    let dir = project(&server);
    let kinds = handed_over(".", b"image/png");
    let late = handed_over("image/png", &picture());
    let drawn = on_a_terminal(
        chat(dir.path()),
        steps([
            (&["Message the model"], CTRL_V),
            (&[ASKED], press(kinds)),
            (&[FOR_PNG], Then::Press(b"\x1b")),
            (&["is not read any more"], press(late)),
            (&["is not read any more"], Then::Enter("hello")),
            (&["Hello.", "recorded"], CTRL_D),
        ]),
    )
    .await;
    let requests = server.requests();
    assert_eq!(requests.len(), 1, "{}", words(&drawn));
    let messages = requests[0]["messages"].as_array().expect("messages");
    let last = messages.last().expect("the question").to_string();
    assert!(
        last.contains("\"hello\""),
        "{}",
        &last[..last.len().min(500)]
    );
}

#[tokio::test]
async fn a_terminal_that_does_not_know_the_question_is_said() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server);
    let drawn = on_a_terminal(
        chat(dir.path()),
        steps([
            (&["Message the model"], CTRL_V),
            (&["hand over a picture"], CTRL_D),
        ]),
    )
    .await;
    assert!(words(&drawn).contains("Name the picture's file with @."));
}

/// The letters of a picture hold a `y`, and may not answer for the person.
#[tokio::test]
async fn an_answer_that_comes_late_allows_no_call() {
    let arguments = json!({ "path": "made.txt", "content": "x" });
    let server = MockServer::start(vec![
        Round::tool_call("one", "write_file", arguments),
        Round::text("As you say."),
    ])
    .await;
    let dir = project(&server);
    let kinds = handed_over(".", b"image/png");
    let late = handed_over("image/png", &[0xcb; 200_000]);
    assert!(late.contains('y'), "it would answer");
    let drawn = on_a_terminal(
        chat(dir.path()),
        steps([
            (&["Message the model"], CTRL_V),
            (&[ASKED], press(kinds)),
            (&[FOR_PNG], Then::Press(b"\x1b")),
            (&["is not read any more"], Then::Enter("make it")),
            (&["made.txt", "yes"], Then::Answer(b"")),
            (&["made.txt"], press(late)),
            (&["made.txt"], Then::Answer(b"n")),
            (&["As you say.", "recorded"], CTRL_D),
        ]),
    )
    .await;
    assert!(!dir.path().join("made.txt").exists(), "{}", words(&drawn));
}

/// A slow line can stall right behind the first character of an answer.
#[tokio::test]
async fn a_late_answer_that_stalls_behind_its_first_character_is_not_typed() {
    let server = MockServer::start(vec![Round::text("Hello.")]).await;
    let dir = project(&server);
    let kinds = handed_over(".", b"image/png");
    let late = handed_over("image/png", &picture());
    let (first, rest) = late.split_at(1);
    let rest: &'static [u8] = Box::leak(rest.as_bytes().to_vec().into_boxed_slice());
    let drawn = on_a_terminal(
        chat(dir.path()),
        steps([
            (&["Message the model"], CTRL_V),
            (&[ASKED], press(kinds)),
            (&[FOR_PNG], Then::Press(b"\x1b")),
            (&["is not read any more"], press(first.to_string())),
            (&["is not read any more"], Then::Answer(rest)),
            (&["is not read any more"], Then::Answer(b"hello\r")),
            (&["Hello.", "recorded"], CTRL_D),
        ]),
    )
    .await;
    let requests = server.requests();
    assert_eq!(requests.len(), 1, "{}", words(&drawn));
    let messages = requests[0]["messages"].as_array().expect("messages");
    let last = messages.last().expect("the question").to_string();
    assert!(
        last.contains("\"hello\""),
        "{}",
        &last[..last.len().min(500)]
    );
}

/// The question comes up while the terminal is sending. What was typed
/// before it is thrown away, and a packet may not be cut by that.
#[tokio::test]
async fn a_question_does_not_cut_an_answer_that_comes_late() {
    let arguments = json!({ "path": "made.txt", "content": "x" });
    let server = MockServer::start(vec![
        Round::tool_call("one", "write_file", arguments.clone()),
        Round::text("As you say."),
        Round::tool_call("two", "write_file", arguments),
        Round::text("Hello."),
    ])
    .await;
    let dir = project(&server);
    let kinds = handed_over(".", b"image/png");
    let late = handed_over("image/png", &[0xcb; 3_000_000]);
    let drawn = at_a_prompt(
        chat(dir.path()),
        steps([
            (&["Message the model"], CTRL_V),
            (&[ASKED], press(kinds)),
            (&[FOR_PNG], Then::Press(b"\x1b")),
            (&["is not read any more"], press(format!("make it\r{late}"))),
            (&["made.txt", "yes"], Then::Answer(b"n")),
            (&["As you say.", "recorded"], Then::Enter("hello")),
            // The person's own yes counts as before.
            (&["made.txt", "yes"], Then::Answer(b"y")),
            (&["Hello."], CTRL_D),
        ]),
    )
    .await;
    let shown = words(&drawn);
    let requests = server.requests();
    assert_eq!(requests.len(), 4, "{shown}");
    let last = |request: &serde_json::Value| {
        let messages = request["messages"].as_array().expect("messages");
        messages.last().expect("one").to_string()
    };
    assert!(last(&requests[1]).contains("declined"), "{shown}");
    let asked = last(&requests[2]);
    assert!(
        asked.contains("\"hello\""),
        "{}",
        &asked[..asked.len().min(500)]
    );
    assert!(dir.path().join("made.txt").exists(), "{shown}");
}
