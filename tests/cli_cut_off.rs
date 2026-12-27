//! The interactive chat when its window is closed, or the system ends it, in
//! the middle of an answer. Through the real binary on a real terminal.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use mock_llm::{MockServer, Round};
use std::path::Path;
use std::time::Duration;
use terminal::{on_a_terminal, until_it_ends, words, Then};

type Steps = &'static [(&'static [&'static str], Then)];

fn chat(dir: &Path, screen: &str) -> tokio::process::Command {
    let mut chat = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    chat.current_dir(dir)
        .arg("--config")
        .arg(dir.join("acton-ai.toml"))
        .args(["chat", "--session", "main", "--create", "--workspace"])
        .arg(dir)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .env("ACTON_AI_CHAT_UI", screen)
        .kill_on_drop(true);
    chat
}

const CLOSED: Steps = &[
    (&["Message the model"], Then::Enter("a story")),
    (&["clocks"], Then::CloseTheWindow),
];
const ENDED: Steps = &[
    (&["Message the model"], Then::Enter("a story")),
    (&["clocks"], Then::Terminate),
];
const CLOSED_AT_THE_PROMPT: Steps = &[
    (&["You"], Then::Enter("a story")),
    (&["clocks"], Then::CloseTheWindow),
];
const ENDED_AT_THE_PROMPT: Steps = &[
    (&["You"], Then::Enter("a story")),
    (&["clocks"], Then::Terminate),
];

const GO_ON: Steps = &[
    (
        &["was cut off when the program ended"],
        Then::Enter("go on"),
    ),
    (&["Every clock ran."], Then::Press(b"\x04")),
];

#[tokio::test(flavor = "multi_thread")]
async fn the_answer_so_far_is_there_when_the_chat_is_opened_again() {
    for (screen, steps, code) in [
        ("pinned", CLOSED, 129),
        ("pinned", ENDED, 143),
        ("classic", CLOSED_AT_THE_PROMPT, 129),
        ("classic", ENDED_AT_THE_PROMPT, 143),
    ] {
        let story = format!("Anna {}", "repairs clocks ".repeat(200));
        let slow = Round::text_by_word(&story).paced(Duration::from_millis(100));
        let server = MockServer::start(vec![slow, Round::text("Every clock ran.")]).await;
        let dir = tempfile::tempdir().expect("a temp dir");
        let config = server.provider_toml("local", "scripted");
        let config = config + "\n[persistence]\ndb_path = \"chats.db\"\n";
        std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");

        let (drawn, ended) = until_it_ends(chat(dir.path(), screen), steps).await;
        assert_eq!(ended, Some(code), "{screen}: {}", words(&drawn));

        let drawn = words(&on_a_terminal(chat(dir.path(), "pinned"), GO_ON).await);
        assert!(drawn.contains("Anna repairs"), "{screen}: {drawn}");
        let request = server.requests().pop().expect("it was asked").to_string();
        assert!(request.contains("Anna repairs"), "{screen}: {request}");
        let told = "Your last answer was cut off, because the program ended.";
        assert!(request.contains(told), "{screen}: {request}");
    }
}
