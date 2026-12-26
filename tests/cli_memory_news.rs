//! A fact changed elsewhere while a chat is open, through the real binary
//! on a real terminal.
//!
//! The chat has had its first answer when another process saves a fact. The
//! model reads of it with the next message, as a note beside the person's
//! words, and the person is told that it does.
//!
//! Linux only, like the other suites that drive the chat on a
//! pseudo-terminal: this has only been run there. The code under test is
//! the same on every Unix.
#![cfg(target_os = "linux")]
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::Value;
use std::os::fd::OwnedFd;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tempfile::TempDir;

/// How long the person takes between typing a line and pressing Enter. A
/// line break that arrives together with the text counts as pasted.
const PAUSE: Duration = Duration::from_millis(300);

fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key = "sk-test"
        "#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// The program with `arguments`, over the one place its data goes.
fn program(dir: &Path, arguments: &[&str]) -> tokio::process::Command {
    let mut program = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    program
        .current_dir(dir)
        .args(arguments)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("SHELL", "/bin/sh")
        .env("TERM", "xterm")
        .env("ACTON_AI_CHAT_UI", "pinned")
        .kill_on_drop(true);
    program
}

/// Plays the person: asks, has `elsewhere` happen, asks again, and leaves.
/// Returns everything the chat drew.
fn person(terminal: &OwnedFd, elsewhere: impl Fn()) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let enter = |line: &str| {
        send(line.as_bytes());
        std::thread::sleep(PAUSE);
        send(b"\r");
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let mut step = 0;
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        // The chat asks where the cursor is, to put its box at the bottom.
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        match step {
            0 if contains(&drawn, b"Message the model") => {
                enter("what is this project?");
                step = 1;
            }
            1 if contains(&drawn, b"first answer") && contains(&drawn, b"120 tokens in") => {
                elsewhere();
                enter("which database?");
                step = 2;
            }
            2 if contains(&drawn, b"second answer") && contains(&drawn, b"130 tokens in") => {
                enter("sure?");
                step = 3;
            }
            3 if contains(&drawn, b"third answer") && contains(&drawn, b"140 tokens in") => {
                send(b"\x04");
                step = 4;
            }
            _ => {}
        }
    }
    drawn
}

/// What the user role said in a request, a message each.
fn said(request: &Value) -> Vec<String> {
    let messages = request["messages"].as_array().expect("messages");
    messages
        .iter()
        .filter(|message| message["role"] == "user")
        .map(|message| match message["content"].as_str() {
            Some(text) => text.to_string(),
            None => message["content"].to_string(),
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fact_saved_elsewhere_reaches_a_running_chat_with_the_next_message() {
    let server = MockServer::start(vec![
        Round::text("first answer").with_usage(120, 8),
        Round::text("second answer").with_usage(130, 8),
        Round::text("third answer").with_usage(140, 8),
        Round::text("fourth answer"),
    ])
    .await;
    let dir = project(&server);
    let size = nix::pty::Winsize {
        ws_row: 30,
        ws_col: 100,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    let pty = nix::pty::openpty(Some(&size), None).expect("a pseudo-terminal opens");
    for end in [&pty.master, &pty.slave] {
        nix::fcntl::fcntl(
            end,
            nix::fcntl::FcntlArg::F_SETFD(nix::fcntl::FdFlag::FD_CLOEXEC),
        )
        .expect("the terminal can be kept from other processes");
    }
    let end = || Stdio::from(pty.slave.try_clone().expect("the terminal can be shared"));
    let mut running = program(dir.path(), &["chat", "--session", "open", "--create"])
        .stdin(end())
        .stdout(end())
        .stderr(end())
        .spawn()
        .expect("the binary starts");
    drop(pty.slave);
    let master = pty.master;
    let mut elsewhere = program(dir.path(), &["memory", "add", "The database is Postgres"]);
    elsewhere.stdin(Stdio::null()).stdout(Stdio::null());
    let elsewhere = std::sync::Mutex::new(elsewhere.into_std());
    let played = tokio::task::spawn_blocking(move || {
        person(&master, || {
            let mut saving = elsewhere.lock().expect("one at a time");
            assert!(saving.status().expect("the command runs").success());
        })
    });
    let drawn = match tokio::time::timeout(Duration::from_secs(60), played).await {
        Ok(drawn) => drawn.expect("the person does not panic"),
        Err(_) => {
            let _ = running.kill().await;
            panic!("the chat did not finish");
        }
    };
    let _ = running.wait().await;
    let drawn = String::from_utf8_lossy(&drawn).into_owned();
    assert!(
        drawn.contains("Memory has changed: 1 fact saved."),
        "{drawn}"
    );

    let requests = server.requests();
    assert_eq!(requests.len(), 3, "{requests:#?}");
    assert!(!requests[0].to_string().contains("Postgres"));
    let second = said(&requests[1]).join("\n");
    assert!(second.contains("- new: ["), "{second}");
    assert!(second.contains("The database is Postgres"), "{second}");
    assert!(
        second.contains("the user did not say them here"),
        "{second}"
    );
    // It comes before the message, and once.
    let (news, asked) = second
        .split_once("which database?")
        .expect("the message is there");
    assert!(news.contains("Postgres"), "{second}");
    assert!(!asked.contains("Postgres"), "{second}");
    let third = said(&requests[2]).join("\n");
    assert_eq!(third.matches("Postgres").count(), 1, "{third}");

    // What the session saved as the person's words is what they typed.
    let shown = program(dir.path(), &["--json", "session", "show", "open"])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("the binary runs");
    let shown: Value = serde_json::from_slice(&shown.stdout).expect("the session as JSON");
    let saved = shown["recent_messages"].as_array().expect("messages");
    let saved: Vec<&str> = saved
        .iter()
        .filter(|message| message["role"] == "user")
        .filter_map(|message| message["content"].as_str())
        .collect();
    assert_eq!(saved.len(), 4, "{saved:#?}");
    assert!(saved[1].starts_with("[note note_"), "{saved:#?}");
    assert_eq!(
        [saved[0], saved[2], saved[3]],
        ["what is this project?", "which database?", "sure?"]
    );

    // Opened again, the chat has the fact in its prompt. The note, which
    // called itself newer than the prompt, leaves it to that.
    let again = program(dir.path(), &["chat", "--session", "open", "-m", "and now?"])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("the binary runs");
    assert!(again.status.success(), "{again:?}");
    let requests = server.requests();
    let system = requests[3]["messages"][0]["content"].to_string();
    assert!(system.contains("The database is Postgres"), "{system}");
    let fourth = said(&requests[3]).join("\n");
    assert!(fourth.contains("Project memory changed here."), "{fourth}");
    assert!(!fourth.contains("Postgres"), "{fourth}");
}
