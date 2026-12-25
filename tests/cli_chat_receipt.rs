//! What a turn of the interactive chat leaves behind: the line under it,
//! the receipt, and the record on disk.
//!
//! The chat is started on a pseudo-terminal and driven the way a person's
//! terminal would drive it, because the receipt is put together from three
//! places that only meet in the real binary: the record of the turn, the
//! answers the person gave on the screen, and the spending the runtime
//! counted.
//!
//! Linux only, as the other tests that run the chat on a pseudo-terminal.
#![cfg(target_os = "linux")]
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::json;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tempfile::TempDir;

/// The key the provider is called with. It must not reach the record.
const KEY: &str = "sk-test-0123456789abcdef";

fn project(server: &MockServer, cli: &str) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key = "{KEY}"

        [providers.local.pricing]
        input_per_mtok = 3.0
        output_per_mtok = 15.0

        [budget]
        total_usd = 5.00

        [cli]
        {cli}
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

/// Plays the person: sends a message, allows the command the model asks
/// for, reads the line under the turn, asks for the receipt, and leaves.
/// Returns everything the chat drew.
fn person(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut sent, mut answered, mut asked_for_it, mut left) = (false, false, false, false);
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        // The chat asks where the cursor is, to put its box at the bottom
        // of the window. This terminal says the row under what is printed.
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        if !sent && contains(&drawn, b"Message the model") {
            send(b"go\r");
            sent = true;
        }
        if !answered && contains(&drawn, b"Allow ") {
            // A person reads the question before answering it, and a key
            // pressed sooner than that is not taken for an answer.
            std::thread::sleep(Duration::from_millis(1500));
            send(b"y");
            answered = true;
        }
        // The line under the turn is drawn when the turn is over. With
        // recording off it has no record to name.
        let turn_is_over = contains(&drawn, b"all finished") && contains(&drawn, b"1 tool call");
        if !asked_for_it && turn_is_over {
            send(b"/receipt\r");
            asked_for_it = true;
        }
        let receipt_is_shown = contains(&drawn, b"turn_") && contains(&drawn, b".json")
            || contains(&drawn, b"not recorded");
        if !left && asked_for_it && receipt_is_shown {
            send(b"\x04");
            left = true;
        }
    }
    drawn
}

fn chat_on(terminal: &OwnedFd, dir: &Path) -> tokio::process::Child {
    let end = || Stdio::from(terminal.try_clone().expect("the terminal can be shared"));
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .args(["chat", "--session", "receipts", "--create"])
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env_remove("NO_COLOR")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .env("ACTON_AI_CHAT_UI", "pinned")
        .stdin(end())
        .stdout(end())
        .stderr(end())
        .kill_on_drop(true)
        .spawn()
        .expect("the binary starts")
}

/// Runs the chat on a pseudo-terminal with a person at it. Returns what the
/// terminal showed, as text, and the project it ran in.
async fn played(cli: &str) -> (String, TempDir) {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "bash", json!({ "command": "echo ran > ran.txt" }))
            .with_usage(14_000, 200),
        Round::text("all finished").with_usage(14_300, 100),
    ])
    .await;
    let dir = project(&server, cli);
    let size = nix::pty::Winsize {
        ws_row: 40,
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

    let mut chat = chat_on(&pty.slave, dir.path());
    drop(pty.slave);
    let master = pty.master;
    let played = tokio::task::spawn_blocking(move || person(&master));
    let drawn = match tokio::time::timeout(Duration::from_secs(30), played).await {
        Ok(drawn) => drawn.expect("the person does not panic"),
        Err(_) => {
            let _ = chat.kill().await;
            panic!("the chat did not finish");
        }
    };
    let _ = chat.wait().await;

    // What a terminal of that size would show, scrollback included.
    let mut terminal = vt100::Parser::new(40, 100, 1_000);
    terminal.process(&drawn);
    (terminal.screen().contents(), dir)
}

/// The records of the chat's turns, oldest first.
fn records(dir: &Path) -> Vec<PathBuf> {
    let turns = dir.join(".data").join("acton-ai").join("turns");
    let Ok(conversations) = std::fs::read_dir(&turns) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = conversations
        .flatten()
        .filter_map(|conversation| std::fs::read_dir(conversation.path()).ok())
        .flat_map(|turns| turns.flatten().map(|turn| turn.path()))
        .collect();
    files.sort();
    files
}

#[tokio::test]
async fn a_turn_of_the_chat_is_recorded_and_says_what_it_took() {
    let (shown, dir) = played("").await;

    // 28,300 tokens in at $3 a million and 300 out at $15: 8.94 cents.
    let line = shown
        .lines()
        .find(|line| line.contains("1 tool call"))
        .unwrap_or_else(|| panic!("no line under the turn: {shown}"));
    assert!(line.contains("1 tool call, 1 you approved"), "{line}");
    assert!(line.contains("$0.09 · recorded …"), "{line}");

    let files = records(dir.path());
    assert_eq!(files.len(), 1, "one file for the one turn: {files:?}");
    let name = files[0]
        .file_name()
        .and_then(|name| name.to_str())
        .expect("a file name");
    let turn = name.strip_suffix(".json").expect("a JSON file");
    assert!(turn.starts_with("turn_"), "{name}");
    // The line names the record by the end of the turn's id.
    let tail = &turn[turn.len() - 6..];
    assert!(line.ends_with(&format!("recorded …{tail}")), "{line}");

    // The receipt says who allowed the call, which only the screen knows,
    // and where the record is.
    assert!(shown.contains("bash  allowed by you"), "{shown}");
    assert!(shown.contains("28,300 in · 300 out"), "{shown}");
    assert!(
        shown.contains("$0.09 at the prices in your config · $0.09 of $5 cap"),
        "{shown}"
    );
    assert!(shown.contains(&format!("record   {name}")), "{shown}");
    // And the row at the bottom showed what the session had spent.
    assert!(shown.contains("$0.09 of $5"), "{shown}");

    let written = std::fs::read_to_string(&files[0]).expect("the record reads");
    assert!(!written.contains(KEY), "the key is not in the record");
    let record: serde_json::Value = serde_json::from_str(&written).expect("the record is JSON");
    assert_eq!(record["meta"]["id"], json!(turn));
    assert_eq!(record["meta"]["command"], json!("chat"));
    assert_eq!(record["meta"]["session"], json!("receipts"));
    assert_eq!(record["meta"]["status"], json!("completed"));
    assert_eq!(record["meta"]["input"]["stdin"], json!("go"));
    assert_eq!(record["meta"]["answer"]["text"], json!("all finished"));
    assert_eq!(record["rounds"].as_array().map(Vec::len), Some(2));
    assert_eq!(record["tool_calls"][0]["decision"], json!("approved"));
    assert_eq!(record["cost"]["total_microusd"], json!(89_400));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&files[0])
            .expect("the record is there")
            .permissions()
            .mode();
        assert_eq!(mode & 0o077, 0, "only its owner reads a record");
    }
    assert!(dir.path().join("ran.txt").exists(), "the command ran");
}

#[tokio::test]
async fn a_chat_told_not_to_record_writes_nothing_and_says_so() {
    let (shown, dir) = played("record_chat = false").await;

    let line = shown
        .lines()
        .find(|line| line.contains("1 tool call"))
        .unwrap_or_else(|| panic!("no line under the turn: {shown}"));
    assert!(line.contains("1 tool call, 1 you approved"), "{line}");
    assert!(!line.contains("recorded"), "{line}");
    assert!(shown.contains("Turns are not recorded"), "{shown}");
    assert!(records(dir.path()).is_empty());
}
