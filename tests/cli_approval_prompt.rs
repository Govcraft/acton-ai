//! The approval question through the real binary on a real terminal.
//!
//! The chat is started on a pseudo-terminal and driven the way a person's
//! terminal would drive it, because what is being checked is which bytes
//! the question takes for its answer.
//!
//! Linux only: how much a pseudo-terminal holds, and what it does with more,
//! differs between systems, and this has only been run on Linux. The code
//! under test is the same on every Unix.
#![cfg(target_os = "linux")]
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::json;
use std::os::fd::OwnedFd;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tempfile::TempDir;

/// More than the terminal library reads at once, so some of it is still in
/// the terminal's own queue when the question goes up.
const PASTED: usize = 1116;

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
    find(haystack, needle).is_some()
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn count(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

/// Plays the person at the terminal: sends one message with a paste right
/// behind it, has more of the paste land as the approval question goes up,
/// answers the question with `n`, then leaves. Returns everything the chat
/// drew.
fn person(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut positions_reported, mut sent, mut answered, mut left) = (0, false, false, false);
    // Reading fails once the chat exits and its end of the terminal closes.
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        // The line editor asks where the cursor is and waits for the answer.
        while count(&drawn, b"\x1b[6n") > positions_reported {
            positions_reported += 1;
            send(b"\x1b[10;1R");
        }
        if !sent && positions_reported > 0 && contains(&drawn, b"Ctrl+D to exit") {
            let mut typed = b"go\r".to_vec();
            typed.extend(std::iter::repeat_n(b'a', PASTED));
            send(&typed);
            sent = true;
        }
        if !answered && contains(&drawn, b"[n] no") {
            // The rest of the paste lands as the question goes up.
            send(&[b'a'; PASTED]);
            // A person reads the question before answering it.
            std::thread::sleep(Duration::from_millis(600));
            send(b"n");
            answered = true;
        }
        // Leaves at the next prompt, which is up once the line editor has
        // asked for the cursor again. Ctrl+D sent any earlier would reach
        // the terminal while nothing is reading keys.
        let prompt_is_back =
            find(&drawn, b"all finished").is_some_and(|at| contains(&drawn[at..], b"\x1b[6n"));
        if !left && prompt_is_back {
            send(b"\x04");
            left = true;
        }
    }
    drawn
}

/// Plays the person at the chat with the pinned input box: sends one
/// message and keeps typing, has a burst of keys land as the approval
/// question goes up, answers the question with `n`, then leaves. Returns
/// everything the chat drew.
fn person_at_the_pinned_box(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut sent, mut answered, mut left) = (false, false, false);
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        // The chat asks where the cursor is when it starts, to put its box
        // at the bottom of the window. A terminal answers; this one says
        // the row under the lines printed so far.
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        if !sent && contains(&drawn, b"Message the model") {
            let mut typed = b"go\r".to_vec();
            typed.extend(std::iter::repeat_n(b'a', PASTED));
            send(&typed);
            sent = true;
        }
        if !answered && contains(&drawn, b"Allow ") {
            // More keys land as the question goes up.
            send(&[b'a'; PASTED]);
            // Someone who was typing reads the question before answering.
            std::thread::sleep(Duration::from_millis(1500));
            send(b"n");
            answered = true;
        }
        // The line that sums the turn up is drawn when the turn is over.
        // Ctrl+C then clears what was typed and Ctrl+D leaves.
        let turn_is_over =
            find(&drawn, b"all finished").is_some_and(|at| contains(&drawn[at..], b"1 tool call"));
        if !left && turn_is_over {
            send(b"\x03");
            send(b"\x04");
            left = true;
        }
    }
    drawn
}

/// Which chat the terminal gets.
#[derive(Clone, Copy)]
enum Ui {
    /// The input box pinned at the bottom.
    Pinned,
    /// The line prompt, which a terminal that cannot move its cursor gets.
    Line,
}

fn chat_on(terminal: &OwnedFd, dir: &Path, ui: Ui) -> tokio::process::Child {
    let end = || Stdio::from(terminal.try_clone().expect("the terminal can be shared"));
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .args(["chat", "--session", "pasted", "--create"])
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .env(
            "ACTON_AI_CHAT_UI",
            match ui {
                Ui::Pinned => "pinned",
                Ui::Line => "classic",
            },
        )
        .stdin(end())
        .stdout(end())
        .stderr(end())
        .kill_on_drop(true)
        .spawn()
        .expect("the binary starts")
}

/// A paste that is still arriving when the question goes up must not
/// answer it. An `a` among it would approve the tool for the rest of the
/// session, when the person pressed `n`.
///
/// The question waits for the terminal to go quiet before a key counts.
/// This test relies on the paste reaching the terminal within that wait,
/// which it does unless the machine stalls this thread for longer than the
/// wait just as the question is drawn.
#[tokio::test]
async fn text_pasted_as_the_question_appears_does_not_answer_it() {
    let (drawn, dir, server) = played(Ui::Line).await;
    // The answer is drawn after the question. On a busy machine the paste
    // can reach the terminal while it still echoes what is typed, and the
    // echo then sits between the question and the answer. An answer of
    // "always" does not survive the trim as "no".
    let answer = drawn
        .split_once("[tab] no, and say why")
        .map(|(_, after)| after.trim_start_matches(|c: char| c == 'a' || c.is_whitespace()));
    assert!(
        answer.is_some_and(|answer| answer.starts_with("no")),
        "the question took `n` for its answer: {drawn}"
    );
    assert!(
        !dir.path().join("ran.txt").exists(),
        "a declined command does not run"
    );
    assert_eq!(server.request_count(), 2);
}

/// The same at the pinned input box, where keys are read all the time and
/// what is typed while the model works goes into the box. Keys that arrive
/// as the question goes up are not its answer, and neither is anything
/// typed until the person has stopped typing.
#[tokio::test]
async fn keys_typed_as_the_question_appears_do_not_answer_it_at_the_pinned_box() {
    let (drawn, dir, server) = played(Ui::Pinned).await;
    assert!(
        drawn.contains("not allowed"),
        "the question took `n` for its answer: {drawn}"
    );
    assert!(
        !drawn.contains("allowed for the rest of this session"),
        "an `a` typed ahead approved the tool: {drawn}"
    );
    assert!(
        !dir.path().join("ran.txt").exists(),
        "a declined command does not run"
    );
    assert_eq!(server.request_count(), 2);
}

/// Runs the chat on a pseudo-terminal with a person at it, and returns what
/// was drawn.
async fn played(ui: Ui) -> (String, TempDir, MockServer) {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "bash", json!({ "command": "echo ran > ran.txt" })),
        Round::text("all finished"),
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
    // Another test's chat, started while this terminal is open, must not
    // inherit it: this person's reads end only when every holder of the
    // chat's end has gone.
    for end in [&pty.master, &pty.slave] {
        nix::fcntl::fcntl(
            end,
            nix::fcntl::FcntlArg::F_SETFD(nix::fcntl::FdFlag::FD_CLOEXEC),
        )
        .expect("the terminal can be kept from other processes");
    }

    let mut chat = chat_on(&pty.slave, dir.path(), ui);
    // Only the chat holds its end now, so the person's reads end when it
    // exits.
    drop(pty.slave);
    let master = pty.master;
    let played = tokio::task::spawn_blocking(move || match ui {
        Ui::Pinned => person_at_the_pinned_box(&master),
        Ui::Line => person(&master),
    });
    let drawn = match tokio::time::timeout(Duration::from_secs(30), played).await {
        Ok(drawn) => drawn.expect("the person does not panic"),
        Err(_) => {
            let _ = chat.kill().await;
            panic!("the chat did not finish");
        }
    };
    let _ = chat.wait().await;
    (String::from_utf8_lossy(&drawn).into_owned(), dir, server)
}
