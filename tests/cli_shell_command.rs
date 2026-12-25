//! A command the person runs with `!`, through the real binary on a real
//! terminal.
//!
//! The chat is started on a pseudo-terminal and driven as a person's
//! terminal would drive it: the command is typed into the input box, it
//! runs, and what it printed is what the model reads with the next message
//! and what a later run of the same session reads back.
//!
//! Linux only, like the other suite that drives the chat on a
//! pseudo-terminal: this has only been run there. The code under test is
//! the same on every Unix.
#![cfg(target_os = "linux")]
mod mock_llm;

use mock_llm::{MockServer, Round};
use std::os::fd::OwnedFd;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tempfile::TempDir;

/// How long the person takes between typing a line and pressing Enter. A
/// line break that arrives together with the text counts as pasted, and a
/// pasted command is not run.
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

fn chat(dir: &Path) -> tokio::process::Command {
    let mut chat = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    chat.current_dir(dir)
        .args(["chat", "--session", "shell"])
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
    chat
}

/// Plays the person: runs a command, lets one that would run on be stopped
/// with Esc, asks the model about it, then leaves. Returns everything the
/// chat drew.
fn person(terminal: &OwnedFd) -> Vec<u8> {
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
                // The sum is in the output only if the command ran, and the
                // colour only if it was written to a terminal.
                enter("!echo sum-$((40+2)); test -t 1 && printf '\\033[31mred\\033[0m\\n'; exit 3");
                step = 1;
            }
            1 if contains(&drawn, b"the model will see this") => {
                enter("!echo wait-$((1+1)); sleep 600");
                step = 2;
            }
            2 if contains(&drawn, b"wait-2") => {
                // Esc stops it.
                send(b"\x1b");
                step = 3;
            }
            3 if contains(&drawn, b"stopped \xc2\xb7") => {
                enter("what did that print?");
                step = 4;
            }
            4 if contains(&drawn, b"all finished") && contains(&drawn, b"tokens in") => {
                send(b"\x04");
                step = 5;
            }
            _ => {}
        }
    }
    drawn
}

#[tokio::test]
async fn a_command_typed_after_the_mark_runs_and_the_model_reads_it_with_the_next_message() {
    let server = MockServer::start(vec![
        Round::text("all finished").with_usage(120, 8),
        Round::text("once more"),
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
    let mut running = chat(dir.path())
        .arg("--create")
        .stdin(end())
        .stdout(end())
        .stderr(end())
        .spawn()
        .expect("the binary starts");
    drop(pty.slave);
    let master = pty.master;
    let played = tokio::task::spawn_blocking(move || person(&master));
    let drawn = match tokio::time::timeout(Duration::from_secs(60), played).await {
        Ok(drawn) => drawn.expect("the person does not panic"),
        Err(_) => {
            let _ = running.kill().await;
            panic!("the chat did not finish");
        }
    };
    let _ = running.wait().await;
    let drawn = String::from_utf8_lossy(&drawn).into_owned();

    // It ran, as the person, with a terminal to write to, and its colour
    // reached the screen as the screen's own instruction for red.
    assert!(drawn.contains("sum-42"), "{drawn}");
    assert!(drawn.contains("\x1b[31mred"), "{drawn}");
    assert!(drawn.contains("exit 3"), "{drawn}");
    assert!(drawn.contains("the model will see this"), "{drawn}");

    // Running a command asked the model nothing. The one request is the
    // message, and it carries both commands with what they printed.
    let requests = server.requests();
    assert_eq!(requests.len(), 1, "{requests:#?}");
    let sent = requests[0].to_string();
    assert!(sent.contains("sum-42"), "{sent}");
    assert!(sent.contains("[exit code 3]"), "{sent}");
    assert!(sent.contains("[I stopped it before it finished]"), "{sent}");
    assert!(sent.contains("what did that print?"), "{sent}");
    // The model is given text, not what the command told its terminal.
    assert!(!sent.contains("\\u001b"), "{sent}");

    // The session kept them: a later run reads them back to the model.
    let again = chat(dir.path())
        .args(["-m", "and now?"])
        .stdin(Stdio::null())
        .output()
        .await
        .expect("the binary runs");
    assert!(again.status.success(), "{again:?}");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    let sent = requests[1].to_string();
    assert!(sent.contains("sum-42"), "{sent}");
    assert!(sent.contains("[exit code 3]"), "{sent}");
    assert!(sent.contains("and now?"), "{sent}");
}
