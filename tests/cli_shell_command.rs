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
        // Nothing of whoever runs the tests: a command that lists the
        // environment prints the same few lines everywhere.
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("SHELL", "/bin/sh")
        .env("TERM", "xterm")
        .env("ACTON_AI_CHAT_UI", "pinned")
        .kill_on_drop(true);
    chat
}

/// What the person does once the chat has drawn something.
enum Then {
    /// Type a line, then press Enter.
    Enter(&'static str),
    /// Press one key.
    Press(&'static [u8]),
}

/// Plays the person: does each step once everything it waits for has been
/// drawn. Returns everything the chat drew.
fn person(terminal: &OwnedFd, steps: &[(&[&str], Then)]) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut steps = steps.iter().peekable();
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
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
        let ready = steps
            .next_if(|(awaited, _)| awaited.iter().all(|text| contains(&drawn, text.as_bytes())));
        match ready {
            Some((_, Then::Enter(line))) => {
                send(line.as_bytes());
                std::thread::sleep(PAUSE);
                send(b"\r");
            }
            Some((_, Then::Press(key))) => send(key),
            None => {}
        }
    }
    drawn
}

/// Runs `chat` on a terminal of its own with a person who takes `steps`,
/// and gives back everything it drew.
async fn on_a_terminal(
    mut chat: tokio::process::Command,
    steps: &'static [(&'static [&'static str], Then)],
) -> String {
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
    let mut running = chat
        .stdin(end())
        .stdout(end())
        .stderr(end())
        .spawn()
        .expect("the binary starts");
    // The command holds the terminal's other end as well, and the reading
    // below ends only when nobody does.
    drop(chat);
    drop(pty.slave);
    let master = pty.master;
    let played = tokio::task::spawn_blocking(move || person(&master, steps));
    let drawn = match tokio::time::timeout(Duration::from_secs(60), played).await {
        Ok(drawn) => drawn.expect("the person does not panic"),
        Err(_) => {
            let _ = running.kill().await;
            panic!("the chat did not finish");
        }
    };
    let _ = running.wait().await;
    String::from_utf8_lossy(&drawn).into_owned()
}

#[tokio::test]
async fn a_command_typed_after_the_mark_runs_and_the_model_reads_it_with_the_next_message() {
    let server = MockServer::start(vec![
        Round::text("all finished").with_usage(120, 8),
        Round::text("once more"),
    ])
    .await;
    let dir = project(&server);
    let mut first = chat(dir.path());
    first.arg("--create");
    let drawn = on_a_terminal(
        first,
        &[
            (
                &["Message the model"],
                // The sum is in the output only if the command ran, and the
                // colour only if it was written to a terminal.
                Then::Enter(
                    "!echo sum-$((40+2)); test -t 1 && printf '\\033[31mred\\033[0m\\n'; exit 3",
                ),
            ),
            (
                &["the model will see this"],
                Then::Enter("!echo wait-$((1+1)); sleep 600"),
            ),
            // Esc stops it.
            (&["wait-2"], Then::Press(b"\x1b")),
            (&["stopped \u{b7}"], Then::Enter("what did that print?")),
            (&["all finished", "tokens in"], Then::Press(b"\x04")),
        ],
    )
    .await;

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

/// A made-up provider key.
const KEY: &str = "sk-made-up-0123456789abcdef";

/// Whether a file under `dir` holds `text`.
fn on_disk(dir: &Path, text: &str) -> bool {
    std::fs::read_dir(dir)
        .expect("the folder can be read")
        .map(|entry| entry.expect("an entry can be read").path())
        .any(|path| {
            if path.is_dir() {
                on_disk(&path, text)
            } else {
                contains(&std::fs::read(&path).unwrap_or_default(), text.as_bytes())
            }
        })
}

#[tokio::test]
async fn a_provider_key_is_not_saved_whoever_brought_it_into_the_chat() {
    let server = MockServer::start(vec![
        Round::text("all finished").with_usage(120, 8),
        Round::text(&format!("You sent {KEY}.")),
        Round::text("once more"),
    ])
    .await;
    let dir = project(&server);
    // The person's own configuration names the variable that holds the key.
    // A project's would be asked about first.
    let project = dir.path().join("acton-ai.toml");
    let written = std::fs::read_to_string(&project).expect("the config is read");
    std::fs::remove_file(&project).expect("the project keeps no config");
    let named = written.replace(r#"api_key = "sk-test""#, r#"api_key_env = "MADE_UP_KEY""#);
    assert_ne!(named, written);
    let own = dir.path().join(".config/acton-ai");
    std::fs::create_dir_all(&own).expect("the folder is made");
    std::fs::write(own.join("config.toml"), named).expect("the config is written");
    let chat = || {
        let mut chat = chat(dir.path());
        chat.env("MADE_UP_KEY", KEY);
        chat
    };

    // The person's own command prints the key, and no tool is used.
    let mut first = chat();
    first.arg("--create");
    let drawn = on_a_terminal(
        first,
        &[
            (&["Message the model"], Then::Enter("!env")),
            (&["the model will see this"], Then::Enter("what is set?")),
            (&["all finished", "tokens in"], Then::Press(b"\x04")),
        ],
    )
    .await;
    assert!(drawn.contains("all finished"), "{drawn}");
    let sent = server.requests()[0].to_string();
    assert!(sent.contains("MADE_UP_KEY="), "{sent}");

    // One message on the command line holds it, and so does its answer.
    for asked in [format!("is {KEY} mine?"), "and now?".to_string()] {
        let ran = chat()
            .args(["-m", &asked])
            .stdin(Stdio::null())
            .output()
            .await
            .expect("the binary runs");
        assert!(ran.status.success(), "{ran:?}");
    }

    // What a later start reads back has all three without the key.
    let requests = server.requests();
    assert_eq!(requests.len(), 3);
    let read_back = requests[2].to_string();
    assert!(read_back.contains("MADE_UP_KEY=[redacted]"), "{read_back}");
    assert!(read_back.contains("is [redacted] mine?"), "{read_back}");
    assert!(read_back.contains("You sent [redacted]."), "{read_back}");
    assert!(!read_back.contains(KEY), "{read_back}");
    // And neither the session database nor anything beside it has it.
    assert!(!on_disk(dir.path(), KEY), "the key is on disk");
}
