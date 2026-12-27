//! The chat on a pseudo-terminal, with a person who follows a script.
//!
//! Lives under `tests/terminal/` for the reason `tests/mock_llm/` gives.

// Each suite compiles its own copy of this module and uses part of it.
#![allow(dead_code)]

use std::os::fd::OwnedFd;
use std::process::Stdio;
use std::time::Duration;

/// How long the person takes between typing a line and pressing Enter. A
/// line break that arrives together with the text counts as pasted, and a
/// pasted command is not run.
const PAUSE: Duration = Duration::from_millis(300);

pub fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// What the person does once the chat has drawn something.
pub enum Then {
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
pub async fn on_a_terminal(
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
