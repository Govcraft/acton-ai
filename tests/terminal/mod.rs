//! The chat on a pseudo-terminal, with a person who follows a script.
//!
//! Lives under `tests/terminal/` for the reason `tests/mock_llm/` gives.

// Each suite compiles its own copy of this module and uses part of it.
#![allow(dead_code)]

use std::os::fd::OwnedFd;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

/// How long the person takes between typing a line and pressing Enter. A
/// line break that arrives together with the text counts as pasted, and a
/// pasted command is not run.
const PAUSE: Duration = Duration::from_millis(300);

/// How long the person reads before answering a question that came as they
/// typed. A key pressed sooner counts as more typing.
const READING: Duration = Duration::from_millis(1_500);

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
    /// These keys, after a moment to read the question.
    Answer(&'static [u8]),
    /// Press Ctrl+C where the terminal turns it into a signal, as it does
    /// outside raw mode.
    Interrupt,
    /// Close the terminal's window.
    CloseTheWindow,
    /// Have the system ask the chat to end, as at a shutdown.
    Terminate,
}

/// How a person looks for what they wait for.
#[derive(Clone, Copy)]
enum Look {
    /// Anywhere in what was drawn, as in a chat that draws its box anew all
    /// the time.
    Anywhere,
    /// In that order in what was drawn since they last did something, as at
    /// a prompt that comes back after each answer.
    InOrder,
}

impl Look {
    fn sees(self, drawn: &[u8], since: usize, awaited: &[&str]) -> bool {
        let mut rest = match self {
            Self::Anywhere => return awaited.iter().all(|text| contains(drawn, text.as_bytes())),
            Self::InOrder => &drawn[since..],
        };
        awaited.iter().all(|text| {
            let at = rest
                .windows(text.len())
                .position(|window| window == text.as_bytes());
            at.map(|at| rest = &rest[at + text.len()..]).is_some()
        })
    }
}

/// Plays the person: does each step once everything it waits for has been
/// drawn. Returns everything the chat drew.
fn person(
    terminal: &OwnedFd,
    chat: nix::unistd::Pid,
    look: Look,
    steps: &[(&[&str], Then)],
) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let signal = |signal| {
        let _ = nix::sys::signal::kill(chat, signal);
    };
    let mut steps = steps.iter().peekable();
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let mut told = 0;
    let mut done = 0;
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
        let ready = steps.next_if(|(awaited, _)| look.sees(&drawn, done, awaited));
        if ready.is_some() {
            done = drawn.len();
        }
        match ready {
            Some((_, Then::Enter(line))) => {
                send(line.as_bytes());
                std::thread::sleep(PAUSE);
                send(b"\r");
            }
            Some((_, Then::Press(key))) => {
                std::thread::sleep(PAUSE);
                send(key);
            }
            Some((_, Then::Answer(key))) => {
                std::thread::sleep(READING);
                send(key);
            }
            Some((_, Then::Interrupt)) => {
                signal(nix::sys::signal::Signal::SIGINT);
            }
            Some((_, Then::Terminate)) => signal(nix::sys::signal::Signal::SIGTERM),
            Some((_, Then::CloseTheWindow)) => {
                signal(nix::sys::signal::Signal::SIGHUP);
                // The terminal goes with whoever plays the person.
                break;
            }
            None => {}
        }
    }
    drawn
}

/// Runs `chat` on a terminal of its own with a person who takes `steps`,
/// and gives back everything it drew.
pub async fn on_a_terminal(
    chat: tokio::process::Command,
    steps: &'static [(&'static [&'static str], Then)],
) -> String {
    play(chat, Look::Anywhere, steps).await.0
}

/// The same, for a chat that does not end by itself. Gives back the code it
/// ended with as well.
pub async fn until_it_ends(
    chat: tokio::process::Command,
    steps: &'static [(&'static [&'static str], Then)],
) -> (String, Option<i32>) {
    play(chat, Look::Anywhere, steps).await
}

/// The same, where what a step waits for has to come after the step before,
/// in the order it is named: at a line prompt, or in a chat that has to be
/// back at its box before the person types.
pub async fn at_a_prompt(
    chat: tokio::process::Command,
    steps: &'static [(&'static [&'static str], Then)],
) -> String {
    play(chat, Look::InOrder, steps).await.0
}

async fn play(
    mut chat: tokio::process::Command,
    look: Look,
    steps: &'static [(&'static [&'static str], Then)],
) -> (String, Option<i32>) {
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
    let id = running.id().and_then(|id| i32::try_from(id).ok());
    let id = nix::unistd::Pid::from_raw(id.expect("it runs"));
    let mut played = tokio::task::spawn_blocking(move || person(&master, id, look, steps));
    let drawn = match tokio::time::timeout(Duration::from_secs(60), &mut played).await {
        Ok(drawn) => drawn.expect("the person does not panic"),
        Err(_) => {
            let _ = running.kill().await;
            let drawn = played.await.unwrap_or_default();
            let drawn = String::from_utf8_lossy(&drawn).into_owned();
            panic!("the chat did not finish: {drawn}");
        }
    };
    let ended = tokio::time::timeout(Duration::from_secs(20), running.wait()).await;
    let ended = ended.expect("it ends").expect("it ran");
    (String::from_utf8_lossy(&drawn).into_owned(), ended.code())
}

/// The words of `text`, without the codes that place and colour them.
pub fn words(drawn: &str) -> String {
    let mut words = String::new();
    let mut rest = drawn.chars();
    while let Some(one) = rest.next() {
        if one != '\u{1b}' {
            words.push(one);
            continue;
        }
        if rest.next() == Some('[') {
            let _ = rest.find(|end| ('@'..='~').contains(end));
        }
    }
    words
}

/// Has the chat's database refuse every message from here on.
pub async fn fill_the_disk(database: &Path) {
    let database = libsql::Builder::new_local(database).build();
    let database = database.await.expect("the database is there");
    let writes = database.connect().expect("it opens");
    let refuse = "CREATE TRIGGER full BEFORE INSERT ON messages \
                  BEGIN SELECT RAISE(ABORT, 'the disk is full'); END";
    writes.execute(refuse, ()).await.expect("it is refused");
}
