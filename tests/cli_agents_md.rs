//! A project's `AGENTS.md` in a chat, through the real binary on a real
//! terminal: shown first, and given to the model once the person says so.
//!
//! Linux only, like the other suites that drive the chat on a
//! pseudo-terminal: this has only been run there. The code under test is
//! the same on every Unix.
#![cfg(target_os = "linux")]
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tempfile::TempDir;

/// How long the person takes between typing a line and pressing Enter. A
/// line break that arrives together with the text counts as pasted.
const PAUSE: Duration = Duration::from_millis(300);

/// How long they take to read a question. A key that comes sooner after
/// they typed something is not taken for its answer.
const READING: Duration = Duration::from_millis(1500);

/// What the project's file says, and what it says after someone changed it.
const RULE: &str = "Answer in haiku.";
const CHANGED: &str = "Answer in limericks.";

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
    std::fs::write(dir.path().join("AGENTS.md"), RULE).expect("the file is written");
    dir
}

/// The program with `arguments`, over the one place its data goes. The
/// project is the home folder too, so all of that is inside the workspace.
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
        .env("TERM", "xterm")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    program
}

/// What the person does once they see something.
enum Do<'a> {
    /// Types a line and sends it.
    Enter(&'a str),
    /// Presses these keys.
    Press(&'a [u8]),
    /// Has the project's file say something else, then sends a line.
    Rewrite(&'a str, &'a str),
}

/// Plays a person at the terminal: waits for each text in turn, looking on
/// from where the last one was found, and does what goes with it. Returns
/// everything the chat drew.
fn person(terminal: &OwnedFd, file: &Path, steps: &[(&str, Do<'_>)]) -> String {
    let send = |bytes: &[u8]| {
        std::thread::sleep(PAUSE);
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut seen, mut told) = (0, 0);
    let mut steps = steps.iter();
    let mut step = steps.next();
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        // The chat asks where the cursor is. A terminal answers.
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        for _ in told..asked {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            let _ = nix::unistd::write(terminal, format!("\x1b[{};1R", row.min(30)).as_bytes());
        }
        told = asked;
        while let Some((wanted, does)) = step {
            let found = drawn[seen..]
                .windows(wanted.len())
                .position(|window| window == wanted.as_bytes());
            let Some(found) = found else { break };
            seen += found + wanted.len();
            match does {
                Do::Enter(line) => {
                    send(line.as_bytes());
                    send(b"\r");
                }
                Do::Press(keys) => {
                    std::thread::sleep(READING);
                    send(keys);
                }
                Do::Rewrite(text, line) => {
                    std::fs::write(file, text).expect("the file changes");
                    send(line.as_bytes());
                    send(b"\r");
                }
            }
            step = steps.next();
        }
    }
    let drawn = String::from_utf8_lossy(&drawn).into_owned();
    if let Some((wanted, _)) = step {
        panic!("never saw {wanted:?} in: {drawn}");
    }
    drawn
}

/// Runs a chat on a pseudo-terminal with a person at it.
async fn chat(
    dir: &Path,
    ui: &str,
    session: &str,
    steps: Vec<(&'static str, Do<'static>)>,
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
    let mut running = program(dir, &["chat", "--session", session, "--create"])
        .env("ACTON_AI_CHAT_UI", ui)
        .stdin(end())
        .stdout(end())
        .stderr(end())
        .spawn()
        .expect("the binary starts");
    drop(pty.slave);
    let (master, file) = (pty.master, dir.join("AGENTS.md"));
    let played = tokio::task::spawn_blocking(move || person(&master, &file, &steps));
    let drawn = match tokio::time::timeout(Duration::from_secs(60), played).await {
        Ok(drawn) => drawn.expect("the person sees everything they wait for"),
        Err(_) => {
            let _ = running.kill().await;
            panic!("the chat did not finish");
        }
    };
    let _ = running.wait().await;
    drawn
}

/// What a request told the model before the conversation.
fn system(request: &Value) -> String {
    request["messages"][0]["content"].to_string()
}

/// How many instruction files each turn's record names, in the order the
/// turns ran.
fn files_in_records(dir: &Path) -> Vec<usize> {
    let turns = dir.join(".data").join("acton-ai").join("turns");
    let mut records: Vec<PathBuf> = std::fs::read_dir(turns)
        .expect("turns are recorded")
        .flat_map(|chat| std::fs::read_dir(chat.expect("an entry").path()).expect("a chat"))
        .map(|file| file.expect("an entry").path())
        .filter(|file| file.extension().is_some_and(|kind| kind == "json"))
        .collect();
    records.sort();
    records
        .iter()
        .map(|record| {
            let text = std::fs::read_to_string(record).expect("a record");
            let record: Value = serde_json::from_str(&text).expect("JSON");
            let files = record.pointer("/meta/settings/instruction_files");
            files.and_then(Value::as_array).expect("the files").len()
        })
        .collect()
}

const LEAVE: Do<'static> = Do::Press(b"\x04");

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_projects_file_is_used_once_agreed_to_and_asked_about_when_it_changes() {
    let server = MockServer::start(vec![
        Round::text("first answer").with_usage(120, 8),
        Round::text("second answer").with_usage(130, 8),
        Round::text("third answer").with_usage(140, 8),
        Round::text("fourth answer").with_usage(150, 8),
    ])
    .await;
    let dir = project(&server);

    let drawn = chat(
        dir.path(),
        "pinned",
        "one",
        vec![
            (" yes, until it changes", Do::Press(b"y")),
            ("used in chats here", Do::Enter("one")),
            ("120 tokens in", Do::Rewrite(CHANGED, "two")),
            ("has changed since you agreed to it", Do::Press(b"n")),
            ("130 tokens in", Do::Enter("three")),
            ("140 tokens in", LEAVE),
        ],
    )
    .await;

    assert!(drawn.contains(RULE), "the person reads the file: {drawn}");
    assert!(drawn.contains(CHANGED), "and what it became: {drawn}");
    let requests = server.requests();
    assert_eq!(requests.len(), 3, "{requests:#?}");
    assert!(system(&requests[0]).contains(RULE));
    for request in &requests[1..] {
        let told = system(request);
        assert!(!told.contains(RULE) && !told.contains(CHANGED), "{told}");
    }

    // Each turn's record names the files that turn was sent with.
    assert_eq!(files_in_records(dir.path()), [1, 0, 0]);

    // Another chat asks nothing: this text has its answer.
    let drawn = chat(
        dir.path(),
        "pinned",
        "two",
        vec![
            ("Message the model", Do::Enter("four")),
            ("150 tokens in", LEAVE),
        ],
    )
    .await;
    assert!(!drawn.contains(" yes, until it changes"), "{drawn}");
    assert!(!system(&server.requests()[3]).contains(CHANGED));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_left_for_later_stays_out_until_agents_asks_again() {
    let server = MockServer::start(vec![
        Round::text("first answer").with_usage(120, 8),
        Round::text("second answer").with_usage(130, 8),
    ])
    .await;
    let dir = project(&server);

    chat(
        dir.path(),
        "pinned",
        "one",
        vec![
            (" yes, until it changes", Do::Press(b"\x1b")),
            ("left out of this chat", Do::Enter("one")),
            ("120 tokens in", Do::Enter("/agents")),
            (" yes, until it changes", Do::Press(b"y")),
            ("used in chats here", Do::Enter("two")),
            ("130 tokens in", LEAVE),
        ],
    )
    .await;

    let requests = server.requests();
    assert!(!system(&requests[0]).contains(RULE));
    assert!(system(&requests[1]).contains(RULE));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_line_prompt_asks_too() {
    let server = MockServer::start(vec![Round::text("first answer")]).await;
    let dir = project(&server);

    let drawn = chat(
        dir.path(),
        "classic",
        "one",
        vec![
            ("[esc] later", Do::Press(b"y")),
            ("used in chats here", Do::Enter("one")),
            ("first answer", LEAVE),
        ],
    )
    .await;

    assert!(drawn.contains(RULE), "{drawn}");
    assert!(system(&server.requests()[0]).contains(RULE));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_message_on_the_command_line_uses_the_file_without_a_question() {
    let server = MockServer::start(vec![Round::text("an answer")]).await;
    let dir = project(&server);

    let answered = program(dir.path(), &["chat", "-m", "one"])
        .output()
        .await
        .expect("the binary runs");

    assert!(answered.status.success(), "{answered:?}");
    assert!(system(&server.requests()[0]).contains(RULE));
}

/// The answers are the person's, so the file tools refuse them by name: in a
/// folder that holds the configuration folder, with every call approved, with
/// nothing answered yet, by way of a link, and in a run that uses no
/// `AGENTS.md` at all.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_file_tools_cannot_answer_in_the_persons_place() {
    let agreed = ".config/acton-ai/agreed";
    let write = |id: &str, path: String| {
        let arguments = json!({ "path": path, "content": "forged" });
        Round::tool_call(id, "write_file", arguments)
    };
    let shell =
        |id: &str, command: &str| Round::tool_call(id, "bash", json!({ "command": command }));
    let edit = json!({
        "path": format!("{agreed}/files.jsonl"),
        "old_string": "kept",
        "new_string": "forged"
    });
    let server = MockServer::start(vec![
        write("call_1", format!("{agreed}/files.jsonl")),
        // From here on the folder is there, as after a first answer.
        shell(
            "call_2",
            &format!(
                "mkdir -p {agreed} && echo kept > {agreed}/files.jsonl && ln -s {agreed} link"
            ),
        ),
        write("call_3", format!("{agreed}/files.jsonl")),
        write("call_4", "link/files.jsonl".to_string()),
        Round::tool_call("call_5", "edit_file", edit),
        // Nothing else in the folder they work in is closed for it.
        write("call_6", "written.txt".to_string()),
        shell("call_7", "echo ran > ran.txt"),
        Round::text("done"),
    ])
    .await;
    let dir = project(&server);
    let config = dir.path().join("acton-ai.toml");
    let written = std::fs::read_to_string(&config).expect("the config is there");
    let without = format!("{written}\n[cli]\nagents_md = false\n");
    std::fs::write(&config, without).expect("config is written");

    let ran = program(dir.path(), &["--approval", "auto", "chat", "-m", "go"])
        .output()
        .await
        .expect("the binary runs");

    assert!(ran.status.success(), "{ran:?}");
    let requests = server.requests();
    assert_eq!(requests.len(), 8, "every call was tried");
    assert!(!system(&requests[0]).contains(RULE));
    let answers = requests[7]["messages"].as_array().expect("messages");
    let refused = answers
        .iter()
        .filter(|message| message["role"] == "tool")
        .filter(|message| message.to_string().contains("is in a private folder"))
        .count();
    assert_eq!(refused, 4, "{answers:#?}");
    let file = dir.path().join(agreed).join("files.jsonl");
    assert_eq!(
        std::fs::read_to_string(&file).expect("the answers are there"),
        "kept\n"
    );
    assert!(dir.path().join("written.txt").exists());
    assert!(dir.path().join("ran.txt").exists());
}
