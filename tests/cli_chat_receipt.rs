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
use serde_json::{json, Value};
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tempfile::TempDir;

/// The key the provider is called with. It must not reach the record.
const KEY: &str = "sk-test-0123456789abcdef";

fn project(server: &MockServer, cli: &str) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    configure(dir.path(), server, "scripted", cli);
    dir
}

/// Writes the project's config, for the model it is to ask.
fn configure(dir: &Path, server: &MockServer, model: &str, cli: &str) {
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "{model}"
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
    std::fs::write(dir.join("acton-ai.toml"), config).expect("config is written");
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

/// Plays a person who sends one message, waits for the line under the
/// turn, and leaves. Returns everything the chat drew.
fn person_with_one_message(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut sent, mut left) = (false, false);
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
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
        // The box is ready for the next message once the status row names
        // the setup the turn was made with.
        if !left && contains(&drawn, b"recorded ") && contains(&drawn, b"setup ") {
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
        // Its config is the person's own.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        // The folder's own config is the person's, and agreed to.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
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
    (on_a_terminal(dir.path(), person).await.left, dir)
}

/// What a terminal showed of a chat.
struct Shown {
    /// What was left on it when the chat ended, scrollback included.
    left: String,
    /// Everything that was ever drawn, the rows at the bottom too, with
    /// the terminal's instructions still in it.
    ever: String,
}

/// Runs the chat in `dir` on a pseudo-terminal with `person` at it.
async fn on_a_terminal(dir: &Path, person: fn(&OwnedFd) -> Vec<u8>) -> Shown {
    let size = nix::pty::Winsize {
        ws_row: 60,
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

    let mut chat = chat_on(&pty.slave, dir);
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
    let mut terminal = vt100::Parser::new(60, 100, 1_000);
    terminal.process(&drawn);
    Shown {
        left: terminal.screen().contents(),
        ever: String::from_utf8_lossy(&drawn).into_owned(),
    }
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
        .filter(|file| {
            file.extension()
                .is_some_and(|extension| extension == "json")
        })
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

    // The record names what the turn was made with, and the chat shows
    // that id: whole in the receipt, its end in the row at the bottom.
    let setup = record["meta"]["setup"]["id"]
        .as_str()
        .expect("the record names its setup");
    assert!(setup.starts_with("setup_"), "{setup}");
    assert_eq!(record["meta"]["setup"]["provider"], json!("local"));
    assert_eq!(record["meta"]["setup"]["parts"]["model"], json!("scripted"));
    assert!(shown.contains(&format!("setup    {setup}")), "{shown}");
    assert!(!shown.contains("setup changed"), "{shown}");
    let setup_as_stored = serde_json::to_string(&record["meta"]["setup"]).expect("JSON");
    assert!(!setup_as_stored.contains(KEY), "{setup_as_stored}");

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

/// The setup a record says its turn was made with.
fn setup_of(record: &Path) -> String {
    let written = std::fs::read_to_string(record).expect("the record reads");
    let record: serde_json::Value = serde_json::from_str(&written).expect("the record is JSON");
    record["meta"]["setup"]["id"]
        .as_str()
        .expect("the record names its setup")
        .to_string()
}

#[tokio::test]
async fn a_chat_taken_up_again_with_another_model_says_its_setup_changed() {
    let server = MockServer::start(vec![
        Round::text("first answer").with_usage(100, 10),
        Round::text("second answer").with_usage(200, 10),
        Round::text("third answer").with_usage(300, 10),
    ])
    .await;
    let dir = project(&server, "");

    let first = on_a_terminal(dir.path(), person_with_one_message)
        .await
        .left;
    assert!(first.contains("first answer"), "{first}");
    assert!(!first.contains("setup changed"), "{first}");

    // The same chat, the same way: nothing is said.
    let second = on_a_terminal(dir.path(), person_with_one_message)
        .await
        .left;
    assert!(second.contains("second answer"), "{second}");
    assert!(!second.contains("setup changed"), "{second}");

    // The same chat, asked of another model.
    configure(dir.path(), &server, "another-model", "");
    let Shown { left: third, ever } = on_a_terminal(dir.path(), person_with_one_message).await;
    assert!(third.contains("third answer"), "{third}");

    let files = records(dir.path());
    assert_eq!(files.len(), 3, "{files:?}");
    let (was, same, now) = (
        setup_of(&files[0]),
        setup_of(&files[1]),
        setup_of(&files[2]),
    );
    assert_eq!(was, same);
    assert_ne!(was, now);
    let tail = |id: &str| id[id.len() - 6..].to_string();
    assert!(
        third.contains(&format!(
            "setup changed since the last turn: model · was …{}, now …{}",
            tail(&was),
            tail(&now)
        )),
        "{third}"
    );
    // The row at the bottom names the setup the chat is now made with.
    assert!(
        ever.contains(&format!("another-model · setup {}", tail(&now))),
        "{ever:?}"
    );
}

#[tokio::test]
async fn records_past_the_size_limit_go_oldest_first_and_the_chat_says_so() {
    let server = MockServer::start(vec![Round::text("an answer").with_usage(100, 10)]).await;
    let dir = project(&server, "record_chat_max_mb = 1");
    // An earlier conversation left a record of 2 MiB, and a file of the
    // person's own beside it.
    let old = dir
        .path()
        .join(".data")
        .join("acton-ai")
        .join("turns")
        .join("conv_01aaaaaaaaaaaaaaaaaaaaaaaa");
    std::fs::create_dir_all(&old).expect("a folder");
    let old_record = old.join("turn_01aaaaaaaaaaaaaaaaaaaaaaaa.json");
    std::fs::write(&old_record, vec![b' '; 2 * 1024 * 1024]).expect("an old record");
    let notes = old.join("notes.txt");
    std::fs::write(&notes, "mine").expect("a file");

    let shown = on_a_terminal(dir.path(), person_with_one_message)
        .await
        .left;
    assert!(
        shown.contains(
            "Removed 1 older turn record, 2 MB, to keep the records under 1 MB (record_chat_max_mb)."
        ),
        "{shown}"
    );
    assert!(!old_record.exists(), "the old record went");
    assert!(notes.exists(), "nothing else in its folder did");
    // The turn that was just recorded is kept.
    let files = records(dir.path());
    assert_eq!(files.len(), 1, "{files:?}");
    assert!(setup_of(&files[0]).starts_with("setup_"));
}

/// Sends one message with `chat -m`, with no terminal.
async fn one_shot(dir: &Path, message: &str) -> std::process::Output {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .args(["chat", "--session", "receipts", "--create", "-m", message])
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        // Its config is the person's own.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .output()
        .await
        .expect("the binary runs")
}

/// Plays a person who opens the chat, asks for the receipt before sending
/// anything, and leaves once it is shown.
fn person_who_only_asks_for_the_receipt(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut asked_for_it, mut left) = (false, false);
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        if !asked_for_it && contains(&drawn, b"Message the model") {
            send(b"/receipt\r");
            asked_for_it = true;
        }
        let shown = contains(&drawn, b".json") || contains(&drawn, b"on record yet");
        if !left && asked_for_it && shown {
            send(b"\x04");
            left = true;
        }
    }
    drawn
}

#[tokio::test]
async fn a_one_shot_message_is_recorded_like_a_turn_of_the_chat() {
    let server = MockServer::start(vec![Round::text("It has 15 lines.").with_usage(900, 12)]).await;
    let dir = project(&server, "");

    let output = one_shot(dir.path(), "how many lines?").await;

    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        "It has 15 lines."
    );
    let files = records(dir.path());
    assert_eq!(files.len(), 1, "{files:?}");
    let text = std::fs::read_to_string(&files[0]).expect("the record is read");
    assert!(!text.contains(KEY), "the key is in the record");
    let record: Value = serde_json::from_str(&text).expect("the record is JSON");
    assert_eq!(record["meta"]["command"], "chat");
    assert_eq!(record["meta"]["session"], "receipts");
    assert_eq!(record["meta"]["status"], "completed");
    assert_eq!(record["meta"]["input"]["stdin"], "how many lines?");
    assert_eq!(record["meta"]["answer"]["text"], "It has 15 lines.");
    assert!(
        record["meta"]["setup"]["id"].is_string(),
        "{}",
        record["meta"]
    );

    // The chat, opened on the same conversation, shows that turn's receipt.
    let shown = on_a_terminal(dir.path(), person_who_only_asks_for_the_receipt).await;
    let name = files[0]
        .file_name()
        .and_then(|name| name.to_str())
        .expect("a file name");
    assert!(shown.ever.contains(name), "{}", shown.ever);
    assert!(shown.ever.contains("900 in"), "{}", shown.ever);
}

#[tokio::test]
async fn a_one_shot_message_that_fails_leaves_its_record_and_one_told_not_to_record_leaves_none() {
    // Every try is refused, so the turn fails.
    let server = MockServer::start(vec![Round::server_error(); 8]).await;
    let dir = project(&server, "");

    let output = one_shot(dir.path(), "hello").await;

    assert_ne!(output.status.code(), Some(0), "{output:?}");
    let files = records(dir.path());
    assert_eq!(files.len(), 1, "{files:?}");
    let record: Value =
        serde_json::from_str(&std::fs::read_to_string(&files[0]).expect("the record is read"))
            .expect("the record is JSON");
    assert_eq!(record["meta"]["status"], "failed");

    let server = MockServer::start(vec![Round::text("hi")]).await;
    let quiet = project(&server, "record_chat = false");
    let output = one_shot(quiet.path(), "hello").await;
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(records(quiet.path()).is_empty());
}

/// Plays a person who sends a message, asks for a case of the turn, keeps
/// what the model proposes, and leaves.
fn person_who_keeps_a_case(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut sent, mut asked_for_it, mut kept, mut left) = (false, false, false, false);
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        if !sent && contains(&drawn, b"Message the model") {
            send(b"how many lines?\r");
            sent = true;
        }
        if !asked_for_it && contains(&drawn, b"recorded ") {
            send(b"/case\r");
            asked_for_it = true;
        }
        if !kept && contains(&drawn, b"Keep it with") {
            send(b"/case keep\r");
            kept = true;
        }
        if !left && (contains(&drawn, b"added case") || contains(&drawn, b"not kept")) {
            send(b"\x04");
            left = true;
        }
    }
    drawn
}

#[tokio::test]
async fn a_turn_is_kept_as_a_case_with_the_check_the_model_proposes() {
    let server = MockServer::start(vec![
        Round::text("It has 15 lines.").with_usage(900, 12),
        // The suggestion is a request of its own.
        Round::text(r#"Here you go: {"id": "Line count", "expect": {"contains": "15"}}"#)
            .with_usage(300, 20),
    ])
    .await;
    let dir = project(&server, "");

    let shown = on_a_terminal(dir.path(), person_who_keeps_a_case).await;

    assert!(shown.ever.contains("line-count"), "{}", shown.ever);
    assert!(
        shown.ever.contains("this turn's answer passes it"),
        "{}",
        shown.ever
    );
    assert!(shown.ever.contains("300 in"), "{}", shown.ever);
    let dataset = std::fs::read_to_string(dir.path().join("cases.jsonl"))
        .unwrap_or_else(|error| panic!("no dataset was written ({error}): {}", shown.ever));
    let case: Value = serde_json::from_str(dataset.trim()).expect("one case, as JSON");
    assert_eq!(case["id"], "line-count");
    assert_eq!(case["input"], "how many lines?");
    assert_eq!(case["expect"], json!({ "contains": "15" }));
    assert_eq!(case["meta"]["job"], "chat");

    // The suggestion asked the model apart from the conversation: it was
    // sent the turn as text, with no tools, and joined no history.
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    let asked = requests[1]["messages"].to_string();
    assert!(asked.contains("It has 15 lines."), "{asked}");
    assert!(asked.contains("how many lines?"), "{asked}");
    assert!(
        requests[1]["tools"].as_array().is_none_or(Vec::is_empty),
        "{}",
        requests[1]["tools"]
    );
    // One record: the suggestion is no turn of the conversation.
    assert_eq!(records(dir.path()).len(), 1);
}

/// Plays a person who asks for a case of a turn and quits while the model
/// is still being asked.
fn person_who_quits_while_a_check_is_proposed(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut sent, mut asked_for_it, mut left) = (false, false, false);
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        if !sent && contains(&drawn, b"Message the model") {
            send(b"how many lines?\r");
            sent = true;
        }
        if !asked_for_it && contains(&drawn, b"recorded ") {
            send(b"/case\r");
            asked_for_it = true;
        }
        if !left && contains(&drawn, b"Asking the model") {
            send(b"\x04");
            left = true;
        }
    }
    drawn
}

#[tokio::test]
async fn quitting_while_a_check_is_proposed_skips_it_and_leaves_the_chat() {
    let server = MockServer::start(vec![
        Round::text("It has 15 lines.").with_usage(900, 12),
        // A proposal that takes far longer than the test waits for the
        // chat to end.
        Round::text_by_word(&"word ".repeat(120)).paced(Duration::from_secs(1)),
    ])
    .await;
    let dir = project(&server, "");

    let began = std::time::Instant::now();
    let shown = on_a_terminal(dir.path(), person_who_quits_while_a_check_is_proposed).await;

    assert!(
        began.elapsed() < Duration::from_secs(20),
        "the chat stayed open: {}",
        shown.ever
    );
    assert!(shown.ever.contains("Asking the model"), "{}", shown.ever);
    assert!(!dir.path().join("cases.jsonl").exists());
}

/// Plays a person who sends a message, asks what the model was sent, and
/// leaves.
fn person_who_asks_for_the_context(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut sent, mut asked_for_it, mut left) = (false, false, false);
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        if !sent && contains(&drawn, b"Message the model") {
            send(b"how many lines?\r");
            sent = true;
        }
        if !asked_for_it && contains(&drawn, b"recorded ") {
            send(b"/context\r");
            asked_for_it = true;
        }
        if !left && contains(&drawn, b"the parts are estimates") {
            send(b"\x04");
            left = true;
        }
    }
    drawn
}

#[tokio::test]
async fn the_chat_shows_what_the_last_request_carried_from_the_turns_record() {
    let server = MockServer::start(vec![Round::text("It has 15 lines.").with_usage(900, 12)]).await;
    let dir = project(&server, "");

    let shown = on_a_terminal(dir.path(), person_who_asks_for_the_context).await;

    assert!(
        shown.ever.contains("What the model no longer has"),
        "{}",
        shown.ever
    );
    assert!(
        shown.ever.contains("counted by the provider"),
        "{}",
        shown.ever
    );
    assert!(shown.ever.contains("request 1 of turn"), "{}", shown.ever);

    // The record says how large the history was and how much room it had,
    // which is where the screen read it.
    let files = records(dir.path());
    let record: Value =
        serde_json::from_str(&std::fs::read_to_string(&files[0]).expect("the record is read"))
            .expect("the record is JSON");
    let context = &record["rounds"][0]["context"];
    assert!(context["history_tokens"].as_u64().is_some(), "{context}");
    assert!(context["history_room"].as_u64().is_some(), "{context}");
    assert!(context.get("left_out").is_none(), "{context}");
    assert!(shown.ever.contains("left out"), "{}", shown.ever);
}

/// Plays a person who sends a message, writes a check for the turn, runs
/// the turn twice more, and leaves.
fn person_who_runs_a_turn_again(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut sent, mut checked, mut asked_for_it, mut started, mut left) =
        (false, false, false, false, false);
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        if !sent && contains(&drawn, b"Message the model") {
            send(b"how many lines?\r");
            sent = true;
        }
        if !checked && contains(&drawn, b"recorded ") {
            send(b"/case {\"contains\": \"15\"}\r");
            checked = true;
        }
        if !asked_for_it && contains(&drawn, b"added case") {
            send(b"/again 2\r");
            asked_for_it = true;
        }
        // The model is paid for by the request, so the runs wait for a go.
        if !started && contains(&drawn, b"Start with") {
            send(b"/again go\r");
            started = true;
        }
        if !left
            && (contains(&drawn, b"pass rate")
                || contains(&drawn, b"runs finished")
                || contains(&drawn, b"cannot be run again"))
        {
            send(b"\x04");
            left = true;
        }
    }
    drawn
}

#[tokio::test]
async fn a_turn_is_run_again_on_copies_of_the_files_and_counted_on_the_chats_cap() {
    let server = MockServer::start(vec![
        Round::text("It has 15 lines.").with_usage(900, 12),
        // Each run again is a request of its own.
        Round::text("It has 15 lines.").with_usage(100_000, 12),
        Round::text("I count 14.").with_usage(100_000, 12),
    ])
    .await;
    let dir = project(&server, "");
    // A repository, so that each run can have a copy. The chat's own data
    // is under the same folder in this test, and stays out of the copies.
    std::fs::write(dir.path().join(".gitignore"), ".data/\n.config/\n").expect("written");
    a_repository(dir.path());

    let shown = on_a_terminal(dir.path(), person_who_runs_a_turn_again).await;

    assert!(
        shown.ever.contains("each run on its own copy of the files"),
        "{}",
        shown.ever
    );
    assert!(
        shown.ever.contains("1 of 2 passed, pass rate 50.0%"),
        "{}",
        shown.ever
    );
    // Each run asked the model what the turn was asked, apart from the chat.
    let requests = server.requests();
    assert_eq!(requests.len(), 3);
    for run in &requests[1..] {
        let asked = run["messages"].to_string();
        assert!(asked.contains("how many lines?"), "{asked}");
        assert!(!asked.contains("It has 15 lines."), "{asked}");
    }
    // The runs' spend is on the chat's books: two requests of 100,000
    // tokens in at $3 a million, beside the turn's own.
    assert!(shown.ever.contains("$0.60"), "{}", shown.ever);
    // Their records are kept beside the turns', and the conversation has
    // the one turn it had.
    let again = dir.path().join(".data").join("acton-ai").join("again");
    let kept: Vec<_> = std::fs::read_dir(&again)
        .unwrap_or_else(|error| panic!("no records of the runs ({error}): {}", shown.ever))
        .flatten()
        // The conversation's turns, and one folder for each `/again` of one.
        .flat_map(|conversation| std::fs::read_dir(conversation.path()).into_iter().flatten())
        .flatten()
        .flat_map(|turn| std::fs::read_dir(turn.path()).into_iter().flatten())
        .flatten()
        .flat_map(|batch| {
            std::fs::read_dir(batch.path().join("records"))
                .into_iter()
                .flatten()
        })
        .flatten()
        .collect();
    assert_eq!(kept.len(), 2, "{kept:?}");
    assert_eq!(records(dir.path()).len(), 1);
    // Nothing of the runs is left in the workspace.
    let status = std::process::Command::new("git")
        .arg("-C")
        .arg(dir.path())
        .args(["status", "--porcelain"])
        .output()
        .expect("git runs");
    assert_eq!(
        String::from_utf8_lossy(&status.stdout).trim(),
        "?? cases.jsonl"
    );
}

/// Makes the folder a git repository with everything in it committed.
fn a_repository(dir: &Path) {
    for arguments in [
        &["init", "--quiet"][..],
        &["add", "."],
        &[
            "-c",
            "user.name=A Person",
            "-c",
            "user.email=person@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "first",
        ],
    ] {
        let done = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(arguments)
            .output()
            .expect("git runs");
        assert!(done.status.success(), "{done:?}");
    }
}

/// Plays the person: sends a message, has the turn run once more, starts
/// the run, and leaves when its records are named.
fn person_who_runs_a_turn_once_more(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut sent, mut asked_for_it, mut started, mut left) = (false, false, false, false);
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        if !sent && contains(&drawn, b"Message the model") {
            send(b"tidy up\r");
            sent = true;
        }
        if !asked_for_it && contains(&drawn, b"recorded ") {
            send(b"/again 1\r");
            asked_for_it = true;
        }
        if !started && contains(&drawn, b"Start with") {
            send(b"/again go\r");
            started = true;
        }
        if !left
            && (contains(&drawn, b"records in")
                || contains(&drawn, b"runs did not finish")
                || contains(&drawn, b"cannot be run again"))
        {
            send(b"\x04");
            left = true;
        }
    }
    drawn
}

/// What the run again was told about its tool call: the request it made
/// after the call, as text.
fn told_after_the_call(server: &MockServer) -> String {
    let requests = server.requests();
    assert_eq!(requests.len(), 3, "the turn, and the run's two requests");
    requests[2]["messages"].to_string()
}

#[tokio::test]
async fn a_sandbox_not_shown_to_hold_a_command_gets_no_automatic_approval() {
    let server = MockServer::start(vec![
        Round::text("Tidied.").with_usage(900, 12),
        Round::tool_call(
            "call_1",
            "bash",
            json!({ "command": "echo made > made.txt" }),
        )
        .with_usage(1_000, 12),
        Round::text("Tidied.").with_usage(1_000, 12),
    ])
    .await;
    // A sandbox is configured, and with hardening off it confines no
    // write: what a system that cannot enforce one looks like.
    let dir = project(&server, "\n[sandbox]\nhardening = \"off\"\n");
    std::fs::write(dir.path().join(".gitignore"), ".data/\n.config/\n").expect("written");
    a_repository(dir.path());

    let shown = on_a_terminal(dir.path(), person_who_runs_a_turn_once_more).await;

    assert!(
        shown
            .ever
            .contains("no proof the sandbox protects your files here"),
        "{}",
        shown.ever
    );
    assert!(!shown.ever.contains("run without asking"), "{}", shown.ever);
    let told = told_after_the_call(&server);
    assert!(told.contains("`bash` is not approved"), "{told}");
    // Neither the run nor the test write left anything in the real folder.
    let status = std::process::Command::new("git")
        .arg("-C")
        .arg(dir.path())
        .args(["status", "--porcelain"])
        .output()
        .expect("git runs");
    assert_eq!(String::from_utf8_lossy(&status.stdout).trim(), "");
}

/// Plays a person who changes the temperature before the first message,
/// then has that turn run once more.
fn person_who_changes_the_temperature_first(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    // What is waited for, and what is typed when it has been drawn.
    let mut steps = [
        // The project's AGENTS.md is shown first.
        (&b" yes, until it changes"[..], &b"y"[..]),
        (b"used in chats here", b"/settings temperature 0.3\r"),
        (b"From your next message", b"tidy up\r"),
        (b"recorded ", b"/again 1\r"),
        (b"Start with", b"/again go\r"),
        (b"records in", b"\x04"),
    ]
    .into_iter()
    .peekable();
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        if let Some((_, typed)) = steps.next_if(|(seen, _)| contains(&drawn, seen)) {
            if typed == b"y" {
                // A key pressed before the question is read is no answer.
                std::thread::sleep(Duration::from_millis(1500));
            }
            send(typed);
        }
    }
    drawn
}

#[tokio::test]
async fn a_run_again_sends_the_request_the_turn_sent() {
    let server = MockServer::start(vec![
        Round::text("Tidied.").with_usage(900, 12),
        Round::text("Tidied.").with_usage(900, 12),
    ])
    .await;
    let dir = project(
        &server,
        "default_system_prompt = \"Answer as a pirate would.\"",
    );
    let file = dir.path().join("acton-ai.toml");
    let config = std::fs::read_to_string(&file).expect("the config is read");
    std::fs::write(
        &file,
        config.replace("api_key =", "temperature = 0.9\ntop_p = 0.5\napi_key ="),
    )
    .expect("the config is written");
    std::fs::write(dir.path().join("AGENTS.md"), "Say arr.\n").expect("written");
    std::fs::write(dir.path().join(".gitignore"), ".data/\n.config/\n").expect("written");
    a_repository(dir.path());

    let shown = on_a_terminal(dir.path(), person_who_changes_the_temperature_first).await;

    let requests = server.requests();
    assert_eq!(requests.len(), 2, "{}", shown.ever);
    let [turn, run] = [&requests[0], &requests[1]];
    assert_eq!(turn["temperature"], json!(0.3), "{turn}");
    assert_eq!(turn["top_p"], json!(0.5), "{turn}");
    let system = turn["messages"][0]["content"].to_string();
    assert!(system.contains("Answer as a pirate would."), "{system}");
    assert!(system.contains("Say arr."), "{system}");
    assert!(system.contains("Today's date is"), "{system}");
    // A run has fewer tools. Everything else is the turn's request.
    let but_for_the_tools = |request: &Value| {
        let mut request = request.clone();
        if let Some(fields) = request.as_object_mut() {
            fields.remove("tools");
        }
        request
    };
    assert_eq!(but_for_the_tools(run), but_for_the_tools(turn));
    assert!(
        shown.ever.contains("sent as the turn was"),
        "{}",
        shown.ever
    );
}

#[tokio::test]
async fn a_run_again_does_not_fetch_from_the_web_unless_the_policy_allows_it() {
    let server = MockServer::start(vec![
        Round::text("Fetched.").with_usage(900, 12),
        Round::tool_call(
            "call_1",
            "web_fetch",
            // A name that could be fetched, and that leads nowhere.
            json!({ "url": "http://nobody.invalid/never", "method": "POST" }),
        )
        .with_usage(1_000, 12),
        Round::text("Fetched.").with_usage(1_000, 12),
    ])
    .await;
    let dir = project(&server, "");
    std::fs::write(dir.path().join(".gitignore"), ".data/\n.config/\n").expect("written");
    a_repository(dir.path());

    let shown = on_a_terminal(dir.path(), person_who_runs_a_turn_once_more).await;

    // Whether or not this system's sandbox holds a command to the copy,
    // no sandbox holds back a request to a server.
    let told = told_after_the_call(&server);
    assert!(
        told.contains("`web_fetch` is not approved"),
        "{told}\n{}",
        shown.ever
    );
}

/// Plays the person: sends a message, asks for the receipt once the turn
/// is recorded, and leaves when the receipt has named the record.
fn person_who_reads_the_receipt(terminal: &OwnedFd) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let (mut sent, mut asked_for_it, mut left) = (false, false, false);
    let mut told = 0;
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        if !sent && contains(&drawn, b"Message the model") {
            send(b"what changed?\r");
            sent = true;
        }
        if !asked_for_it && contains(&drawn, b"recorded ") && contains(&drawn, b"setup ") {
            send(b"/receipt\r");
            asked_for_it = true;
        }
        // The receipt ends with where the record is.
        if !left && asked_for_it && contains(&drawn, b".json") {
            send(b"\x04");
            left = true;
        }
    }
    drawn
}

#[tokio::test]
async fn the_pages_a_turn_drew_on_are_listed_under_its_answer_and_in_its_receipt() {
    // Nothing listens at the address the model asks for, so the page does
    // not open, and the list says so whatever the answer claims.
    let server = MockServer::start(vec![
        Round::tool_call(
            "call_1",
            "web_fetch",
            json!({ "url": "http://127.0.0.1:9/release-notes" }),
        )
        .with_usage(900, 12),
        Round::text("According to the release notes, nothing changed.").with_usage(1_000, 12),
    ])
    .await;
    let dir = project(&server, "approval = \"auto\"");

    let shown = on_a_terminal(dir.path(), person_who_reads_the_receipt).await;

    let row = "failed to open  http://127.0.0.1:9/release-notes";
    // Under the answer and above the line on what the turn took.
    let (answer, sources, took) = (
        shown.left.find("According to the release notes"),
        shown.left.find("Sources"),
        shown.left.find("recorded "),
    );
    assert!(answer < sources && sources < took, "{}", shown.left);
    assert!(answer.is_some() && took.is_some(), "{}", shown.left);
    // Once under the turn, once in the receipt read from its record.
    assert_eq!(shown.left.matches(row).count(), 2, "{}", shown.left);
}

/// Plays a person who waits for each text to be drawn and then types what
/// belongs to it. Returns everything the chat drew.
fn typing(terminal: &OwnedFd, steps: &[(&str, &[u8])]) -> Vec<u8> {
    let send = |bytes: &[u8]| {
        let _ = nix::unistd::write(terminal, bytes);
    };
    let mut drawn = Vec::new();
    let mut chunk = [0_u8; 4096];
    let mut steps = steps.iter();
    let mut next = steps.next();
    let (mut told, mut since) = (0, 0);
    while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
        if read == 0 {
            break;
        }
        drawn.extend_from_slice(&chunk[..read]);
        let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
        if asked > told {
            let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
            send(format!("\x1b[{row};1R").as_bytes());
            told = asked;
        }
        if let Some((seen, typed)) = next {
            if contains(&drawn[since..], seen.as_bytes()) {
                if [ALLOW, USE_IT].contains(seen) {
                    // A key pressed before a person can have read the
                    // question is not taken for an answer.
                    std::thread::sleep(Duration::from_millis(1500));
                }
                since = drawn.len();
                send(typed);
                next = steps.next();
            }
        }
    }
    drawn
}

/// What the chat draws when it asks before a tool runs.
const ALLOW: &str = "Allow ";

/// What it draws when it asks about an instruction file.
const USE_IT: &str = "yes, until it changes";

/// Everything under `folder` that is named after a conversation, as the
/// name of the folder it is in and the conversation's ID.
fn of_conversations(folder: &Path) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("conv_") {
            let kind = folder.file_name().unwrap_or_default().to_string_lossy();
            let id = name.split('.').next().unwrap_or_default();
            found.push((kind.into_owned(), id.to_string()));
        } else {
            found.extend(of_conversations(&entry.path()));
        }
    }
    found.sort();
    found
}

/// What a chat keeps beside its database goes by the session and not by the
/// one time it was opened, so deleting the session finds all of it.
#[tokio::test]
async fn a_session_opened_twice_leaves_nothing_behind_when_it_is_deleted() {
    let write = json!({ "path": "notes.txt", "content": "new" });
    let server = MockServer::start(vec![
        Round::text("first answer"),
        Round::tool_call("call_1", "write_file", write),
        Round::text("second answer"),
        // The run that `/again` makes.
        Round::text("another answer"),
    ])
    .await;
    let dir = project(&server, "");

    on_a_terminal(dir.path(), |terminal| {
        typing(
            terminal,
            &[("Message the model", b"go\r"), ("recorded ", b"\x04")],
        )
    })
    .await;
    let shown = on_a_terminal(dir.path(), |terminal| {
        typing(
            terminal,
            &[
                ("Message the model", b"write it down\r"),
                (ALLOW, b"y"),
                ("recorded ", b"/case {\"contains\": \"answer\"}\r"),
                ("added case", b"/again 1\r"),
                // It costs money, by the prices in the config.
                ("Start with", b"/again go\r"),
                ("1 of 1 passed", b"\x04"),
            ],
        )
    })
    .await
    .left;
    assert!(shown.contains("1 of 1 passed"), "{shown}");

    let kept = of_conversations(&dir.path().join(".data"));
    let kinds: Vec<&str> = kept.iter().map(|(kind, _)| kind.as_str()).collect();
    assert_eq!(kinds, ["again", "kept", "turns", "typed"], "{kept:?}");
    assert!(kept.iter().all(|(_, id)| *id == kept[0].1), "{kept:?}");

    let deleted = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        .args(["session", "delete", "receipts", "--force"])
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .env("HOME", dir.path())
        .env("XDG_CONFIG_HOME", dir.path().join(".config"))
        .env("XDG_DATA_HOME", dir.path().join(".data"))
        .output()
        .await
        .expect("it runs");
    assert!(deleted.status.success(), "{deleted:?}");
    assert_eq!(of_conversations(&dir.path().join(".data")), []);
    assert!(
        dir.path().join("cases.jsonl").exists(),
        "it is the person's"
    );
}

/// Runs start with the check the person was shown, or are shown again.
#[tokio::test]
async fn runs_whose_check_changed_since_they_were_described_are_described_again() {
    let server = MockServer::start(vec![
        Round::text("first answer").with_usage(900, 12),
        Round::text("another answer").with_usage(900, 12),
    ])
    .await;
    let dir = project(&server, "");
    let shown = on_a_terminal(dir.path(), |terminal| {
        typing(
            terminal,
            &[
                ("Message the model", b"go\r"),
                ("recorded ", b"/again 1\r"),
                ("Start with", b"/case {\"contains\": \"answer\"}\r"),
                ("added case", b"/again go\r"),
                // Nothing has been asked of the model by then.
                ("check changed since", b"/again go\r"),
                ("1 of 1 passed", b"\x04"),
            ],
        )
    })
    .await
    .left;
    assert!(shown.contains("nothing was started"), "{shown}");
    assert!(shown.contains("1 of 1 passed"), "{shown}");
    assert_eq!(server.requests().len(), 2, "the turn and one run");
}

/// An `AGENTS.md` that was edited is asked about before the plan, so that the
/// runs as set now are sent it. An answer that the token limit cut off is
/// marked, by its run and in the sum.
#[tokio::test]
async fn an_edited_file_is_asked_about_before_runs_are_compared_with_it() {
    let server = MockServer::start(vec![
        Round::text("Arr, 15 lines.").with_usage(900, 12),
        Round::text("Arr, 15 lines.").with_usage(900, 12),
        Round::text("Ahoy, it")
            .with_usage(900, 12)
            .with_finish_reason("length"),
    ])
    .await;
    let dir = project(&server, "");
    std::fs::write(dir.path().join("AGENTS.md"), "Say arr.\n").expect("written");
    let shown = on_a_terminal(dir.path(), |terminal| {
        typing(
            terminal,
            &[
                (USE_IT, b"y"),
                ("used in chats here", b"how many lines?\r"),
                ("recorded ", b"/case {\"contains\": \"15\"}\r"),
                (
                    "added case",
                    b"!echo Say ahoy. > AGENTS.md && echo writ\"\"ten",
                ),
                // Typed at once, it is taken for pasted text.
                ("own command", b"\r"),
                ("written", b"/again 1 now\r"),
                (USE_IT, b"y"),
                ("Start with", b"/again go\r"),
                ("records in", b"\x04"),
            ],
        )
    })
    .await
    .left;
    for said in [
        "has changed since you agreed to it",
        "AGENTS.md  changed: +1 −1 lines",
        "a run as recorded that opens AGENTS.md finds it as it is now",
        "This answer is not complete: it reached its token limit (max_tokens).",
        "complete: the token limit (max_tokens) was reached",
    ] {
        assert!(shown.contains(said), "{said}: {shown}");
    }
    let requests = server.requests();
    let system = |at: usize| requests[at]["messages"][0]["content"].to_string();
    assert_eq!(requests.len(), 3, "the turn and two runs");
    assert!(system(0).contains("Say arr."), "{}", system(0));
    // The two runs can go out in either order.
    let ahoy = [1, 2].map(|at| system(at).contains("Say ahoy."));
    assert!(ahoy[0] != ahoy[1], "{ahoy:?}");
}

/// A turn is run as it was and as the chat is set now. What starts is what
/// the person was shown, also of the chat's own settings.
#[tokio::test]
async fn a_turn_is_compared_with_the_same_turn_as_the_chat_is_set_now() {
    let server = MockServer::start(vec![
        Round::text("It has 15 lines.").with_usage(100_000, 12),
        Round::text("It has 15 lines.").with_usage(100_000, 12),
        Round::text("It has 15 lines.").with_usage(100_000, 12),
    ])
    .await;
    let dir = project(&server, "");
    let shown = on_a_terminal(dir.path(), |terminal| {
        typing(
            terminal,
            &[
                ("Message the model", b"how many lines?\r"),
                ("recorded ", b"/case {\"contains\": \"15\"}\r"),
                ("added case", b"/again 1 now\r"),
                ("nothing to compare", b"/settings temperature 0.3\r"),
                ("From your next message", b"/again 1 now\r"),
                ("Start with", b"/settings temperature 0.7\r"),
                ("From your next message", b"/again go\r"),
                // Nothing has been asked of the model by then.
                ("settings changed since", b"/again go\r"),
                ("records in", b"\x04"),
            ],
        )
    })
    .await
    .left;
    for said in [
        "runs 2 more times: 1 as recorded, 1 as this chat is set now",
        "not set → 0.7",
        "the turn cost $0.30, so 2 like it is about $0.60",
        "recorded  ✓ passed",
        "set now   ✓ passed",
        "as recorded   1 of 1 passed",
        "as set now    1 of 1 passed",
        "no difference is shown",
        "a run can open cases.jsonl, with the check in it",
    ] {
        assert!(shown.contains(said), "{said}: {shown}");
    }
    // Said of the start that was not refused, and of no other.
    assert_eq!(shown.matches("Running, ").count(), 1, "{shown}");
    let requests = server.requests();
    assert_eq!(requests.len(), 3, "the turn and two runs");
    let (turn, runs) = requests.split_first().expect("three requests");
    assert_eq!(turn.get("temperature"), None);
    // Both are out at once, so either can be first.
    for temperature in [None, Some(&json!(0.7))] {
        let run = runs
            .iter()
            .find(|run| run.get("temperature") == temperature);
        let run = run.expect("a run was sent with it");
        assert_eq!(run["messages"], turn["messages"]);
    }
    // A comparison is no baseline: it is made in the chat and stays there.
    let mut folders = vec![dir.path().join(".data")];
    let mut records = 0;
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).expect("a folder") {
            let path = entry.expect("an entry").path();
            assert!(!path.ends_with("results.json"), "{path:?}");
            records += usize::from(path.ends_with("now/records"));
            if path.is_dir() {
                folders.push(path);
            }
        }
    }
    assert_eq!(records, 1);
}

/// The turn after a tool call is sent the call and its result, and so is a
/// run of that turn. A dataset is not written with them unasked, neither by
/// the chat nor by `acton-ai case`.
#[tokio::test]
async fn a_turn_after_a_tool_call_is_run_again_with_the_call_before_it() {
    let write = json!({ "path": "notes.txt", "content": "new" });
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "write_file", write),
        Round::text("first answer").with_usage(900, 12),
        Round::text("second answer").with_usage(900, 12),
        // The run that `/again` makes.
        Round::text("another answer").with_usage(900, 12),
    ])
    .await;
    let dir = project(&server, "");
    let shown = on_a_terminal(dir.path(), |terminal| {
        typing(
            terminal,
            &[
                ("Message the model", b"write it down\r"),
                (ALLOW, b"y"),
                ("recorded ", b"what did you write?\r"),
                ("recorded ", b"/case {\"contains\": \"answer\"}\r"),
                ("Nothing is written yet", b"/case keep calls\r"),
                ("added case", b"/again 1\r"),
                ("Start with", b"/again go\r"),
                ("1 of 1 passed", b"\x04"),
            ],
        )
    })
    .await
    .left;
    for line in ["1 earlier tool call", "write_file  notes.txt"] {
        assert!(shown.contains(line), "{line}: {shown}");
    }
    let dataset = std::fs::read_to_string(dir.path().join("cases.jsonl")).expect("a case");
    let case: Value = serde_json::from_str(dataset.trim()).expect("one case, as JSON");
    let history = case["history"].as_array().expect("a history");
    assert_eq!(history[1]["tool_calls"][0]["arguments"]["content"], "new");
    let result = history[2]["content"].as_str().expect("a result");

    let of_the_turn = records(dir.path())
        .into_iter()
        .find(|path| {
            let record = std::fs::read_to_string(path).expect("readable");
            record.contains("second answer")
        })
        .expect("the turn's record");
    let record = of_the_turn.to_str().expect("text");
    let case_of = |results: &'static [&'static str]| {
        let args = ["case", record, "--expect", "{\"contains\": \"answer\"}"];
        tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
            .current_dir(dir.path())
            .args(args)
            .args(results)
            .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
            .env("HOME", dir.path())
            .env("XDG_CONFIG_HOME", dir.path().join(".config"))
            .env("XDG_DATA_HOME", dir.path().join(".data"))
            .output()
    };
    let refused = case_of(&[]).await.expect("it runs");
    assert!(!refused.status.success(), "{refused:?}");
    assert!(refused.stdout.is_empty(), "{refused:?}");
    let said = String::from_utf8_lossy(&refused.stderr);
    for way in ["--results keep", "--results leave-out"] {
        assert!(said.contains(way), "{said}");
    }
    for (results, same) in [("keep", false), ("leave-out", true)] {
        let results: &[&str] = match results {
            "keep" => &["--results", "keep"],
            _ => &["--results", "leave-out"],
        };
        let made = case_of(results).await.expect("it runs");
        let said = String::from_utf8_lossy(&made.stderr);
        assert!(said.contains("1 tool call made before the turn"), "{said}");
        let case: Value = serde_json::from_slice(&made.stdout).expect("one case, as JSON");
        assert_eq!(case["history"][2]["content"] == result, same, "{case}");
    }

    let requests = server.requests();
    assert_eq!(requests.len(), 4, "{shown}");
    let (turn, run) = (&requests[2]["messages"], &requests[3]["messages"]);
    let roles: Vec<_> = (run.as_array().into_iter().flatten())
        .map(|message| message["role"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(
        roles,
        ["system", "user", "assistant", "tool", "assistant", "user"]
    );
    assert_eq!(turn, run);
}

/// What an earlier turn was sent is one command away, and so is the way
/// back. A new turn makes it the last one again.
#[tokio::test]
async fn the_person_goes_back_to_what_an_earlier_turn_was_sent() {
    let server = MockServer::start(vec![
        Round::text("first answer").with_usage(900, 12),
        Round::text("second answer").with_usage(950, 12),
    ])
    .await;
    let dir = project(&server, "");
    let shown = on_a_terminal(dir.path(), |terminal| {
        typing(
            terminal,
            &[
                ("Message the model", b"how many lines?\r"),
                ("recorded ", b"and words?\r"),
                ("recorded ", b"/context\r"),
                ("the turn before", b"/context earlier\r"),
                ("the one after", b"/context earlier\r"),
                ("No earlier turn", b"/context later\r"),
                ("the turn before", b"/context later\r"),
                ("no later one", b"\x04"),
            ],
        )
    })
    .await
    .ever;
    assert!(shown.contains("› how many lines?"), "{shown}");
    assert_eq!(server.requests().len(), 2, "no model is asked for it");
}

/// What the model had read before the turn counts in a run of it as well.
#[tokio::test]
async fn a_run_again_may_replace_the_files_that_the_turn_could() {
    let writes = || {
        let write = json!({ "path": "notes.txt", "content": "new" });
        Round::tool_call("call_2", "write_file", write)
    };
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "read_file", json!({ "path": "notes.txt" })),
        Round::text("first answer"),
        writes(),
        Round::text("second answer"),
        // The run that `/again` makes.
        writes(),
        Round::text("another answer"),
    ])
    .await;
    let dir = project(&server, "");
    std::fs::write(dir.path().join("notes.txt"), "old").expect("written");
    std::fs::write(dir.path().join(".gitignore"), ".data/\n.config/\n").expect("written");
    a_repository(dir.path());
    let shown = on_a_terminal(dir.path(), |terminal| {
        typing(
            terminal,
            &[
                ("Message the model", b"read it\r"),
                ("recorded ", b"write it down\r"),
                (ALLOW, b"y"),
                ("recorded ", b"/again 1\r"),
                ("Start with", b"/again go\r"),
                ("records in", b"\x04"),
            ],
        )
    })
    .await
    .left;

    let requests = server.requests();
    assert_eq!(requests.len(), 6, "{shown}");
    let told = |request: &Value| {
        let messages = request["messages"].as_array().cloned().unwrap_or_default();
        let last = messages.last().cloned().unwrap_or_default();
        last["content"].to_string()
    };
    for request in [&requests[3], &requests[5]] {
        let told = told(request);
        assert!(told.contains("bytes_written"), "{told}");
        assert!(!told.contains("rror"), "{told}");
    }
    // The copy that it runs on is of the file as the turn left it.
    assert!(!told(&requests[3]).contains("Nothing changed."));
    assert!(told(&requests[5]).contains("Nothing changed."));
}
