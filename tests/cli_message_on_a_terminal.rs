//! `chat -m` for a person who reads along: the answer arrives as it is
//! written, and Ctrl+C keeps what there is of it.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tempfile::TempDir;
use terminal::{on_a_terminal, until_it_ends, words, Then};
use tokio::process::Command;

fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = server.provider_toml("local", "scripted")
        + "\ncontext_window_tokens = 100000\n[persistence]\ndb_path = \"chats.db\"\n";
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

fn chat(dir: &Path, args: &[&str]) -> Command {
    let mut chat = Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    chat.current_dir(dir)
        .arg("--config")
        .arg(dir.join("acton-ai.toml"))
        .args(["chat", "--session", "s"])
        .args(args)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("TERM", "xterm")
        .env("ACTON_AI_CHAT_UI", "pinned")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    chat
}

fn slow(text: &str) -> Round {
    Round::text_by_word(text).paced(Duration::from_millis(400))
}

const LONG: &str = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi";

/// It could not be stopped at its third word if it came as a whole.
#[tokio::test]
async fn ctrl_c_keeps_the_part_of_the_answer_that_the_person_has_read() {
    let server = MockServer::start(vec![slow(LONG), Round::text("All of it.")]).await;
    let dir = project(&server);
    let asked = chat(dir.path(), &["--create", "-m", "Count."]);
    let (drawn, code) = until_it_ends(asked, &[(&["gamma"], Then::Interrupt)]).await;

    assert_eq!(code, Some(130), "{drawn}");
    let shown = words(&drawn).replace('\r', "");
    assert!(shown.contains("alpha beta gamma"), "{shown}");
    assert!(!shown.contains("kappa"), "{shown}");
    let said = "\nStopped. The answer so far is saved in session 's'.\n";
    assert!(shown.ends_with(said), "{shown}");

    let opened = on_a_terminal(
        chat(dir.path(), &[]),
        &[(&["Message the model", "gamma"], Then::Press(b"\x04"))],
    )
    .await;
    assert!(words(&opened).contains("alpha beta gamma"), "{opened}");

    // The same message again is another try, and not a second question.
    let again = chat(dir.path(), &["-m", "Count."]).output().await;
    let again = again.expect("the binary runs");
    assert_eq!(String::from_utf8_lossy(&again.stdout), "All of it.\n");
    let sent = server.requests()[1]["messages"].to_string();
    assert_eq!(sent.matches("Count.").count(), 1, "{sent}");
}

/// What the model says before it uses a tool arrives too. Who reads the
/// output with a program still gets the last answer alone.
#[tokio::test]
async fn a_terminal_shows_all_the_model_wrote_and_a_pipe_its_answer() {
    let turn = || {
        let look = json!({ "expression": "20 + 22" });
        [
            Round::text("I add them.").with_tool_call("call_1", "calculate", look),
            Round::text("It is 42."),
        ]
    };
    let server = MockServer::start(turn().into_iter().chain(turn()).collect()).await;
    let dir = project(&server);

    let asked = chat(dir.path(), &["--create", "-m", "Add."]);
    let (drawn, code) = until_it_ends(asked, &[]).await;
    assert_eq!(code, Some(0), "{drawn}");
    let shown = words(&drawn).replace('\r', "");
    assert!(shown.ends_with("I add them.\n\nIt is 42.\n"), "{shown:?}");

    let piped = chat(dir.path(), &["-m", "Once more."]).output().await;
    let piped = piped.expect("the binary runs");
    assert_eq!(String::from_utf8_lossy(&piped.stdout), "It is 42.\n");
}

/// A person hears that the words above are no part of the answer. A program
/// gets the answer alone.
#[tokio::test]
async fn an_answer_that_starts_over_says_so_beside_it() {
    const SAID: &str = "(that answer broke off; it starts over)";
    let turn = || {
        [
            Round::breaks_off("The salt"),
            Round::text("Elias was a man."),
        ]
    };
    let rounds = [turn(), turn(), turn()].concat();
    let server = MockServer::start(rounds).await;
    let dir = project(&server);

    let asked = chat(dir.path(), &["--create", "-m", "One."]);
    let (drawn, code) = until_it_ends(asked, &[]).await;
    assert_eq!(code, Some(0), "{drawn}");
    let shown = words(&drawn).replace('\r', "");
    let all = format!("The salt\n{SAID}\n\nElias was a man.\n");
    assert!(shown.ends_with(&all), "{shown:?}");

    let quiet = chat(dir.path(), &["-m", "Two.", "-q"]);
    let (drawn, code) = until_it_ends(quiet, &[]).await;
    assert_eq!(code, Some(0), "{drawn}");
    let shown = words(&drawn).replace('\r', "");
    assert!(
        shown.ends_with("The salt\n\nElias was a man.\n"),
        "{shown:?}"
    );

    let piped = chat(dir.path(), &["-m", "Three."]).output().await;
    let piped = piped.expect("the binary runs");
    assert_eq!(String::from_utf8_lossy(&piped.stdout), "Elias was a man.\n");
    let stderr = String::from_utf8_lossy(&piped.stderr);
    assert!(!stderr.contains("starts over"), "{stderr}");
}

fn interrupt(run: &tokio::process::Child) {
    send(run, nix::sys::signal::Signal::SIGINT);
}

fn send(run: &tokio::process::Child, signal: nix::sys::signal::Signal) {
    let id = run.id().and_then(|id| i32::try_from(id).ok());
    let id = nix::unistd::Pid::from_raw(id.expect("it runs"));
    nix::sys::signal::kill(id, signal).expect("it is told");
}

/// The first SIGTERM lets the answer finish. Whoever sends a second one does
/// not want to wait for it, and what there is of it is kept.
#[tokio::test]
async fn a_second_sigterm_ends_the_answer_and_keeps_what_there_is() {
    use nix::sys::signal::Signal::SIGTERM;
    for times in [1, 2] {
        let server = MockServer::start(vec![slow(LONG), Round::text("All of it.")]).await;
        let dir = project(&server);
        let mut run = chat(dir.path(), &["--create", "-m", "Count."]);
        run.stdout(Stdio::piped()).stderr(Stdio::piped());
        let run = run.spawn().expect("the binary starts");
        while server.request_count() == 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        tokio::time::sleep(Duration::from_millis(900)).await;
        send(&run, SIGTERM);
        if times == 2 {
            tokio::time::sleep(Duration::from_millis(400)).await;
            send(&run, SIGTERM);
        }
        let output = run.wait_with_output().await.expect("it ends");

        let stdout = String::from_utf8_lossy(&output.stdout);
        if times == 1 {
            assert_eq!(output.status.code(), Some(0), "{output:?}");
            assert_eq!(stdout.trim_end(), LONG);
            continue;
        }
        assert_eq!(output.status.code(), Some(143), "{output:?}");
        assert_eq!(stdout, "");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("The answer so far is saved"), "{stderr}");

        let next = chat(dir.path(), &["-m", "Go on."]).output().await;
        assert!(next.expect("the binary runs").status.success());
        let sent = server.requests()[1]["messages"].to_string();
        assert!(
            sent.contains("alpha beta") && !sent.contains("lambda"),
            "{sent}"
        );
    }
}

/// Half an answer is no answer to a program.
#[tokio::test]
async fn a_message_stopped_in_a_pipe_leaves_nothing_on_standard_output() {
    for json in [false, true] {
        let server = MockServer::start(vec![slow(LONG)]).await;
        let dir = project(&server);
        let args: &[&str] = if json { &["--json"] } else { &[] };
        let args = [&["--create", "-m", "Count."], args].concat();
        let mut run = chat(dir.path(), &args);
        run.stdout(Stdio::piped()).stderr(Stdio::piped());
        let run = run.spawn().expect("the binary starts");
        while server.request_count() == 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        tokio::time::sleep(Duration::from_millis(900)).await;
        interrupt(&run);
        let output = run.wait_with_output().await.expect("it ends");

        assert_eq!(output.status.code(), Some(130), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        if json {
            let error: Value = serde_json::from_slice(&output.stdout).expect("one JSON object");
            assert_eq!(error["error"]["kind"], "interrupted", "{error}");
        } else {
            assert_eq!(output.stdout, b"", "{output:?}");
            assert!(stderr.contains("The answer so far is saved"), "{stderr}");
        }
    }
}

#[tokio::test]
async fn a_message_that_is_still_being_read_can_be_stopped() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server);
    let mut run = chat(dir.path(), &["--create"]);
    run.stdin(Stdio::piped()).stderr(Stdio::piped());
    let mut run = run.spawn().expect("the binary starts");
    let _kept_open = run.stdin.take();
    tokio::time::sleep(Duration::from_secs(2)).await;

    let asked = Instant::now();
    interrupt(&run);
    let output = run.wait_with_output().await.expect("it ends");

    assert_eq!(output.status.code(), Some(130), "{output:?}");
    assert!(asked.elapsed() < Duration::from_secs(3), "it is prompt");
}
