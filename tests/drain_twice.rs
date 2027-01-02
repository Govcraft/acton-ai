//! What a second SIGTERM does to a program that only asked for the drain.
#![cfg(unix)]

mod mock_llm;

use acton_ai::ending::{EndSignal, EndSignals};
use acton_ai::prelude::*;
use mock_llm::{MockServer, Round};
use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, BufReader};

/// Set in the program that the signals are sent to, which is this file run
/// again. It says whether that one listens for the second.
const LISTENS: &str = "DRAIN_TWICE_LISTENS";

/// Not a test of its own: the program that the test below starts.
#[tokio::test]
async fn the_program() {
    let Ok(listens) = std::env::var(LISTENS) else {
        return;
    };
    let server = MockServer::start(vec![Round::text("Never asked.")]).await;
    // Two of them, because each hears the signal.
    let mut runtimes = Vec::new();
    for _ in 0..2 {
        let provider =
            ProviderConfig::openai_compatible(server.base_url().to_string(), "mock-model");
        let ai = ActonAI::builder()
            .app_name("drain-twice")
            .provider(provider)
            .drain_on_sigterm()
            .launch();
        runtimes.push(ai.await.expect("it starts"));
    }
    let mut signals = (listens == "yes").then(|| EndSignals::listen(&[EndSignal::TerminateAgain]));
    println!("\nready");
    if let Some(signals) = &mut signals {
        assert_eq!(signals.next().await, EndSignal::TerminateAgain);
        let third = tokio::time::timeout(Duration::from_millis(500), signals.next()).await;
        assert!(third.is_err(), "one signal is heard once");
        println!("\nsaved");
        std::process::exit(7);
    }
    tokio::time::sleep(Duration::from_secs(30)).await;
}

#[tokio::test]
async fn a_second_sigterm_ends_the_program_unless_it_listens_for_it() {
    for (listens, code) in [("no", 143), ("yes", 7)] {
        let mut program = tokio::process::Command::new(std::env::current_exe().expect("a path"))
            .args(["--exact", "the_program", "--nocapture"])
            .env(LISTENS, listens)
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .expect("it starts");
        let mut said = BufReader::new(program.stdout.take().expect("a pipe"));
        let mut line = String::new();
        while line.trim() != "ready" {
            line.clear();
            assert_ne!(said.read_line(&mut line).await.expect("a line"), 0);
        }
        let id = Pid::from_raw(program.id().expect("it runs").try_into().expect("an id"));

        kill(id, Signal::SIGTERM).expect("it is told");
        let lives = tokio::time::timeout(Duration::from_millis(700), program.wait()).await;
        assert!(lives.is_err(), "the first lets it finish: {lives:?}");
        kill(id, Signal::SIGTERM).expect("it is told again");

        let ended = tokio::time::timeout(Duration::from_secs(10), program.wait()).await;
        let status = ended.expect("it ends").expect("a status");
        let mut rest = String::new();
        said.read_to_string(&mut rest).await.expect("the rest");
        assert_eq!(status.code(), Some(code), "{rest}");
    }
}
