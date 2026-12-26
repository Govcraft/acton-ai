//! Two programs that keep a person's answers in one file, as a desktop app
//! and the command line do.

use acton_ai::agreements::{Agreements, Answer, CheckAgreement, FileShown, RecordAnswer};
use acton_ai::prelude::*;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

/// Set for a run of this test program that is one of the writers: the
/// folder they share.
const SHARED: &str = "ACTON_AI_TEST_AGREEMENTS";
/// Which writer it is.
const WRITER: &str = "ACTON_AI_TEST_WRITER";
const WRITERS: usize = 4;
const ANSWERS: usize = 100;

fn file(writer: usize, n: usize) -> FileShown {
    FileShown::new(format!("/work/{writer}/{n}/AGENTS.md"), "Be brief.")
}

/// The process side of the test below. It does nothing in an ordinary run.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn writer() {
    let (Ok(shared), Ok(writer)) = (std::env::var(SHARED), std::env::var(WRITER)) else {
        return;
    };
    let shared = PathBuf::from(shared);
    let writer: usize = writer.parse().expect("a number");
    let mut runtime = ActonApp::launch_async().await;
    let agreements = Agreements::spawn(&mut runtime, shared.join("agreed")).await;
    // Ready, and off together once the test says so.
    std::fs::write(shared.join(format!("ready-{writer}")), "").expect("a file");
    wait_for(&shared.join("go"));
    for n in 0..ANSWERS {
        let request = RecordAnswer {
            shown: file(writer, n),
            answer: Answer::Use,
        };
        let recorded = agreements.ask(request).await.expect("an answer");
        recorded.result.expect("it is kept");
    }
    runtime.shutdown_all().await.expect("it stops");
}

fn wait_for(path: &Path) {
    let since = std::time::Instant::now();
    while !path.exists() {
        assert!(since.elapsed().as_secs() < 60, "no {}", path.display());
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn processes_that_answer_at_once_lose_none_of_the_answers() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let this = std::env::current_exe().expect("this program");
    let writers: Vec<Child> = (0..WRITERS)
        .map(|writer| {
            Command::new(&this)
                .args(["writer", "--exact"])
                .env(SHARED, dir.path())
                .env(WRITER, writer.to_string())
                .stdout(Stdio::null())
                .spawn()
                .expect("a process")
        })
        .collect();
    for writer in 0..WRITERS {
        wait_for(&dir.path().join(format!("ready-{writer}")));
    }
    std::fs::write(dir.path().join("go"), "").expect("a file");
    for mut writer in writers {
        assert!(writer.wait().expect("it ends").success());
    }

    let store = dir.path().join("agreed");
    let text = std::fs::read_to_string(&store).expect("the answers");
    let kept = text.lines().filter(|line| !line.is_empty());
    assert_eq!(kept.count(), WRITERS * ANSWERS);
    let mut runtime = ActonApp::launch_async().await;
    let agreements = Agreements::spawn(&mut runtime, &store).await;
    let files = (0..WRITERS).flat_map(|writer| (0..ANSWERS).map(move |n| file(writer, n)));
    let states = futures::future::join_all(files.map(|shown| {
        let agreements = agreements.clone();
        async move {
            let checked = agreements.ask(CheckAgreement { shown }).await;
            checked
                .expect("an answer")
                .result
                .expect("they can be read")
        }
    }))
    .await;
    for state in states {
        assert_eq!(state.answer(), Some(Answer::Use));
    }
    runtime.shutdown_all().await.expect("it stops");
}
