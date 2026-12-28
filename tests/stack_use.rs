//! How much stack the library and the command line need.
//!
//! A main thread gets 8 MiB on Linux and macOS and 1 MiB on Windows, so
//! code that outgrows the smaller one passes every check here and fails
//! there. These tests run it on threads of a chosen size instead, so any
//! platform notices.
//!
//! The limits are for an unoptimized build, which is what the tests are:
//! it keeps every temporary in its own place on the stack, and needs
//! several times what a release build does.

mod mock_llm;

use acton_ai::cli::Cli;
use acton_ai::config::ActonAIConfig;
use acton_ai::eval::{DatasetFile, EvalSetup, Evaluation};
use acton_ai::job::{Job, JobSetup};
use acton_ai::prelude::*;
use clap::Parser;
use mock_llm::{MockServer, Round};
use std::mem::size_of_val;

const MIB: usize = 1024 * 1024;

/// Runs `work` to its end on a thread with `stack` bytes of stack.
fn on_a_stack_of<T: Send + 'static>(stack: usize, work: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(stack)
        .spawn(work)
        .expect("a thread starts")
        .join()
        .expect("the work fits on its stack and does not panic")
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("a runtime builds")
}

/// An application whose `main` awaits the library directly does so on its
/// main thread, which on Windows has 1 MiB.
#[test]
fn launching_and_a_turn_fit_on_the_smallest_main_stack() {
    let answer = on_a_stack_of(MIB, || {
        runtime().block_on(async {
            let server = MockServer::start(vec![Round::text("fits")]).await;
            let ai = mock_llm::runtime_pointed_at(&server, "stack-use").await;
            let answer = ai.prompt("Does it fit?").collect().await;
            ai.shutdown().await.expect("the runtime stops");
            answer
        })
    });

    assert_eq!(answer.expect("the turn answers").text, "fits");
}

/// The command line asks for 8 MiB (`STACK_BYTES` in `src/main.rs`). A
/// whole run has to fit in a quarter of that, so the day it no longer does
/// is a failing test here, with room left, and not a crash on one platform.
#[test]
fn a_run_of_the_command_line_fits_in_a_quarter_of_its_stack() {
    // The command line's `main` makes this call first, and launch needs it.
    // It returns at once here: this test never starts a sandbox child.
    acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
    let dir = tempfile::tempdir().expect("a directory");
    let config = dir.path().join("acton-ai.toml");

    let code = on_a_stack_of(2 * MIB, move || {
        runtime().block_on(async {
            let server = MockServer::start(vec![Round::text("fits")]).await;
            let settings = format!(
                "default_provider = \"mock\"\n{}context_window_tokens = 32000\n\n\
                 [jobs.answer]\nsystem_prompt = \"Answer.\"\nmessage_template = \"Go.\"\n",
                server.provider_toml("mock", "mock-model"),
            );
            std::fs::write(&config, settings).expect("the config is written");
            let config = config.to_str().expect("a path in UTF-8");
            let cli = Cli::parse_from([
                "acton-ai", "--quiet", "--config", config, "run-job", "answer",
            ]);
            acton_ai::cli::stopping::run(cli).await
        })
    });

    assert_eq!(code, 0, "the job ran and answered");
}

/// Whoever awaits one of these holds all of it, on the stack if they await
/// it from `main`, and a function that awaits several holds them all. None
/// is near these limits today; a future that grows past one wants its inside
/// on the heap.
#[test]
fn the_futures_an_application_awaits_stay_small() {
    const KIB: usize = 1024;

    let cli = Cli::parse_from(["acton-ai", "status"]);
    let command = acton_ai::cli::stopping::run(cli);
    assert!(
        size_of_val(&command) <= 4 * KIB,
        "the command line's future is {} bytes",
        size_of_val(&command)
    );

    let dataset = tempfile::NamedTempFile::new().expect("a file");
    std::fs::write(
        dataset.path(),
        r#"{"id": "a", "input": "Go.", "expect": {"contains": "a"}}"#,
    )
    .expect("the dataset is written");
    let trials = || EvalSetup::new(DatasetFile::read(dataset.path()).expect("a dataset"));
    let config = toml::from_str::<ActonAIConfig>("[jobs.answer]\nsystem_prompt = \"Answer.\"\n");
    let config = config.expect("a configuration");
    let job = || JobSetup::new(config.clone(), "answer", ".");
    let launch = ActonAI::builder().app_name("stack-use").launch();
    let mut sizes = vec![
        ("launch", size_of_val(&launch)),
        ("Job::start", size_of_val(&Job::start(job()))),
        (
            "Evaluation::prepare",
            size_of_val(&Evaluation::prepare(job(), trials())),
        ),
    ];
    runtime().block_on(async {
        let server = MockServer::start(Vec::new()).await;
        let ai = mock_llm::runtime_pointed_at(&server, "stack-use").await;
        let beside = size_of_val(&Job::start_beside(job(), &ai));
        sizes.push(("Job::start_beside", beside));
        let beside = size_of_val(&Evaluation::prepare_beside(job(), trials(), &ai));
        sizes.push(("Evaluation::prepare_beside", beside));
        ai.shutdown().await.expect("the runtime stops");
    });
    for (name, size) in &sizes {
        assert!(*size <= 6 * KIB, "{name} is {size} bytes: {sizes:?}");
    }
}
