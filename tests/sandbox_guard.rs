//! The sandbox starts a second copy of the running program, which is the
//! one-shot sandbox child only if `main` begins with
//! `run_if_sandbox_child()`. A program that never made the call would start
//! its whole application again for every sandboxed tool call, so launch
//! refuses it.
//!
//! This file holds one test, because the call is remembered for the life
//! of the process.

#![cfg(unix)]

use acton_ai::prelude::*;
use acton_ai::tools::sandbox::process::runner;
use acton_ai::tools::sandbox::{ProcessSandboxConfig, SandboxedExecution};
use serde_json::json;

fn builder() -> ActonAIBuilder {
    ActonAI::builder()
        .app_name("sandbox-guard")
        .provider(ProviderConfig::openai_compatible(
            "http://127.0.0.1:9".to_string(),
            "unused-model",
        ))
        .with_builtin_tools(&["bash"])
        .with_process_sandbox()
}

#[tokio::test]
async fn a_program_without_the_guard_is_told_so_and_no_copy_of_it_starts() {
    assert!(!runner::child_guard_was_called());

    // Launch names the call that is missing.
    let error = builder().launch().await.expect_err("launch refuses");
    let message = error.to_string();
    assert!(message.contains("run_if_sandbox_child()"), "{message}");
    assert!(
        !message.contains("  "),
        "one sentence, single spaces: {message}"
    );

    // A sandbox handle made without a runtime refuses at the call, before
    // any process is started. Were a copy of this test binary started, it
    // would run this test again.
    let sandbox = SandboxedExecution::process(ProcessSandboxConfig::new()).expect("a handle");
    let error = sandbox
        .execute("bash", json!({"command": "true"}))
        .await
        .expect_err("the call is refused");
    assert!(
        error.to_string().contains("run_if_sandbox_child()"),
        "{error}"
    );

    // What `main` does first. It returns at once in the application.
    runner::run_if_sandbox_child();
    assert!(runner::child_guard_was_called());
    let ai = builder().launch().await.expect("launches");
    ai.shutdown().await.expect("shuts down");
}
