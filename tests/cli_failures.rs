//! How the real binary reports a run that failed, to a script that has to
//! decide what to do about it: one JSON object on stdout under `--json`, and
//! an exit code that says what kind of failure it was.
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Output, Stdio};
use tempfile::TempDir;

/// A project whose config points at the scripted model.
fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key = "sk-test"

        [jobs.work]
        system_prompt = "Do the work."
        message_template = "Go."
        tools = ["calculate"]

        [jobs.answer]
        system_prompt = "Answer."
        message_template = "Go."
        "#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

async fn acton(dir: &Path, args: &[&str]) -> Output {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ACTON_RECORD")
        .env_remove("ACTON_TRAJECTORY")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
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

/// The one JSON object a failed `--json` run prints on stdout.
fn error_on_stdout(output: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 1, "exactly one line on stdout: {stdout:?}");
    let value: Value = serde_json::from_str(lines[0]).expect("the line is JSON");
    assert_eq!(value["schemaVersion"], 2);
    assert_eq!(
        value["error"]["exit_code"],
        output.status.code().expect("the process exited"),
        "the object names the code the process exited with"
    );
    value["error"].clone()
}

#[tokio::test]
async fn a_provider_failure_is_json_on_stdout_and_exits_5() {
    let server = MockServer::start(vec![Round::server_error(); 8]).await;
    let dir = project(&server);

    let output = acton(dir.path(), &["--json", "run-job", "answer"]).await;

    assert_eq!(output.status.code(), Some(5), "{output:?}");
    let error = error_on_stdout(&output);
    assert_eq!(error["kind"], "provider");
    assert!(error["message"].is_string());
    // The line for a person reading the log is still there.
    assert!(String::from_utf8_lossy(&output.stderr).contains("error:"));
}

#[tokio::test]
async fn running_out_of_tool_rounds_exits_6() {
    let call = || Round::tool_call("call_1", "calculate", json!({ "expression": "1 + 1" }));
    let server = MockServer::start(vec![call(), call(), call()]).await;
    let dir = project(&server);

    let output = acton(
        dir.path(),
        &["--json", "run-job", "work", "--max-rounds", "2"],
    )
    .await;

    assert_eq!(output.status.code(), Some(6), "{output:?}");
    let error = error_on_stdout(&output);
    assert_eq!(error["kind"], "limit_reached");
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|message| message.contains("exceeded maximum tool rounds (2)")),
        "{error}"
    );
}

#[tokio::test]
async fn a_job_that_does_not_exist_exits_4_with_a_hint() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server);

    let output = acton(dir.path(), &["--json", "run-job", "nope"]).await;

    assert_eq!(output.status.code(), Some(4), "{output:?}");
    let error = error_on_stdout(&output);
    assert_eq!(error["kind"], "configuration");
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|message| message.contains("available jobs:")),
        "{error}"
    );
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn without_json_a_failure_prints_nothing_on_stdout() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server);

    let output = acton(dir.path(), &["run-job", "nope"]).await;

    assert_eq!(output.status.code(), Some(4), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
}

/// A project whose session database is a directory, so it cannot be opened.
fn project_without_a_usable_database(server: &MockServer) -> TempDir {
    let dir = project(server);
    std::fs::create_dir(dir.path().join("sessions.db")).expect("a directory is made");
    let config = dir.path().join("acton-ai.toml");
    let mut text = std::fs::read_to_string(&config).expect("the config is read");
    text.push_str("\n[persistence]\ndb_path = \"sessions.db\"\n");
    std::fs::write(&config, text).expect("the config is written");
    dir
}

#[tokio::test]
async fn a_session_that_cannot_be_opened_fails_before_the_model_is_called() {
    let server = MockServer::start(vec![Round::text("the answer")]).await;
    let dir = project_without_a_usable_database(&server);

    let output = acton(
        dir.path(),
        &["--json", "run-job", "answer", "--session", "kept"],
    )
    .await;

    // One object on stdout, and it is the error: no answer came first.
    let error = error_on_stdout(&output);
    assert_ne!(output.status.code(), Some(0));
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|text| !text.is_empty()),
        "{error}"
    );
    assert_eq!(
        server.request_count(),
        0,
        "nothing is paid for when its answer has nowhere to go"
    );
}

#[tokio::test]
async fn without_a_session_the_same_database_is_never_opened() {
    let server = MockServer::start(vec![Round::text("the answer")]).await;
    let dir = project_without_a_usable_database(&server);

    let output = acton(dir.path(), &["--json", "run-job", "answer"]).await;

    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(stdout.lines().count(), 1, "{stdout}");
}

/// The same sum, asked for `times` over. Every result is the same.
fn the_same_call(times: usize) -> Vec<Round> {
    (0..times)
        .map(|n| {
            Round::tool_call(
                &format!("call_{n}"),
                "calculate",
                json!({ "expression": "1 + 1" }),
            )
        })
        .collect()
}

#[tokio::test]
async fn a_run_that_keeps_repeating_itself_exits_9_long_before_its_round_limit() {
    let server = MockServer::start(the_same_call(40)).await;
    let dir = project(&server);

    let output = acton(
        dir.path(),
        &[
            "--json",
            "run-job",
            "work",
            "--max-rounds",
            "100",
            "--record",
            "run.json",
        ],
    )
    .await;

    // Its own code: a script can tell a run that was lost from one that
    // was working when it reached a limit.
    assert_eq!(output.status.code(), Some(9), "{output:?}");
    let error = error_on_stdout(&output);
    assert_eq!(error["kind"], "no_progress");
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|message| message.contains("6 rounds in a row")),
        "{error}"
    );
    assert!(
        error["hint"]
            .as_str()
            .is_some_and(|hint| hint.contains("max_repeated_rounds")),
        "{error}"
    );
    // The first call and six repeats, of the hundred rounds allowed.
    assert_eq!(server.request_count(), 7);

    // The record says the same, and shows what the model was told.
    let record: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("run.json")).expect("the record is written"),
    )
    .expect("the record is JSON");
    assert_eq!(record["meta"]["status"], "failed");
    assert!(
        record["meta"]["error"]
            .as_str()
            .is_some_and(|error| error.contains("no progress")),
        "{}",
        record["meta"]
    );
    assert_eq!(record["rounds"].as_array().map(Vec::len), Some(7));
    assert!(
        record.to_string().contains("Note from the harness"),
        "the note to the model is in the requests the record keeps"
    );
}

#[tokio::test]
async fn the_repeat_limit_is_read_from_the_config_and_holds_in_chat() {
    let server = MockServer::start(the_same_call(40)).await;
    let dir = project(&server);
    let config = dir.path().join("acton-ai.toml");
    let mut text = std::fs::read_to_string(&config).expect("the config is readable");
    text.push_str("\n[defaults]\nmax_tool_rounds = 100\nmax_repeated_rounds = 3\n");
    std::fs::write(&config, text).expect("the config is written");

    let output = acton(dir.path(), &["--json", "chat", "-m", "Add them up."]).await;

    assert_eq!(output.status.code(), Some(9), "{output:?}");
    let error = error_on_stdout(&output);
    assert_eq!(error["kind"], "no_progress");
    assert_eq!(server.request_count(), 4);
}

#[tokio::test]
async fn an_eval_trial_that_repeats_itself_is_an_error_of_its_own_kind() {
    let server = MockServer::start(the_same_call(40)).await;
    let dir = project(&server);
    std::fs::write(
        dir.path().join("cases.jsonl"),
        json!({ "id": "sum", "input": "Add them up.", "expect": { "contains": "2" } }).to_string(),
    )
    .expect("the dataset is written");

    let output = acton(
        dir.path(),
        &[
            "--json",
            "eval",
            "work",
            "--dataset",
            "cases.jsonl",
            "--max-rounds",
            "100",
        ],
    )
    .await;

    assert_eq!(output.status.code(), Some(8), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let results: Value = serde_json::from_str(stdout.trim()).expect("the results are JSON");
    let trial = &results["cases"][0]["trials"][0];
    assert_eq!(trial["passed"], false);
    assert_eq!(trial["error"]["kind"], "no_progress", "{trial}");
    assert_eq!(server.request_count(), 7);
}

#[tokio::test]
async fn an_empty_answer_exits_7_instead_of_passing_for_a_run_that_worked() {
    let server = MockServer::start(vec![Round::text(""); 3]).await;
    let dir = project(&server);

    let output = acton(dir.path(), &["--json", "run-job", "answer"]).await;

    assert_eq!(output.status.code(), Some(7), "{output:?}");
    let error = error_on_stdout(&output);
    assert_eq!(error["kind"], "no_answer");
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|message| message.contains("empty reply")),
        "{error}"
    );
    // Asked twice to answer before the run was given up on.
    assert_eq!(server.request_count(), 3);
}

#[tokio::test]
async fn a_model_that_answers_once_asked_is_a_run_that_worked() {
    let server = MockServer::start(vec![Round::text(""), Round::text("All done.")]).await;
    let dir = project(&server);

    let output = acton(dir.path(), &["run-job", "answer"]).await;

    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "All done.");
}
