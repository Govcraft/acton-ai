//! What Ctrl+C leaves behind: a finished record with the answer so far, and
//! the results of the trials an evaluation had done.
#![cfg(unix)]
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Output, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;
use tokio::process::Child;

const PATIENCE: Duration = Duration::from_secs(20);

/// An answer that takes a minute.
fn slow_answer() -> Round {
    Round::text_by_word(&"word ".repeat(600)).paced(Duration::from_millis(100))
}

fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key = "sk-test"

        [sandbox]
        enabled = false

        [jobs.work]
        system_prompt = "Do the work."
        tools = ["bash"]
        "#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    let cases: Vec<String> = ["one", "two", "three"]
        .iter()
        .map(|id| json!({"id": id, "input": id, "expect": {"contains": "done"}}).to_string())
        .collect();
    std::fs::write(dir.path().join("cases.jsonl"), cases.join("\n")).expect("the dataset");
    dir
}

fn start(dir: &Path, args: &[&str], stdin: Stdio) -> Child {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ACTON_RECORD")
        .env_remove("ACTON_TRAJECTORY")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .stdin(stdin)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("the binary starts")
}

/// A run of `args` with `input` piped in.
fn given(dir: &Path, args: &[&str], input: &str) -> Child {
    std::fs::write(dir.join("input"), input).expect("the input");
    let input = std::fs::File::open(dir.join("input")).expect("the input");
    start(dir, args, input.into())
}

async fn until(what: &str, met: impl Fn() -> bool) {
    let since = Instant::now();
    while !met() {
        assert!(since.elapsed() < PATIENCE, "{what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn ctrl_c(run: &Child) {
    let pid = run.id().expect("it is running").to_string();
    let sent = std::process::Command::new("kill")
        .args(["-INT", &pid])
        .status()
        .expect("kill runs");
    assert!(sent.success());
}

async fn over(run: Child) -> Output {
    let output = tokio::time::timeout(PATIENCE, run.wait_with_output())
        .await
        .expect("it ends")
        .expect("it is waited for");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(130), "{stderr}");
    output
}

fn read(path: &Path) -> Value {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_str(&text).expect("it is JSON")
}

#[tokio::test]
async fn a_run_that_is_stopped_finishes_its_record_with_the_text_so_far() {
    let server = MockServer::start(vec![slow_answer()]).await;
    let dir = project(&server);
    let args = ["run-job", "work", "--record", "record.json"];
    let run = given(dir.path(), &args, "Go.");
    until("the model is asked", || server.request_count() == 1).await;
    tokio::time::sleep(Duration::from_secs(1)).await;

    let asked = Instant::now();
    ctrl_c(&run);
    let output = over(run).await;

    assert!(asked.elapsed() < Duration::from_secs(5), "it is prompt");
    let record = read(&dir.path().join("record.json"));
    assert_eq!(record["meta"]["status"], "stopped", "{record:#}");
    let written = record["rounds"][0]["text"].as_str().expect("a text");
    assert!(written.starts_with("word word"), "{record:#}");
    assert_eq!(output.stdout, b"", "half an answer is no answer");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("record.json"), "{stderr}");
}

/// The code in the error is the one the program exits with.
#[tokio::test]
async fn the_json_error_of_a_stopped_run_names_the_signals_exit_code() {
    let server = MockServer::start(vec![slow_answer()]).await;
    let dir = project(&server);
    let run = given(dir.path(), &["run-job", "work", "--json"], "Go.");
    until("the model is asked", || server.request_count() == 1).await;

    ctrl_c(&run);
    let output = over(run).await;

    let error: Value = serde_json::from_slice(&output.stdout).expect("one JSON object");
    assert_eq!(error["error"]["exit_code"], 130, "{error}");
    assert_eq!(error["error"]["kind"], "interrupted", "{error}");
}

#[tokio::test]
async fn a_run_that_waits_for_its_input_can_be_stopped() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server);
    let mut run = start(dir.path(), &["run-job", "work"], Stdio::piped());
    let _kept_open = run.stdin.take();
    // Long enough to be reading. Too early is stopped as well.
    tokio::time::sleep(Duration::from_secs(1)).await;

    let asked = Instant::now();
    ctrl_c(&run);
    over(run).await;

    assert!(asked.elapsed() < Duration::from_secs(5), "it is prompt");
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn an_evaluation_that_is_stopped_keeps_the_trials_it_had_done() {
    let server = MockServer::start(vec![Round::text("done"), slow_answer()]).await;
    let dir = project(&server);
    let args = ["eval", "work", "--dataset", "cases.jsonl", "--out", "out"];
    let run = start(dir.path(), &args, Stdio::null());
    until("the second case is under way", || {
        server.request_count() == 2
    })
    .await;
    tokio::time::sleep(Duration::from_millis(500)).await;

    ctrl_c(&run);
    let output = over(run).await;

    let results = read(&dir.path().join("out/results.json"));
    assert_eq!(results["interrupted"], true, "{results:#}");
    assert_eq!(results["verdict"]["passed"], false);
    assert_eq!(results["verdict"]["undecided"], true);
    assert_eq!(results["summary"]["trials"], 1);
    assert_eq!(results["cases"].as_array().expect("cases").len(), 1);
    assert_eq!(results["cases"][0]["id"], "one");
    let stopped = read(&dir.path().join("out/records/0002-two-t1.json"));
    assert_eq!(stopped["meta"]["status"], "stopped", "{stopped:#}");
    assert!(!dir.path().join("out/records/0003-three-t1.json").exists());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Stopped early."), "{stdout}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("1 of 3 trials finished"), "{stderr}");
    assert!(!stderr.contains("Message delivery failed"), "{stderr}");

    // Nobody can take it for a full run later.
    let args = [&args[..], &["--baseline", "out/results.json"]].concat();
    let refused = start(dir.path(), &args, Stdio::null());
    let refused = refused.wait_with_output().await.expect("it ends");
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains("stopped before it was done"), "{stderr}");
    assert_eq!(server.request_count(), 2);
}

#[tokio::test]
async fn an_evaluation_stopped_before_its_first_trial_leaves_earlier_results_alone() {
    let server = MockServer::start(vec![slow_answer()]).await;
    let dir = project(&server);
    std::fs::create_dir(dir.path().join("out")).expect("a folder");
    std::fs::write(dir.path().join("out/results.json"), "\"earlier\"").expect("a file");
    let args = ["eval", "work", "--dataset", "cases.jsonl", "--out", "out"];
    let run = start(dir.path(), &args, Stdio::null());
    until("the first case is under way", || {
        server.request_count() == 1
    })
    .await;

    ctrl_c(&run);
    let output = over(run).await;

    assert_eq!(read(&dir.path().join("out/results.json")), "earlier");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("0 of 3 trials finished"), "{stderr}");
    let said = "'out/results.json' is of an earlier run and was left as it was";
    assert!(stderr.contains(said), "{stderr}");
    let records = "'out/unfinished/records' holds a record of the trial that was cut short";
    assert!(stderr.contains(records), "{stderr}");
}

#[tokio::test]
async fn an_evaluation_that_is_stopped_says_where_its_part_is() {
    let server = MockServer::start(vec![Round::text("done"), slow_answer()]).await;
    let dir = project(&server);
    std::fs::create_dir(dir.path().join("out")).expect("a folder");
    std::fs::write(dir.path().join("out/results.json"), "\"earlier\"").expect("a file");
    let args = ["eval", "work", "--dataset", "cases.jsonl", "--out", "out"];
    let run = start(dir.path(), &args, Stdio::null());
    until("the second case is under way", || {
        server.request_count() == 2
    })
    .await;

    ctrl_c(&run);
    let output = over(run).await;

    assert_eq!(read(&dir.path().join("out/results.json")), "earlier");
    let part = read(&dir.path().join("out/unfinished/results.json"));
    assert_eq!(part["summary"]["trials"], 1);
    let stderr = String::from_utf8_lossy(&output.stderr);
    for said in [
        "'out/results.json' is of an earlier run and was left as it was. What this one had done \
         is in 'out/unfinished/results.json'",
        "'out/unfinished/records' holds a record of",
    ] {
        assert!(stderr.contains(said), "{stderr}");
    }
}

/// The signal decides the exit code, whatever the models came to.
#[tokio::test]
async fn a_comparison_of_models_that_is_stopped_ends_with_the_same_code() {
    let server = MockServer::start(vec![Round::text("done"), slow_answer()]).await;
    let dir = project(&server);
    // With a tool that changes files, each model would need a copy of a
    // git repository.
    let config = dir.path().join("acton-ai.toml");
    let written = std::fs::read_to_string(&config).expect("the config");
    let without = written.replace(r#"tools = ["bash"]"#, "tools = []");
    std::fs::write(&config, without).expect("config is written");
    let args = ["eval", "work", "--dataset", "cases.jsonl"];
    let models = ["--model", "local", "--model", "local,effort=high"];
    let run = start(dir.path(), &[&args[..], &models].concat(), Stdio::null());
    until("the second case is under way", || {
        server.request_count() >= 2
    })
    .await;

    ctrl_c(&run);
    over(run).await;
}

/// Ctrl+C at a terminal reaches the grader as well.
#[tokio::test]
async fn a_grader_that_ctrl_c_ended_has_given_no_verdict() {
    let server = MockServer::start(vec![Round::text("done"), Round::text("done")]).await;
    let dir = project(&server);
    let grader = "test $ACTON_EVAL_CASE_ID = one || { touch grading; sleep 0.3; \
                  until test -e pressed; do sleep 0.01; done; kill -INT $$; }";
    let args = [
        "eval",
        "work",
        "--dataset",
        "cases.jsonl",
        "--out",
        "out",
        "--grader",
        grader,
    ];
    let run = start(dir.path(), &args, Stdio::null());
    until("it is grading", || dir.path().join("grading").exists()).await;

    std::fs::write(dir.path().join("pressed"), "").expect("a file");
    ctrl_c(&run);
    over(run).await;

    let results = read(&dir.path().join("out/results.json"));
    assert_eq!(results["summary"]["trials"], 1, "{results:#}");
    assert_eq!(results["summary"]["passed"], 1, "{results:#}");
}

/// Nobody reads what this evaluation prints, so it cannot end by itself.
#[tokio::test]
async fn a_second_ctrl_c_ends_the_program_at_once() {
    let long = format!("done {}", "x".repeat(300_000));
    let server = MockServer::start(vec![Round::text(&long), slow_answer()]).await;
    let dir = project(&server);
    let args = ["eval", "work", "--dataset", "cases.jsonl", "--out", "out"];
    let args = [&args[..], &["--json"]].concat();
    let mut run = start(dir.path(), &args, Stdio::null());
    let _unread = run.stdout.take();
    until("the second case is under way", || {
        server.request_count() == 2
    })
    .await;

    ctrl_c(&run);
    until("the results are kept", || {
        dir.path().join("out/results.json").exists()
    })
    .await;
    let alone = tokio::time::timeout(Duration::from_secs(1), run.wait()).await;
    assert!(alone.is_err(), "it was to hang: {alone:?}");
    let asked = Instant::now();
    ctrl_c(&run);
    let status = run.wait().await.expect("it is waited for");

    assert_eq!(status.code(), Some(130));
    assert!(asked.elapsed() < Duration::from_secs(1), "it is at once");
}
