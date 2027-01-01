//! `acton-ai eval` through the real binary: a dataset of cases run against
//! the scripted model, the results it writes, and the exit code a script
//! reads to know whether the answers met the bar.
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Output, Stdio};
use tempfile::TempDir;

/// A project whose config points at the scripted model, with `cases` as
/// its dataset.
fn project(server: &MockServer, cases: &[Value]) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key = "sk-test"

        [jobs.support]
        system_prompt = "Answer the customer."
        message_template = "{{{{tier}}}} customer asks: {{{{input}}}}"

        [jobs.sums]
        system_prompt = "Do the sum."
        tools = ["calculate"]
        "#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    write_cases(dir.path(), "cases.jsonl", cases);
    dir
}

fn write_cases(dir: &Path, name: &str, cases: &[Value]) {
    let lines: Vec<String> = cases.iter().map(Value::to_string).collect();
    std::fs::write(dir.join(name), lines.join("\n")).expect("the dataset is written");
}

async fn acton(dir: &Path, args: &[&str]) -> Output {
    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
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
        .expect("the binary runs");
    let stderr = String::from_utf8_lossy(&output.stderr);
    // However the trials went, the evaluation itself ended as it should.
    assert!(
        args[0] != "eval" || !stderr.contains("Message delivery failed"),
        "{stderr}"
    );
    output
}

/// The one JSON object `eval --json` prints on stdout.
fn results_on_stdout(output: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 1, "exactly one line on stdout: {stdout:?}");
    serde_json::from_str(lines[0]).expect("the line is JSON")
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("{} is readable: {error}", path.display()));
    serde_json::from_str(&text).expect("the file is JSON")
}

/// The text of the last user message a request carried.
fn asked(request: &Value) -> String {
    request["messages"]
        .as_array()
        .and_then(|messages| {
            messages
                .iter()
                .rev()
                .find(|message| message["role"] == "user")
        })
        .map(|message| message["content"].to_string())
        .unwrap_or_default()
}

fn refund_and_cancel() -> Vec<Value> {
    vec![
        json!({
            "id": "refund",
            "input": "Where is my refund?",
            "params": { "tier": "Gold" },
            "expect": { "contains": "5 days", "not_contains": "sorry" },
        }),
        json!({
            "id": "cancel",
            "input": "Cancel my plan.",
            "params": { "tier": "Free" },
            "expect": { "regex": "(?i)cancelled" },
        }),
    ]
}

#[tokio::test]
async fn every_case_runs_as_the_job_would_run_it_and_passing_exits_0() {
    let server = MockServer::start(vec![
        Round::text("Your refund arrives in 5 days."),
        Round::text("Your plan is cancelled."),
    ])
    .await;
    let dir = project(&server, &refund_and_cancel());

    let output = acton(
        dir.path(),
        &[
            "--json",
            "eval",
            "support",
            "--dataset",
            "cases.jsonl",
            "--out",
            "run1",
        ],
    )
    .await;

    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let results = results_on_stdout(&output);
    assert_eq!(results["schemaVersion"], 1);
    assert_eq!(results["job"], "support");
    assert_eq!(results["provider"]["model"], "scripted");
    assert_eq!(results["dataset"]["cases"], 2);
    assert_eq!(results["summary"]["trials"], 2);
    assert_eq!(results["summary"]["passed"], 2);
    assert_eq!(results["summary"]["pass_rate"], 1.0);
    assert_eq!(results["verdict"]["passed"], true);
    assert_eq!(results["cases"][0]["id"], "refund");
    assert_eq!(
        results["cases"][0]["trials"][0]["answer"],
        "Your refund arrives in 5 days."
    );

    // Each case reached the model through the job's template.
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    assert!(
        asked(&requests[0]).contains("Gold customer asks: Where is my refund?"),
        "{}",
        asked(&requests[0])
    );
    assert!(asked(&requests[1]).contains("Free customer asks: Cancel my plan."));

    // The same results are on disk, with one record per trial beside them.
    let on_disk = read_json(&dir.path().join("run1/results.json"));
    assert_eq!(on_disk, results);
    let record = results["cases"][1]["trials"][0]["record"]
        .as_str()
        .expect("the trial names its record");
    assert_eq!(record, "records/0002-cancel-t1.json");
    let record = read_json(&dir.path().join("run1").join(record));
    assert_eq!(record["meta"]["command"], "eval");
    assert_eq!(record["meta"]["job"], "support");
    assert_eq!(
        record["meta"]["eval"],
        json!({ "case": "cancel", "trial": 1 })
    );
    assert_eq!(record["meta"]["input"]["stdin"], "Cancel my plan.");
    assert_eq!(record["meta"]["status"], "completed");
    assert_eq!(record["rounds"].as_array().map(Vec::len), Some(1));
}

#[tokio::test]
async fn an_answer_that_misses_its_check_fails_the_run_with_exit_8() {
    let server = MockServer::start(vec![
        Round::text("Your refund arrives in 5 days."),
        Round::text("I cannot help with that."),
    ])
    .await;
    let dir = project(&server, &refund_and_cancel());

    let output = acton(
        dir.path(),
        &["--json", "eval", "support", "--dataset", "cases.jsonl"],
    )
    .await;

    assert_eq!(output.status.code(), Some(8), "{output:?}");
    // The results are the one thing on stdout. The failure is in them and
    // on stderr, not in a second object.
    let results = results_on_stdout(&output);
    assert_eq!(results["summary"]["passed"], 1);
    assert_eq!(results["summary"]["pass_rate"], 0.5);
    assert_eq!(results["verdict"]["passed"], false);
    assert_eq!(
        results["verdict"]["reasons"][0],
        "the pass rate is 50.0%, and every trial has to pass"
    );
    assert_eq!(
        results["cases"][1]["trials"][0]["failures"][0],
        "the answer does not match /(?i)cancelled/"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("the evaluation did not pass"),
        "stderr: {stderr}"
    );
}

#[tokio::test]
async fn a_pass_rate_at_the_floor_passes() {
    let server = MockServer::start(vec![
        Round::text("Your refund arrives in 5 days."),
        Round::text("I cannot help with that."),
    ])
    .await;
    let dir = project(&server, &refund_and_cancel());

    let output = acton(
        dir.path(),
        &[
            "eval",
            "support",
            "--dataset",
            "cases.jsonl",
            "--fail-under",
            "0.5",
        ],
    )
    .await;

    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("PASS  refund  1/1"), "{stdout}");
    assert!(stdout.contains("FAIL  cancel  0/1"), "{stdout}");
    assert!(
        stdout.contains("1 of 2 trials passed, pass rate 50.0%"),
        "{stdout}"
    );
    // Progress goes to stderr, one line as each trial comes in.
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("[1/2] refund #1: pass"), "{stderr}");
    assert!(stderr.contains("[2/2] cancel #1: fail"), "{stderr}");
}

#[tokio::test]
async fn repeated_trials_run_each_case_again_and_count_separately() {
    let server = MockServer::start(vec![
        Round::text("Your refund arrives in 5 days."),
        Round::text("Your plan is cancelled."),
        Round::text("We are sorry, 5 days."),
        Round::text("Your plan is cancelled."),
    ])
    .await;
    let dir = project(&server, &refund_and_cancel());

    let output = acton(
        dir.path(),
        &[
            "--json",
            "eval",
            "support",
            "--dataset",
            "cases.jsonl",
            "--trials",
            "2",
            "--fail-under",
            "0.75",
        ],
    )
    .await;

    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let results = results_on_stdout(&output);
    assert_eq!(server.request_count(), 4);
    assert_eq!(results["trials_per_case"], 2);
    assert_eq!(results["summary"]["trials"], 4);
    assert_eq!(results["summary"]["passed"], 3);
    assert_eq!(results["summary"]["pass_rate"], 0.75);
    assert_eq!(results["cases"][0]["pass_rate"], 0.5);
    assert_eq!(results["cases"][0]["trials"][1]["passed"], false);
    assert_eq!(results["cases"][1]["pass_rate"], 1.0);
    // Two cases at 0.5 and 1.0 give an error bar.
    assert_eq!(results["summary"]["pass_rate_stderr"], 0.25);
}

#[tokio::test]
async fn a_run_is_held_to_an_earlier_one_case_by_case() {
    let cases = refund_and_cancel();
    let server = MockServer::start(vec![
        // The baseline: both pass.
        Round::text("Your refund arrives in 5 days."),
        Round::text("Your plan is cancelled."),
        // The run under test, twice: the second case no longer passes.
        Round::text("Your refund arrives in 5 days."),
        Round::text("I cannot help with that."),
        Round::text("Your refund arrives in 5 days."),
        Round::text("I cannot help with that."),
    ])
    .await;
    let dir = project(&server, &cases);
    let eval = |extra: &'static [&'static str]| {
        let mut args = vec!["--json", "eval", "support", "--dataset", "cases.jsonl"];
        args.extend_from_slice(extra);
        args
    };

    let before = acton(dir.path(), &eval(&["--out", "before"])).await;
    assert_eq!(before.status.code(), Some(0), "{before:?}");

    let after = acton(dir.path(), &eval(&["--baseline", "before/results.json"])).await;
    assert_eq!(after.status.code(), Some(8), "{after:?}");
    let results = results_on_stdout(&after);
    let comparison = &results["comparison"];
    assert_eq!(comparison["shared_cases"], 2);
    assert_eq!(comparison["baseline_pass_rate"], 1.0);
    assert_eq!(comparison["pass_rate"], 0.5);
    assert_eq!(comparison["change"], -0.5);
    assert_eq!(comparison["regressed"][0]["id"], "cancel");
    assert_eq!(comparison["dataset_changed"], false);
    assert_eq!(
        results["verdict"]["reasons"][0],
        "the pass rate fell 50.0 points from the baseline (100.0% to 50.0%), more than the \
         0.0 points allowed"
    );
    let said = "(100.0% to 50.0%). It may be chance, but without --max-drop any fall fails.";
    let stderr = String::from_utf8_lossy(&after.stderr);
    assert!(stderr.contains(said), "{stderr}");

    // The same fall is fine when that much is allowed. With a baseline the
    // run is held to the comparison, not to every trial passing.
    let allowed = acton(
        dir.path(),
        &eval(&["--baseline", "before/results.json", "--max-drop", "0.5"]),
    )
    .await;
    assert_eq!(allowed.status.code(), Some(0), "{allowed:?}");
    assert_eq!(results_on_stdout(&allowed)["verdict"]["passed"], true);
}

#[tokio::test]
async fn a_check_can_ask_which_tools_the_run_called() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "calculate", json!({ "expression": "2 + 2" })),
        Round::text("4"),
        Round::text("4"),
    ])
    .await;
    let cases = [
        json!({ "id": "uses-it", "input": "2 + 2?",
                "expect": { "equals": "4", "tools_called": "calculate" } }),
        json!({ "id": "guesses", "input": "2 + 2?",
                "expect": { "equals": "4", "tools_called": "calculate" } }),
    ];
    let dir = project(&server, &cases);

    let output = acton(
        dir.path(),
        &["--json", "eval", "sums", "--dataset", "cases.jsonl"],
    )
    .await;

    assert_eq!(output.status.code(), Some(8), "{output:?}");
    let results = results_on_stdout(&output);
    assert_eq!(results["cases"][0]["trials"][0]["passed"], true);
    assert_eq!(
        results["cases"][0]["trials"][0]["tool_calls"],
        json!(["calculate"])
    );
    // The right answer without the tool is not what the case asked for.
    assert_eq!(
        results["cases"][1]["trials"][0]["failures"],
        json!(["the tool \"calculate\" was not called"])
    );
}

#[tokio::test]
async fn a_placeholder_inside_a_cases_input_reaches_the_model_as_written() {
    let server = MockServer::start(vec![Round::text("ok")]).await;
    let cases = [json!({
        "id": "only",
        "input": "What does {{tier}} mean?",
        "params": { "tier": "Gold" },
        "expect": { "contains": "ok" },
    })];
    let dir = project(&server, &cases);

    let output = acton(dir.path(), &["eval", "support", "--dataset", "cases.jsonl"]).await;

    assert!(output.status.success(), "{output:?}");
    let sent = server.requests()[0]["messages"].to_string();
    assert!(
        sent.contains("Gold customer asks: What does {{tier}} mean?"),
        "{sent}"
    );
}

#[tokio::test]
async fn a_provider_that_is_down_fails_the_trials_and_exits_5_not_8() {
    let server = MockServer::start(vec![Round::server_error(); 16]).await;
    let cases = [json!({
        "id": "only",
        "input": "hello",
        "params": { "tier": "Gold" },
        "expect": { "contains": "hello" },
    })];
    let dir = project(&server, &cases);

    let output = acton(
        dir.path(),
        &["--json", "eval", "support", "--dataset", "cases.jsonl"],
    )
    .await;

    // The evaluation ran to the end and printed what it found. Nothing in
    // it says the answers got worse, so the exit code is the provider's 5
    // and not the 8 of a missed bar.
    assert_eq!(output.status.code(), Some(5), "{output:?}");
    let results = results_on_stdout(&output);
    assert_eq!(results["summary"]["errors"], 1);
    assert_eq!(results["summary"]["passed"], 0);
    let trial = &results["cases"][0]["trials"][0];
    assert_eq!(trial["passed"], false);
    assert_eq!(trial["error"]["kind"], "provider");
    assert_eq!(results["verdict"]["passed"], false);
    assert_eq!(results["verdict"]["undecided"], true);
    let stderr = String::from_utf8_lossy(&output.stderr);
    // The last line has the reason and nothing of a bar.
    let last = stderr.lines().last().unwrap_or_default();
    assert!(
        last.starts_with("error: the evaluation could not be judged: "),
        "{stderr}"
    );
    assert!(!last.contains("bar") && !last.contains("trial"), "{stderr}");
}

/// The answer would pass its check as far as it got, and the connection
/// closed before the server said that it is whole.
#[tokio::test]
async fn an_answer_that_breaks_off_is_not_judged() {
    let server = MockServer::start_looping(vec![Round::breaks_off("hello, and")]).await;
    let case = json!({
        "id": "one",
        "input": "hi",
        "params": { "tier": "Gold" },
        "expect": { "contains": "hello" },
    });
    let dir = project(&server, &[case]);
    let output = acton(
        dir.path(),
        &["--json", "eval", "support", "--dataset", "cases.jsonl"],
    )
    .await;

    assert_eq!(output.status.code(), Some(5), "{output:?}");
    let results = results_on_stdout(&output);
    assert_eq!(results["summary"]["not_judged"], 1, "{results}");
    assert_eq!(
        results["cases"][0]["trials"][0]["error"]["kind"],
        "provider"
    );
    // The provider may charge for the three requests, and a cap counts them.
    assert_eq!(results["summary"]["unreported"], 3, "{results}");
    assert_eq!(results["cases"][0]["trials"][0]["unreported"], 3);

    let args = ["eval", "support", "--dataset", "cases.jsonl"];
    let output = acton(dir.path(), &args).await;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let said = "tokens not known: 3 requests ended before saying what was used";
    assert!(stdout.contains(said), "{stdout}");
}

#[tokio::test]
async fn the_report_names_who_answered_when_it_was_not_the_provider_asked() {
    let first = MockServer::start_looping(vec![Round::refused(401, "no such key")]).await;
    let backup = MockServer::start_looping(vec![Round::text("hello")]).await;
    let case = |id: &str| json!({ "id": id, "input": "hi", "expect": { "contains": "hello" } });
    let dir = project(&first, &[case("one"), case("two")]);
    let config = format!(
        r#"
        default_provider = "first"

        [providers.first]
        type = "openai-compatible"
        model = "large"
        base_url = "{}"
        api_key = "sk-wrong"
        failover = ["backup"]

        [providers.backup]
        type = "openai-compatible"
        model = "small"
        base_url = "{}"
        api_key = "sk-test"

        [jobs.greet]
        system_prompt = "Greet."
        "#,
        first.base_url(),
        backup.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    let eval = ["eval", "greet", "--dataset", "cases.jsonl"];

    let before = acton(dir.path(), &[&eval[..], &["--out", "before"]].concat()).await;

    assert_eq!(before.status.code(), Some(0), "{before:?}");
    let stood_in = "'backup' (small) answered 2 of 2 trials, in the place of 'first'";
    let text = String::from_utf8_lossy(&before.stdout).into_owned();
    assert!(text.contains(stood_in), "{text}");
    let results = read_json(&dir.path().join("before/results.json"));
    assert_eq!(results["provider"]["name"], "first");
    let by = json!({ "model": "small", "provider": "backup" });
    assert_eq!(results["cases"][0]["trials"][0]["answered_by"], json!([by]));
    assert_eq!(results["summary"]["answered_by"][0]["trials"], 2);

    let after = [
        &eval[..],
        &["--baseline", "before/results.json", "--provider", "backup"],
    ];
    let after = acton(dir.path(), &after.concat()).await;
    let text = String::from_utf8_lossy(&after.stdout).into_owned();
    let said = "the baseline has answers of 'backup' (small), who stood in for";
    assert!(text.contains(said) && !text.contains(stood_in), "{text}");

    // Beside other models nobody stands in for one.
    let both = [&eval[..], &["--model", "first", "--model", "backup"]].concat();
    let both = acton(dir.path(), &both).await;
    let text = String::from_utf8_lossy(&both.stdout).into_owned();
    assert!(
        text.contains("first  none of 2 trials could be judged"),
        "{text}"
    );
    assert!(!text.contains("in the place of"), "{text}");
}

#[tokio::test]
async fn a_wrong_answer_beside_a_provider_failure_is_still_exit_8() {
    // The first case is answered wrongly. Every request after that fails.
    let mut rounds = vec![Round::text("I can't help with that.")];
    rounds.extend(vec![Round::server_error(); 16]);
    let server = MockServer::start(rounds).await;
    let dir = project(&server, &refund_and_cancel());

    let output = acton(
        dir.path(),
        &["--json", "eval", "support", "--dataset", "cases.jsonl"],
    )
    .await;

    // Even with the lost run counted as a pass, the bar is missed.
    assert_eq!(output.status.code(), Some(8), "{output:?}");
    let results = results_on_stdout(&output);
    assert_eq!(results["cases"][0]["trials"][0]["passed"], false);
    assert_eq!(results["cases"][0]["trials"][0]["error"], Value::Null);
    assert_eq!(
        results["cases"][1]["trials"][0]["error"]["kind"],
        "provider"
    );
    assert_eq!(results["verdict"].get("undecided"), None);
}

#[tokio::test]
async fn a_case_that_checks_nothing_is_refused_before_any_model_is_called() {
    let server = MockServer::start(vec![]).await;
    let cases = [
        json!({ "id": "checked", "input": "hello", "expect": { "contains": "hi" } }),
        json!({ "id": "unchecked", "input": "hello", "params": { "tier": "Gold" } }),
    ];
    let dir = project(&server, &cases);

    let output = acton(
        dir.path(),
        &["--json", "eval", "support", "--dataset", "cases.jsonl"],
    )
    .await;

    assert_eq!(output.status.code(), Some(4), "{output:?}");
    assert!(mock_llm::only_an_error(&output.stdout), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("case 'unchecked' has no checks"),
        "{stderr}"
    );
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn a_grader_alone_is_enough_to_judge_a_case_with_no_checks() {
    let server = MockServer::start(vec![Round::text("It takes 5 days.")]).await;
    let cases = [json!({ "id": "only", "input": "hello", "params": { "tier": "Gold" } })];
    let dir = project(&server, &cases);

    let output = acton(
        dir.path(),
        &[
            "--json",
            "eval",
            "support",
            "--dataset",
            "cases.jsonl",
            "--grader",
            "grep -q days",
            "--grader-timeout",
            "30",
        ],
    )
    .await;

    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert_eq!(results_on_stdout(&output)["summary"]["passed"], 1);
}

#[tokio::test]
async fn a_grader_judges_answers_the_checks_cannot() {
    let server = MockServer::start(vec![
        Round::text("Your refund arrives in 5 days."),
        Round::text("Your plan is cancelled."),
    ])
    .await;
    let dir = project(&server, &refund_and_cancel());
    // Passes an answer only when it says how long something takes.
    let grader = r#"grep -q days || { echo "does not say when"; exit 1; }"#;

    let output = acton(
        dir.path(),
        &[
            "--json",
            "eval",
            "support",
            "--dataset",
            "cases.jsonl",
            "--grader",
            grader,
        ],
    )
    .await;

    assert_eq!(output.status.code(), Some(8), "{output:?}");
    let results = results_on_stdout(&output);
    assert_eq!(results["cases"][0]["trials"][0]["passed"], true);
    assert_eq!(
        results["cases"][1]["trials"][0]["failures"],
        json!(["the grader failed it: does not say when"])
    );
}

#[tokio::test]
async fn a_grader_that_cannot_judge_leaves_the_evaluation_undecided_with_exit_5() {
    let down = "the grader could not judge it: the judge is down";
    let graders = [
        ("echo 'the judge is down'; exit 75", down),
        (
            "no-such-judge-here 2>/dev/null",
            "the grader could not be run: exit code 127",
        ),
    ];
    for (grader, why) in graders {
        let server = MockServer::start(vec![
            Round::text("Your refund arrives in 5 days."),
            Round::text("Your plan is cancelled."),
        ])
        .await;
        let dir = project(&server, &refund_and_cancel());

        let output = acton(
            dir.path(),
            &[
                "--json",
                "eval",
                "support",
                "--dataset",
                "cases.jsonl",
                "--grader",
                grader,
            ],
        )
        .await;

        assert_eq!(output.status.code(), Some(5), "{output:?}");
        let results = results_on_stdout(&output);
        assert_eq!(results["verdict"]["undecided"], true);
        assert_eq!(results["summary"]["errors"], 2);
        let trial = &results["cases"][0]["trials"][0];
        assert_eq!(trial["error"], json!({ "kind": "grader", "message": why }));
        // The answer was paid for and is still there.
        assert_eq!(trial["answer"], "Your refund arrives in 5 days.");
    }
}

#[tokio::test]
async fn a_dataset_that_cannot_be_read_stops_before_any_model_is_called() {
    let server = MockServer::start(vec![]).await;
    let dir = project(
        &server,
        &[json!({ "input": "hello", "expect": { "contain": "typo" } })],
    );

    let output = acton(
        dir.path(),
        &["--json", "eval", "support", "--dataset", "cases.jsonl"],
    )
    .await;

    assert_eq!(output.status.code(), Some(4), "{output:?}");
    assert!(mock_llm::only_an_error(&output.stdout), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("line 1"), "{stderr}");
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn a_baseline_with_none_of_these_cases_stops_before_any_model_is_called() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server, &refund_and_cancel());
    let other = json!({
        "schemaVersion": 1,
        "dataset": { "path": "other.jsonl", "blake3": "x", "cases": 1 },
        "cases": [{ "id": "something-else", "pass_rate": 1.0 }],
    });
    std::fs::write(dir.path().join("other.json"), other.to_string()).expect("written");

    let output = acton(
        dir.path(),
        &[
            "eval",
            "support",
            "--dataset",
            "cases.jsonl",
            "--baseline",
            "other.json",
        ],
    )
    .await;

    assert_eq!(output.status.code(), Some(4), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("nothing to compare"), "{stderr}");
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn trials_run_side_by_side_when_asked() {
    let rounds = vec![Round::text("Your refund arrives in 5 days."); 6];
    let server = MockServer::start(rounds).await;
    let cases: Vec<Value> = (1..=6)
        .map(|n| {
            json!({ "id": format!("case-{n}"), "input": "Where is my refund?",
                    "params": { "tier": "Gold" }, "expect": { "contains": "5 days" } })
        })
        .collect();
    let dir = project(&server, &cases);

    let output = acton(
        dir.path(),
        &[
            "--json",
            "eval",
            "support",
            "--dataset",
            "cases.jsonl",
            "--concurrency",
            "3",
            "--out",
            "out",
        ],
    )
    .await;

    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let results = results_on_stdout(&output);
    assert_eq!(results["concurrency"], 3);
    assert_eq!(results["summary"]["passed"], 6);
    assert_eq!(server.request_count(), 6);
    // Results stay in dataset order however the trials finished, and every
    // trial kept its own record.
    let ids: Vec<&str> = results["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .filter_map(|case| case["id"].as_str())
        .collect();
    assert_eq!(
        ids,
        ["case-1", "case-2", "case-3", "case-4", "case-5", "case-6"]
    );
    let records = std::fs::read_dir(dir.path().join("out/records"))
        .expect("the records directory exists")
        .count();
    assert_eq!(records, 6);
}

#[tokio::test]
async fn a_case_made_from_a_chat_turn_runs_with_the_conversation_before_it() {
    let server = MockServer::start(vec![Round::text("3 of them are comments.")]).await;
    let dir = project(&server, &[]);
    // The record of a chat's second turn, as much of it as `case` reads.
    let record = json!({
        "schemaVersion": 1,
        "meta": {
            "id": "turn_01maqpn1fee5gtg3adhkjr900t",
            "command": "chat",
            "job": "chat",
            "status": "completed",
            "input": { "stdin": "And how many are comments?", "params": {} }
        },
        "rounds": [{
            "messages_carried": 0,
            "messages_added": [
                { "role": "system", "content": "The system prompt of that day." },
                { "role": "user", "content": "How many lines does the config have?" },
                { "role": "assistant", "content": "15 lines." },
                { "role": "user", "content": "And how many are comments?" }
            ]
        }]
    });
    std::fs::write(dir.path().join("turn.json"), record.to_string()).expect("record is written");
    std::fs::remove_file(dir.path().join("cases.jsonl")).expect("the empty dataset goes");

    let made = acton(
        dir.path(),
        &[
            "case",
            "turn.json",
            "--expect",
            r#"{"contains": "3"}"#,
            "--id",
            "comments",
            "--dataset",
            "cases.jsonl",
        ],
    )
    .await;
    assert_eq!(made.status.code(), Some(0), "{made:?}");
    let said = String::from_utf8_lossy(&made.stderr);
    assert!(said.contains("eval chat --dataset cases.jsonl"), "{said}");

    let output = acton(
        dir.path(),
        &["--json", "eval", "chat", "--dataset", "cases.jsonl"],
    )
    .await;

    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let results = results_on_stdout(&output);
    assert_eq!(results["job"], "chat");
    assert_eq!(results["summary"]["passed"], 1);

    // The model was sent the conversation, under the chat's system prompt
    // of today and not the recorded one.
    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    let messages = requests[0]["messages"].as_array().expect("messages");
    let roles: Vec<&str> = messages
        .iter()
        .filter_map(|message| message["role"].as_str())
        .collect();
    assert_eq!(
        roles,
        ["system", "user", "assistant", "user"],
        "{messages:?}"
    );
    assert!(
        !messages[0]["content"]
            .to_string()
            .contains("The system prompt of that day"),
        "{messages:?}"
    );
    assert!(messages[1]["content"]
        .to_string()
        .contains("How many lines does the config have?"));
    assert!(messages[2]["content"].to_string().contains("15 lines."));
    assert!(asked(&requests[0]).contains("And how many are comments?"));
}

#[tokio::test]
async fn a_job_named_chat_in_the_config_is_the_one_eval_runs() {
    let server = MockServer::start(vec![Round::text("ok")]).await;
    let dir = project(
        &server,
        &[json!({ "id": "one", "input": "hello", "expect": { "contains": "ok" } })],
    );
    let config = dir.path().join("acton-ai.toml");
    let mut text = std::fs::read_to_string(&config).expect("config is read");
    text.push_str("\n[jobs.chat]\nsystem_prompt = \"My own chat job.\"\n");
    std::fs::write(&config, text).expect("config is written");

    let output = acton(
        dir.path(),
        &["--json", "eval", "chat", "--dataset", "cases.jsonl"],
    )
    .await;

    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let requests = server.requests();
    assert!(
        requests[0]["messages"][0]["content"]
            .to_string()
            .contains("My own chat job."),
        "{:?}",
        requests[0]["messages"]
    );
}

/// A turn of a chat that took many rounds was kept, and runs as it did there.
/// A job of the person's own has the library's limit.
#[tokio::test]
async fn a_turn_of_many_rounds_runs_as_in_the_chat() {
    for (own, passed) in [("", 0), ("\n[jobs.chat]\nsystem_prompt = \"Mine.\"\n", 8)] {
        let sum = |round: usize| json!({ "expression": format!("{round} + 1") });
        let rounds = (0..12).map(|round| {
            let call = format!("call_{round}");
            Round::tool_call(&call, "calculate", sum(round))
        });
        let rounds = rounds.chain([Round::text("ok")]).collect();
        let server = MockServer::start(rounds).await;
        let case = json!({ "id": "long", "input": "count", "expect": { "contains": "ok" } });
        let dir = project(&server, &[case]);
        let config = dir.path().join("acton-ai.toml");
        let text = std::fs::read_to_string(&config).expect("config is read");
        std::fs::write(&config, text + own).expect("config is written");
        let run = ["eval", "chat", "--dataset", "cases.jsonl"];
        let output = acton(dir.path(), &run).await;
        assert_eq!(output.status.code(), Some(passed), "{own}: {output:?}");
    }
}

#[tokio::test]
async fn a_case_with_earlier_tool_calls_is_sent_them_and_the_job_need_not_have_the_tools() {
    let server = MockServer::start(vec![Round::text("It says 42.")]).await;
    let call = json!({ "id": "call_1", "name": "read_file", "arguments": { "path": "a.txt" } });
    let case = json!({
        "id": "reads",
        "history": [
            { "role": "user", "content": "Read a.txt." },
            { "role": "assistant", "content": "", "tool_calls": [call] },
            { "role": "tool", "tool_call_id": "call_1", "content": "the answer is 42" },
            { "role": "assistant", "content": "Done." },
        ],
        "input": "What does it say?",
        "expect": { "contains": "42" },
    });
    let dir = project(&server, &[case]);

    let output = acton(dir.path(), &["eval", "sums", "--dataset", "cases.jsonl"]).await;

    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let said = String::from_utf8_lossy(&output.stderr);
    let lacks = "1 case has earlier calls of read_file, which the job 'sums' does not have";
    assert!(said.contains(lacks), "{said}");
    let request = &server.requests()[0];
    let messages = request["messages"].as_array().expect("messages");
    assert_eq!(messages.len(), 6, "{messages:?}");
    let sent = &messages[2]["tool_calls"][0];
    assert_eq!(sent["id"], "call_1");
    assert_eq!(sent["function"]["name"], "read_file");
    assert_eq!(messages[3]["role"], "tool");
    assert_eq!(messages[3]["tool_call_id"], "call_1");
    assert!(messages[3]["content"]
        .to_string()
        .contains("the answer is 42"));
    let offered = request["tools"].as_array().expect("the job's own tool");
    assert_eq!(offered.len(), 1, "{offered:?}");
}

/// The checks judge the answer as it is, and the report says why it may
/// have missed them.
#[tokio::test]
async fn an_answer_that_was_cut_off_is_checked_and_counted() {
    let server = MockServer::start(vec![
        Round::text("Your refund").with_finish_reason("length"),
        Round::text("Your plan is cancelled."),
    ])
    .await;
    let dir = project(&server, &refund_and_cancel());
    let args = [
        "eval",
        "support",
        "--dataset",
        "cases.jsonl",
        "--out",
        "run",
    ];
    let output = acton(dir.path(), &args).await;

    let said = String::from_utf8_lossy(&output.stdout).into_owned();
    assert_eq!(output.status.code(), Some(8), "{output:?}");
    assert!(said.contains("1 trial's answer is not complete"), "{said}");
    let results = read_json(&dir.path().join("run/results.json"));
    assert_eq!(results["summary"]["cut_off"], 1);
    assert_eq!(results["cases"][0]["trials"][0]["cut_off"], true);
    assert_eq!(results["cases"][1]["trials"][0].get("cut_off"), None);
}

#[tokio::test]
async fn a_trial_without_an_answer_is_in_the_totals() {
    // It is asked twice more before the run gives up.
    let thinks = Round::text("")
        .with_finish_reason("length")
        .with_usage(1_000, 100);
    let answers = Round::text("2").with_usage(500, 1);
    let server = MockServer::start(vec![thinks.clone(), thinks.clone(), thinks, answers]).await;
    let cases = [
        json!({ "id": "a", "input": "1 + 1?", "expect": { "contains": "2" } }),
        json!({ "id": "b", "input": "1 + 1?", "expect": { "contains": "2" } }),
    ];
    let dir = project(&server, &cases);
    let config = dir.path().join("acton-ai.toml");
    let toml = std::fs::read_to_string(&config).expect("the config reads");
    let price = "[providers.local.pricing]\ninput_per_mtok = 3.0\noutput_per_mtok = 10.0\n";
    std::fs::write(&config, format!("{toml}\n{price}")).expect("the config is written");

    let args = ["--json", "eval", "sums", "--dataset", "cases.jsonl"];
    let output = acton(dir.path(), &args).await;

    let results = results_on_stdout(&output);
    assert_eq!(
        results["cases"][0]["trials"][0]["error"]["kind"],
        "no_answer"
    );
    let summary = &results["summary"];
    assert_eq!(summary["input_tokens"], 3_500, "{summary:#}");
    assert_eq!(summary["output_tokens"], 301, "{summary:#}");
    assert_eq!(summary["cost_usd"], 0.01351, "{summary:#}");
}

/// A job of three cases, capped at 1,000 tokens where the first answer takes
/// 1,200.
async fn capped(answer: &str, extra: &[&str]) -> (TempDir, Output) {
    let round = Round::text(answer).with_usage(1_200, 0);
    let server = MockServer::start_looping(vec![round]).await;
    let cases: Vec<Value> = ["one", "two", "three"]
        .iter()
        .map(|id| json!({ "id": id, "input": id, "expect": { "contains": "done" } }))
        .collect();
    let dir = project(&server, &cases);
    let config = dir.path().join("acton-ai.toml");
    let toml = std::fs::read_to_string(&config).expect("the config reads");
    let toml = format!("{toml}\n[budget.provider_tokens]\nlocal = 1000\n");
    std::fs::write(&config, toml).expect("the config is written");
    let args = ["eval", "sums", "--dataset", "cases.jsonl", "--out", "out"];
    let output = acton(dir.path(), &[&args, extra].concat()).await;
    assert_eq!(server.request_count(), 1);
    (dir, output)
}

#[tokio::test]
async fn a_spending_cap_halfway_exits_5_and_writes_no_results() {
    let (dir, output) = capped("done", &[]).await;

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(5), "{stderr}");
    assert!(stderr.contains("1 of 3 trials finished"), "{stderr}");
    assert!(stderr.contains("no results.json was written"), "{stderr}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Ended early at a spending cap"), "{stdout}");
    assert!(stdout.contains("1 of 1 trial passed\n"), "{stdout}");
    assert!(!stdout.contains("pass rate"), "{stdout}");
    let records = "holds a record of the trial that finished, and of the one that the cap ended";
    assert!(stderr.contains(records), "{stderr}");
    // The cap is said once, in the command's own words.
    let caps: Vec<_> = stderr.lines().filter(|it| it.contains("cap on")).collect();
    assert_eq!(
        caps,
        ["the cap on 'local' is reached: 1200 of 1000 tokens"],
        "{stderr}"
    );
    assert!(!stderr.contains("budget event"), "{stderr}");
    assert!(!dir.path().join("out/results.json").exists());
    assert!(dir.path().join("out/records/0001-one-t1.json").exists());
    assert!(dir.path().join("out/records/0002-two-t1.json").exists());
}

#[tokio::test]
async fn a_spending_cap_after_a_wrong_answer_that_settles_it_exits_8() {
    let (dir, output) = capped("no", &["--json"]).await;

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(8), "{stderr}");
    // What decides the exit code comes first, then the cap.
    let said = "the evaluation did not pass: with every other trial counted as passed, the pass \
                rate is 66.7%, and every trial has to pass. A spending cap was reached";
    assert!(stderr.contains(said), "{stderr}");
    let results = results_on_stdout(&output);
    assert_eq!(results["interrupted"], true);
    assert_eq!(results["summary"]["errors"], 0, "{results:#}");
    assert!(!dir.path().join("out/results.json").exists());
}

#[tokio::test]
async fn a_key_in_an_answer_is_not_printed() {
    let key = "sk-made-up-0123456789";
    let server = MockServer::start(vec![Round::text(&format!("done: {key}"))]).await;
    let cases = [json!({ "id": "one", "input": "x", "expect": { "contains": "done" } })];
    let dir = project(&server, &cases);
    let config = dir.path().join("acton-ai.toml");
    let toml = std::fs::read_to_string(&config).expect("the config reads");
    std::fs::write(&config, toml.replace("sk-test", key)).expect("the config is written");
    // The grader reads what the model wrote.
    let grader = format!("grep -q {key}");
    let args = ["--json", "eval", "sums", "--dataset", "cases.jsonl"];

    let output = acton(dir.path(), &[&args[..], &["--grader", &grader]].concat()).await;

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{stderr}");
    let results = results_on_stdout(&output);
    assert_eq!(
        results["cases"][0]["trials"][0]["answer"],
        "done: [redacted]"
    );
    assert!(!results.to_string().contains(key), "{results:#}");
    assert!(!stderr.contains(key), "{stderr}");
}

/// The verdict fails the command, and that must not hide where the results
/// are: they were paid for.
#[tokio::test]
async fn results_that_could_not_be_put_in_place_are_named_whatever_the_verdict() {
    let server = MockServer::start_looping(vec![Round::text("no")]).await;
    let case = json!({"id": "a", "input": "one", "expect": {"contains": "yes"}});
    let dir = project(&server, &[case]);
    let run = [
        "eval",
        "support",
        "--dataset",
        "cases.jsonl",
        "--out",
        "out",
    ];
    let first = acton(dir.path(), &run).await;
    assert_eq!(first.status.code(), Some(8));
    let blocks = "out/unfinished/replaced/records/0001-a-t1.json/held";
    std::fs::create_dir_all(dir.path().join(blocks)).expect("a folder in the way");

    let second = acton(dir.path(), &[&["--quiet"], &run[..]].concat()).await;

    let stderr = String::from_utf8_lossy(&second.stderr);
    assert_eq!(second.status.code(), Some(8), "{stderr}");
    assert!(stderr.contains("0001-a-t1.json"), "{stderr}");
    let beside = Path::new("out").join("unfinished").join("results.json");
    let named = format!("They are in '{}'", beside.display());
    assert!(stderr.contains(&named), "{stderr}");
    assert!(dir.path().join(beside).exists());
}
