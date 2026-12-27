//! `acton-ai case` through the real binary: the record of a run that went
//! wrong becomes a case, and `eval` then fails until the answer is right.
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Output, Stdio};
use tempfile::TempDir;
use tokio::io::AsyncWriteExt as _;

/// The key the project's provider is configured with.
const PROVIDER_KEY: &str = "plain-provider-key-for-tests";

fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key = "{PROVIDER_KEY}"

        [jobs.support]
        system_prompt = "Answer the customer. Internal note: escalate after two tries."
        message_template = "{{{{tier}}}} customer asks: {{{{input}}}}"
        "#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

async fn acton(dir: &Path, args: &[&str], stdin: Option<&str>) -> Output {
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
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
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("the binary starts");
    if let (Some(text), Some(mut pipe)) = (stdin, child.stdin.take()) {
        pipe.write_all(text.as_bytes())
            .await
            .expect("stdin is written");
    }
    child.wait_with_output().await.expect("the binary runs")
}

fn lines_of(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("{} is readable: {error}", path.display()))
        .lines()
        .map(|line| serde_json::from_str(line).expect("each line is JSON"))
        .collect()
}

/// Runs the support job once, with a record, and returns the project.
async fn a_recorded_run(server: &MockServer, asked: &str) -> TempDir {
    let dir = project(server);
    let ran = acton(
        dir.path(),
        &[
            "run-job",
            "support",
            "--param",
            "tier=Gold",
            "--record",
            "run.json",
        ],
        Some(asked),
    )
    .await;
    assert_eq!(ran.status.code(), Some(0), "{ran:?}");
    dir
}

#[tokio::test]
async fn a_run_that_answered_wrongly_becomes_a_case_that_fails_until_it_is_right() {
    // Production: the customer is told the wrong thing.
    let server = MockServer::start(vec![
        Round::text("Refunds are not possible. Card on file: 4111 1111 1111 1111."),
        // The same wrong answer when the case is first evaluated,
        Round::text("Refunds are not possible."),
        // and the right one after the fix.
        Round::text("Your refund arrives in 5 days."),
    ])
    .await;
    let dir = a_recorded_run(&server, "Where is my refund?").await;

    let made = acton(
        dir.path(),
        &[
            "case",
            "run.json",
            "--id",
            "refund-refused",
            "--expect",
            r#"{"contains": "5 days", "not_contains": "not possible"}"#,
            "--dataset",
            "cases.jsonl",
        ],
        None,
    )
    .await;

    assert_eq!(made.status.code(), Some(0), "{made:?}");
    let cases = lines_of(&dir.path().join("cases.jsonl"));
    assert_eq!(cases.len(), 1);
    let case = &cases[0];
    assert_eq!(case["id"], "refund-refused");
    assert_eq!(case["input"], "Where is my refund?");
    assert_eq!(case["params"], json!({ "tier": "Gold" }));
    assert_eq!(case["meta"]["job"], "support");
    assert_eq!(case["meta"]["run_status"], "completed");
    // The same line is what was printed.
    let printed: Value =
        serde_json::from_slice(&made.stdout).expect("stdout is the case and nothing else");
    assert_eq!(&printed, case);
    // Nothing of the run but its input is in the dataset: not the answer,
    // not the system prompt, not the provider's key.
    let dataset = std::fs::read_to_string(dir.path().join("cases.jsonl")).expect("readable");
    for left_behind in ["4111", "Internal note", PROVIDER_KEY] {
        assert!(!dataset.contains(left_behind), "{dataset}");
    }
    let said = String::from_utf8_lossy(&made.stderr);
    assert!(
        said.contains("acton-ai eval support --dataset cases.jsonl"),
        "{said}"
    );
    assert!(said.contains("private data"), "{said}");

    let eval = ["--json", "eval", "support", "--dataset", "cases.jsonl"];
    let before = acton(dir.path(), &eval, None).await;
    assert_eq!(before.status.code(), Some(8), "{before:?}");
    let after = acton(dir.path(), &eval, None).await;
    assert_eq!(after.status.code(), Some(0), "{after:?}");

    // Each evaluation gave the job what production gave it.
    let requests = server.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[1]["messages"], requests[0]["messages"]);
    assert_eq!(requests[2]["messages"], requests[0]["messages"]);
}

#[tokio::test]
async fn credentials_the_customer_pasted_do_not_reach_the_dataset() {
    let server = MockServer::start(vec![Round::text("Looking into it.")]).await;
    let asked = format!(
        "My deploy fails with 401. I use Authorization: Bearer abc123def456ghi789 and my \
         config has {PROVIDER_KEY} in it. Order 3f2c9a7e-51b4-4c8d-9e2a-7b6d5c4f3a21."
    );
    let dir = a_recorded_run(&server, &asked).await;

    let made = acton(
        dir.path(),
        &[
            "case",
            "run.json",
            "--unchecked",
            "--dataset",
            "cases.jsonl",
        ],
        None,
    )
    .await;

    assert_eq!(made.status.code(), Some(0), "{made:?}");
    let dataset = std::fs::read_to_string(dir.path().join("cases.jsonl")).expect("readable");
    assert!(!dataset.contains("abc123def456ghi789"), "{dataset}");
    assert!(!dataset.contains(PROVIDER_KEY), "{dataset}");
    // The order number is the customer's data and stays, with a warning.
    assert!(
        dataset.contains("3f2c9a7e-51b4-4c8d-9e2a-7b6d5c4f3a21"),
        "{dataset}"
    );
    let said = String::from_utf8_lossy(&made.stderr);
    assert!(said.contains("replaced with [redacted]"), "{said}");
    assert!(said.contains("could be an id, a hash or a key"), "{said}");
}

/// A check is not cleaned like the input is: with a word replaced it would
/// check something else. So it is refused, whether or not `eval` knows it.
#[tokio::test]
async fn a_check_or_a_name_that_holds_a_key_is_refused_without_repeating_it() {
    let server = MockServer::start(vec![Round::text("Looking into it.")]).await;
    let dir = a_recorded_run(&server, "Where is my refund?").await;
    let checks = format!(r#"{{"contains": "{PROVIDER_KEY}"}}"#);
    let unknown = format!(r#"{{"{PROVIDER_KEY}": "5 days"}}"#);
    let named = format!("about-{PROVIDER_KEY}");

    for (part, asked) in [
        ("its check", vec!["--expect", checks.as_str()]),
        ("its check", vec!["--expect", unknown.as_str()]),
        ("its name", vec!["--unchecked", "--id", named.as_str()]),
    ] {
        let mut command = vec!["case", "run.json", "--dataset", "cases.jsonl"];
        command.extend(asked);

        let refused = acton(dir.path(), &command, None).await;

        assert_ne!(refused.status.code(), Some(0), "{refused:?}");
        assert!(refused.stdout.is_empty(), "{refused:?}");
        let said = String::from_utf8_lossy(&refused.stderr);
        assert!(said.contains(part), "{said}");
        assert!(!said.contains(PROVIDER_KEY), "{said}");
    }
    assert!(!dir.path().join("cases.jsonl").exists());
}

#[tokio::test]
async fn a_case_is_not_added_twice_and_a_broken_dataset_is_not_added_to() {
    let server = MockServer::start(vec![Round::text("Looking into it.")]).await;
    let dir = a_recorded_run(&server, "Where is my refund?").await;
    let add = [
        "case",
        "run.json",
        "--id",
        "refund",
        "--expect",
        r#"{"contains": "5 days"}"#,
        "--dataset",
        "cases.jsonl",
    ];

    assert_eq!(acton(dir.path(), &add, None).await.status.code(), Some(0));
    let again = acton(dir.path(), &add, None).await;

    assert_eq!(again.status.code(), Some(4), "{again:?}");
    let said = String::from_utf8_lossy(&again.stderr);
    assert!(said.contains("the id 'refund' is used twice"), "{said}");
    assert!(again.stdout.is_empty(), "{again:?}");
    assert_eq!(lines_of(&dir.path().join("cases.jsonl")).len(), 1);
}

#[tokio::test]
async fn a_case_has_to_say_what_right_is_and_say_it_in_checks_eval_knows() {
    let server = MockServer::start(vec![Round::text("Looking into it.")]).await;
    let dir = a_recorded_run(&server, "Where is my refund?").await;

    let unsaid = acton(dir.path(), &["case", "run.json"], None).await;
    let misspelled = acton(
        dir.path(),
        &["case", "run.json", "--expect", r#"{"contain": "5 days"}"#],
        None,
    )
    .await;

    assert_eq!(unsaid.status.code(), Some(4), "{unsaid:?}");
    assert!(
        String::from_utf8_lossy(&unsaid.stderr).contains("--expect"),
        "{unsaid:?}"
    );
    assert_eq!(misspelled.status.code(), Some(4), "{misspelled:?}");
    assert!(
        String::from_utf8_lossy(&misspelled.stderr).contains("unknown field `contain`"),
        "{misspelled:?}"
    );
    assert!(misspelled.stdout.is_empty(), "{misspelled:?}");
}
