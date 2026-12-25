//! Exercise CLI schema delivery, provider feedback and the final output contract.
mod mock_llm;
mod run_job_proposals;

use acton_ai::extract::STRUCTURED_OUTPUT_TOOL;
use mock_llm::{provider_toml, runtime_pointed_at, tool_named, MockServer, Round};
use serde_json::{json, Value};
use std::process::{Output, Stdio};
use tempfile::TempDir;

fn schema() -> Value {
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": { "score": { "$ref": "#/$defs/score" } },
        "$defs": { "score": { "type": "integer", "minimum": 1, "maximum": 5 } },
        "required": ["score"],
        "additionalProperties": false
    })
}

fn fixture(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().unwrap();
    let config_dir = dir.path().join("config");
    std::fs::create_dir(&config_dir).unwrap();
    let config = format!(
        r#"{}
        [jobs.judge]
        system_prompt = "Rate the story."
        message_template = "Judge this."
        output_schema = "score.json"
        tools = []

        [jobs.inspect]
        system_prompt = "Inspect the story."
        message_template = "Inspect this."
        tools = ["calculate"]
        "#,
        provider_toml("local", server, "mock-model"),
    );
    std::fs::write(config_dir.join("acton-ai.toml"), config).unwrap();
    dir
}

async fn run(dir: &TempDir, args: &[&str]) -> Output {
    run_with_input(dir, args, Stdio::null()).await
}

async fn run_with_input(dir: &TempDir, args: &[&str], stdin: Stdio) -> Output {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        .args(["--config", "config/acton-ai.toml", "run-job"])
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .stdin(stdin)
        .kill_on_drop(true)
        .output()
        .await
        .unwrap()
}

#[tokio::test]
async fn shipped_skill_rewrites_then_checks_the_revision_with_the_judge_role() {
    let answer = json!({"score":4,"reason":"The point comes first."});
    let server = MockServer::start(vec![
        Round::text("Revised text."),
        Round::tool_call("bad", STRUCTURED_OUTPUT_TOOL, json!({"score":6})),
        Round::tool_call("good", STRUCTURED_OUTPUT_TOOL, answer.clone()),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config");
    std::fs::create_dir(&config).unwrap();
    let jobs = include_str!("../skills/acton-ai/assets/jobs.toml")
        .replace("http://127.0.0.1:8080/v1", server.base_url());
    let role = include_str!("../skills/acton-ai/assets/judge.md");
    std::fs::write(config.join("acton-ai.toml"), jobs).unwrap();
    std::fs::write(config.join("judge.md"), role).unwrap();
    std::fs::write(
        config.join("score.json"),
        include_str!("../skills/acton-ai/assets/score.json"),
    )
    .unwrap();
    let input = |text: &str| {
        let path = dir.path().join("input.txt");
        std::fs::write(&path, text).unwrap();
        Stdio::from(std::fs::File::open(path).unwrap())
    };
    let rewrite = run_with_input(
        &dir,
        &[
            "rewrite",
            "--json",
            "--param",
            "audience=editors",
            "--extra-body",
            r#"{"lora":[{"id":0,"scale":0.5}]}"#,
        ],
        input("Draft text."),
    )
    .await;
    assert!(rewrite.status.success(), "{rewrite:?}");
    let revision: Value = serde_json::from_slice(&rewrite.stdout).unwrap();
    assert_eq!(revision["stop_reason"], "end_turn");
    let judge = run_with_input(
        &dir,
        &["judge", "--json"],
        input(revision["text"].as_str().unwrap()),
    )
    .await;
    assert!(judge.status.success(), "{judge:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&judge.stdout).unwrap()["value"],
        answer
    );
    let requests = server.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[0]["lora"], json!([{"id":0,"scale":0.5}]));
    assert!(requests[0].get("tools").is_none());
    let prompt = requests[0]["messages"][1]["content"].as_str().unwrap();
    assert!(prompt.contains("editors") && prompt.contains("Draft text."));
    for request in &requests[1..] {
        assert!(request.get("lora").is_none());
        assert_eq!(request["messages"][0]["content"], role);
        assert!(request["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("Revised text."));
        assert_eq!(
            request["tool_choice"]["function"]["name"],
            STRUCTURED_OUTPUT_TOOL
        );
    }
}

#[tokio::test]
async fn config_schema_repairs_an_out_of_range_score_and_only_prints_the_valid_value() {
    let server = MockServer::start(vec![
        Round::tool_call("bad", STRUCTURED_OUTPUT_TOOL, json!({"score": 9})).with_usage(12, 3),
        Round::tool_call("fixed", STRUCTURED_OUTPUT_TOOL, json!({"score": 4}))
            .with_reasoning("private judgment", 2)
            .with_usage(18, 5),
    ])
    .await;
    let dir = fixture(&server);
    std::fs::write(dir.path().join("config/score.json"), schema().to_string()).unwrap();
    let output = run(
        &dir,
        &[
            "judge",
            "--json",
            "--session",
            "scored",
            "--extra-body",
            r#"{"judge_tuning":{"min_p":0.2}}"#,
        ],
    )
    .await;
    assert!(output.status.success(), "{output:?}");
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["job"], "judge");
    assert_eq!(result["schemaVersion"], 2);
    assert_eq!(result["stop_reason"], "tool_use");
    assert_eq!(result["input_tokens"], 30);
    assert_eq!(result["output_tokens"], 8);
    assert_eq!(result["reasoning_tokens"], 2);
    assert!(!result.to_string().contains("private judgment"));
    assert_eq!(result["value"], json!({"score": 4}));
    assert!(result.get("text").is_none());

    let saved = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        .args([
            "--config",
            "config/acton-ai.toml",
            "--json",
            "session",
            "show",
            "scored",
        ])
        .output()
        .await
        .unwrap();
    assert!(saved.status.success(), "{saved:?}");
    let session: Value = serde_json::from_slice(&saved.stdout).unwrap();
    let messages = session["recent_messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[1]["content"], result["value"].to_string());

    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    for request in &requests {
        assert_eq!(request["judge_tuning"], json!({"min_p":0.2}));
        assert_eq!(request["tools"].as_array().unwrap().len(), 1);
        let tool = tool_named(request, STRUCTURED_OUTPUT_TOOL).unwrap();
        let sent = &tool["function"]["parameters"];
        assert_eq!(sent["$defs"], schema()["$defs"]);
        assert!(sent.get("$schema").is_none());
        assert_eq!(
            request["tool_choice"]["function"]["name"],
            STRUCTURED_OUTPUT_TOOL
        );
    }
    let feedback = requests[1]["messages"].as_array().unwrap().last().unwrap();
    assert_eq!(feedback["role"], "tool");
    assert_eq!(feedback["tool_call_id"], "bad");
    assert!(feedback["content"].as_str().unwrap().contains("/score"));
}

#[tokio::test]
async fn file_schema_and_typed_extraction_offer_the_same_tool() {
    #[derive(schemars::JsonSchema, serde::Deserialize)]
    struct Score {
        score: u32,
    }

    let server = MockServer::start(vec![
        Round::tool_call(
            "answer",
            STRUCTURED_OUTPUT_TOOL,
            json!({"score": 3})
        );
        2
    ])
    .await;
    let dir = fixture(&server);
    let schema = acton_ai::extract::inlined_schema_for::<Score>();
    std::fs::write(dir.path().join("config/score.json"), schema.to_string()).unwrap();
    let output = run(&dir, &["judge"]).await;
    assert!(output.status.success(), "{output:?}");
    let runtime = runtime_pointed_at(&server, "matching-output-schemas").await;
    let typed = runtime
        .prompt("Judge this.")
        .system("Rate the story.")
        .extract::<Score>()
        .await
        .unwrap();
    runtime.shutdown().await.unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout).unwrap()["score"],
        typed.score
    );
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0], requests[1]);
}

#[tokio::test]
async fn schema_flag_overrides_a_missing_schema_relative_to_the_callers_directory() {
    let server = MockServer::start(vec![Round::tool_call(
        "answer",
        STRUCTURED_OUTPUT_TOOL,
        json!({"score": 5}),
    )])
    .await;
    let dir = fixture(&server);
    std::fs::write(dir.path().join("other.json"), schema().to_string()).unwrap();
    let output = run(&dir, &["judge", "--schema", "other.json"]).await;
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout).unwrap(),
        json!({"score": 5})
    );
    assert_eq!(server.request_count(), 1);
}

#[tokio::test]
async fn a_job_with_real_tools_can_use_them_before_recording_a_value() {
    let server = MockServer::start(vec![
        Round::tool_call("real", "calculate", json!({"expression":"1 + 2"})),
        Round::tool_call("answer", STRUCTURED_OUTPUT_TOOL, json!({"score":3})),
    ])
    .await;
    let dir = fixture(&server);
    std::fs::write(dir.path().join("other.json"), schema().to_string()).unwrap();
    let output = run(&dir, &["inspect", "--schema", "other.json", "--json"]).await;
    assert!(output.status.success(), "{output:?}");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["tool_choice"], "auto");
    assert!(tool_named(&requests[0], "calculate").is_some());
    assert!(tool_named(&requests[0], STRUCTURED_OUTPUT_TOOL).is_some());
    assert_eq!(
        requests[1]["messages"].as_array().unwrap().last().unwrap()["tool_call_id"],
        "real"
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout).unwrap()["value"],
        json!({"score":3})
    );
}

#[tokio::test]
async fn exhausted_repairs_print_the_last_error_and_no_answer() {
    let server = MockServer::start(vec![
        Round::tool_call("missing", STRUCTURED_OUTPUT_TOOL, json!({})),
        Round::tool_call(
            "extra",
            STRUCTURED_OUTPUT_TOOL,
            json!({"score": 2, "extra": true}),
        ),
        Round::tool_call("wrong", STRUCTURED_OUTPUT_TOOL, json!({"score": "invalid"})),
    ])
    .await;
    let dir = fixture(&server);
    std::fs::write(dir.path().join("config/score.json"), schema().to_string()).unwrap();
    let output = run(&dir, &["judge", "--json"]).await;
    assert!(!output.status.success());
    assert!(mock_llm::only_an_error(&output.stdout), "{output:?}");
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains("after 3 attempts"), "{error}");
    assert!(
        error.contains("/score") && error.contains("integer"),
        "{error}"
    );
    assert_eq!(server.request_count(), 3);
}

#[tokio::test]
async fn bad_schemas_fail_before_dispatch_and_name_the_file() {
    let server = MockServer::start(vec![]).await;
    let dir = fixture(&server);
    let path = dir.path().join("config/score.json");
    for contents in [
        None,
        Some("{"),
        Some(r#"{"type":"typo"}"#),
        Some(r#"{"$ref":"https://invalid.example/schema"}"#),
        Some(r#"{"$ref":"file:///missing.json"}"#),
    ] {
        if let Some(json) = contents {
            std::fs::write(&path, json).unwrap();
        }
        let output = run(&dir, &["judge", "--json"]).await;
        assert!(!output.status.success(), "{output:?}");
        assert!(mock_llm::only_an_error(&output.stdout), "{output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("score.json"),
            "{output:?}"
        );
    }
    assert_eq!(server.request_count(), 0);
}
