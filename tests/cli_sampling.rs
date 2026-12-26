//! Verify typed sampling options through the actual CLI and provider requests.
mod mock_llm;

use acton_ai::prelude::{ExtraBody, ReasoningEffort, SamplingParams, STRUCTURED_OUTPUT_TOOL};
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::json;
use std::process::{Output, Stdio};
use tempfile::TempDir;

fn fixture(server: &MockServer, jobs: &str) -> TempDir {
    let dir = tempfile::tempdir().unwrap();
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "gemma"
        base_url = "{}"
        seed = 42
        top_k = 20
        top_p = 0.92
        temperature = 0.8
        max_tokens = 2048
        reasoning_effort = "high"
        stop_sequences = ["ORIGINAL"]
        extra_body = {{ user_setting = true }}

        [jobs.write]
        system_prompt = "Write."
        message_template = "A draft"
        tools = []
        {jobs}
        "#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).unwrap();
    dir
}

async fn invoke(dir: &TempDir, args: &[&str]) -> Output {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        .args(["--config", "acton-ai.toml", "--json"])
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .unwrap()
}

async fn success(dir: &TempDir, args: &[&str]) {
    let output = invoke(dir, args).await;
    assert!(output.status.success(), "{args:?}: {output:?}");
}

#[tokio::test]
async fn the_job_overrides_only_the_settings_it_names_for_that_run() {
    let server = MockServer::start(vec![Round::text("done"); 2]).await;
    let dir = fixture(
        &server,
        r#"
        seed = 7
        temperature = 1.0
        top_k = 15
        top_p = 0.9
        max_tokens = 300
        reasoning_effort = "none"
        stop_sequences = []
        frequency_penalty = -0.25
        presence_penalty = 0.25
        extra_body = { adapter = "writer" }

        [jobs.judge]
        system_prompt = "Judge."
        message_template = "A draft"
        tools = []
        "#,
    );
    success(&dir, &["run-job", "write"]).await;
    success(&dir, &["run-job", "judge"]).await;
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    let writer = &requests[0];
    assert_eq!(writer["seed"], 7);
    assert_eq!(writer["temperature"], 1.0);
    assert_eq!(writer["top_k"], 15);
    assert_eq!(writer["top_p"], 0.9);
    assert_eq!(writer["max_tokens"], 300);
    assert_eq!(writer["reasoning_effort"], "none");
    assert_eq!(writer["stop"], json!([]));
    assert_eq!(writer["frequency_penalty"], -0.25);
    assert_eq!(writer["presence_penalty"], 0.25);
    assert_eq!(writer["user_setting"], true);
    assert_eq!(writer["adapter"], "writer");
    let judge = &requests[1];
    assert_eq!(judge["seed"], 42);
    assert_eq!(judge["temperature"], 0.8);
    assert_eq!(judge["top_k"], 20);
    assert_eq!(judge["top_p"], 0.92);
    assert_eq!(judge["max_tokens"], 2048);
    assert_eq!(judge["reasoning_effort"], "high");
    assert_eq!(judge["stop"], json!(["ORIGINAL"]));
    assert!(judge.get("adapter").is_none());
}

#[tokio::test]
async fn provider_flag_routes_the_job_and_its_sampling_for_just_one_run() {
    let server = MockServer::start(vec![Round::text("done"); 3]).await;
    let dir = fixture(
        &server,
        &format!(
            r#"
            provider = "local"
            seed = 7

            [providers.other]
            type = "openai-compatible"
            model = "backup"
            base_url = "{}"
            seed = 0
            max_tokens = 500
            "#,
            server.base_url()
        ),
    );
    success(&dir, &["run-job", "write"]).await;
    success(
        &dir,
        &[
            "run-job",
            "write",
            "--provider",
            "other",
            "--seed",
            "43",
            "--max-tokens",
            "77",
        ],
    )
    .await;
    success(&dir, &["run-job", "write"]).await;
    let requests = server.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[0]["model"], "gemma");
    assert_eq!(requests[0]["seed"], 7);
    assert_eq!(requests[0]["max_tokens"], 2048);
    assert_eq!(requests[1]["model"], "backup");
    assert_eq!(requests[1]["seed"], 43);
    assert_eq!(requests[1]["max_tokens"], 77);
    assert!(requests[1].get("user_setting").is_none());
    assert_eq!(requests[2], requests[0]);
}

#[tokio::test]
async fn flags_override_job_and_provider_defaults_for_jobs_and_chat() {
    let server = MockServer::start(vec![Round::text("ok"); 3]).await;
    let dir = fixture(&server, "seed = 7\ntop_k = 12\nmax_tokens = 1000");
    let path = dir.path().join("acton-ai.toml");
    let original = std::fs::read(&path).unwrap();
    let flags = [
        "--seed",
        "0",
        "--temperature",
        "0",
        "--top-p",
        "0.75",
        "--top-k",
        "10",
        "--max-tokens",
        "128",
        "--reasoning-effort",
        "none",
        "--frequency-penalty",
        "-1",
        "--presence-penalty",
        "0.5",
        "--stop-sequence",
        "A",
        "--stop-sequence",
        "B",
        "--extra-body",
        r#"{"custom":[null,42]}"#,
    ];
    for command in [&["run-job", "write"][..], &["chat", "-m", "hello"]] {
        success(&dir, &[command, &flags].concat()).await;
    }
    success(&dir, &["chat", "-m", "again"]).await;
    assert_eq!(std::fs::read(path).unwrap(), original);
    let requests = server.requests();
    assert_eq!(requests.len(), 3);
    for body in &requests[..2] {
        assert_eq!(body["seed"], 0);
        assert_eq!(body["temperature"], 0.0);
        assert_eq!(body["top_p"], 0.75);
        assert_eq!(body["top_k"], 10);
        assert_eq!(body["max_tokens"], 128);
        assert_eq!(body["reasoning_effort"], "none");
        assert_eq!(body["frequency_penalty"], -1.0);
        assert_eq!(body["presence_penalty"], 0.5);
        assert_eq!(body["stop"], json!(["A", "B"]));
        assert_eq!(body["custom"], json!([null, 42]));
        assert_eq!(body["user_setting"], true);
    }
    assert_eq!(requests[2]["seed"], 42);
    assert_eq!(requests[2]["max_tokens"], 2048);
    assert!(requests[2].get("custom").is_none());
}

#[tokio::test]
async fn per_attempt_seed_and_job_settings_apply_to_every_schema_repair() {
    let server = MockServer::start(vec![
        Round::tool_call("bad", STRUCTURED_OUTPUT_TOOL, json!({"score":9})),
        Round::tool_call("good", STRUCTURED_OUTPUT_TOOL, json!({"score":3})),
    ])
    .await;
    let dir = fixture(&server, "temperature = 1.0\nseed = 7\nmax_tokens = 1000");
    std::fs::write(
        dir.path().join("answer.json"),
        r#"{"type":"object","required":["score"],"properties":{"score":{"maximum":5}}}"#,
    )
    .unwrap();
    success(
        &dir,
        &[
            "run-job",
            "write",
            "--schema",
            "answer.json",
            "--seed",
            "43",
        ],
    )
    .await;
    assert_eq!(server.request_count(), 2);
    for body in server.requests() {
        assert_eq!(body["seed"], 43);
        assert_eq!(body["temperature"], 1.0);
        assert_eq!(body["max_tokens"], 1000);
        assert_eq!(body["top_p"], 0.92);
    }
}

#[tokio::test]
async fn unknown_provider_and_job_settings_name_the_table_and_key_before_dispatch() {
    let server = MockServer::start(vec![]).await;
    for (table, typo) in [("jobs.write", "sead"), ("providers.backup", "api_kye")] {
        let dir = fixture(&server, "");
        let path = dir.path().join("acton-ai.toml");
        let mut config = std::fs::read_to_string(&path).unwrap();
        if table == "providers.backup" {
            config.push_str("\n[providers.backup]\ntype = \"ollama\"\nmodel = \"base\"\n");
        }
        config.push_str(&format!("{typo} = \"private-value\"\n"));
        std::fs::write(&path, config).unwrap();
        let out = invoke(&dir, &["run-job", "write"]).await;
        assert!(!out.status.success());
        let error = String::from_utf8(out.stderr).unwrap();
        assert!(error.contains(table) && error.contains(typo), "{error}");
        assert!(!error.contains("private-value"), "{error}");
    }
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn overrides_follow_the_request_on_failover_without_carrying_provider_defaults() {
    let primary = MockServer::start(vec![Round::server_error()]).await;
    let backup = MockServer::start(vec![Round::text("done")]).await;
    let dir = tempfile::tempdir().unwrap();
    let config = format!(
        r#"
        [providers.primary]
        type = "openai-compatible"
        model = "first"
        base_url = "{}"
        failover = ["backup"]
        seed = 3
        top_k = 20
        max_tokens = 2048

        [providers.backup]
        type = "openai"
        model = "backup"
        base_url = "{}"
        seed = 99
        max_tokens = 512

        [jobs.write]
        provider = "primary"
        system_prompt = "Write."
        message_template = "A draft"
        tools = []
        top_k = 8
        max_tokens = 300
        "#,
        primary.base_url(),
        backup.base_url(),
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).unwrap();
    success(&dir, &["run-job", "write", "--seed", "43"]).await;
    let first = &primary.requests()[0];
    let fallback = &backup.requests()[0];
    for body in [first, fallback] {
        assert_eq!(body["seed"], 43);
        assert_eq!(body["max_tokens"], 300);
    }
    assert_eq!(first["top_k"], 8);
    assert!(fallback.get("top_k").is_none());
}

#[tokio::test]
async fn chat_settings_follow_the_conversation_across_turns_without_leaking() {
    let server = MockServer::start(vec![Round::text("ok"); 3]).await;
    let runtime = runtime_pointed_at(&server, "sampling-chat").await;
    let chat = runtime
        .conversation()
        .sampling(SamplingParams::new().with_seed(42))
        .extra_body(ExtraBody::try_from(json!({"adapter":"story"})).unwrap())
        .build()
        .await;
    chat.send("First").await.unwrap();
    runtime.prompt("Other").collect().await.unwrap();
    chat.send("Second").await.unwrap();
    runtime.shutdown().await.unwrap();
    let requests = server.requests();
    for request in [&requests[0], &requests[2]] {
        assert_eq!(request["seed"], 42);
        assert_eq!(request["adapter"], "story");
    }
    assert!(requests[1].get("seed").is_none());
    assert!(requests[1].get("adapter").is_none());
}

#[tokio::test]
async fn settings_changed_mid_chat_apply_from_the_next_message() {
    let server = MockServer::start(vec![Round::text("ok"); 3]).await;
    let runtime = runtime_pointed_at(&server, "sampling-changed").await;
    let chat = runtime
        .conversation()
        .sampling(SamplingParams::new().with_seed(42))
        .build()
        .await;
    chat.send("First").await.unwrap();
    // Sent, not waited for: the next message is behind it in the mailbox.
    chat.set_sampling(
        SamplingParams::new()
            .with_seed(42)
            .with_temperature(0.2)
            .with_reasoning_effort(ReasoningEffort::High),
    )
    .await;
    chat.send("Second").await.unwrap();
    chat.set_sampling(SamplingParams::new()).await;
    chat.send("Third").await.unwrap();
    runtime.shutdown().await.unwrap();

    let requests = server.requests();
    assert_eq!(requests[0]["seed"], 42);
    assert!(requests[0].get("temperature").is_none());
    assert_eq!(requests[1]["seed"], 42);
    assert_eq!(requests[1]["temperature"], 0.2);
    assert_eq!(requests[1]["reasoning_effort"], "high");
    for gone in ["seed", "temperature", "reasoning_effort"] {
        assert!(requests[2].get(gone).is_none(), "{gone} was taken back");
    }
}

#[tokio::test]
async fn invalid_flags_do_not_reach_the_provider() {
    let server = MockServer::start(vec![]).await;
    let dir = fixture(&server, "");
    for args in [
        ["--extra-body", r#"{"seed":43}"#],
        ["--seed", "-1"],
        ["--temperature", "NaN"],
        ["--top-p", "inf"],
        ["--reasoning-effort", "unknown"],
    ] {
        let out = invoke(&dir, &["run-job", "write", args[0], args[1]]).await;
        assert_eq!(out.status.code(), Some(2), "{args:?}: {out:?}");
    }
    assert_eq!(server.request_count(), 0);
}
