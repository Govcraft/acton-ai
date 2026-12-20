//! Exercise provider, job and invocation overlays through real CLI requests.
mod mock_llm;

use acton_ai::llm::ExtraBody;
use mock_llm::{provider_toml, runtime_pointed_at, MockServer, Round};
use serde_json::json;
use std::process::{Output, Stdio};

async fn command(server: &MockServer, args: &[&str]) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let config = format!(
        r#"{}
        extra_body = {{ custom = true, lora = [{{ id = 0, scale = 0 }}] }}
        [jobs.write]
        system_prompt = "Write."
        message_template = "Here is a prompt."
        tools = []
        extra_body = {{ lora = [{{ id = 0, scale = 1 }}], custom_job = 9 }}

        [jobs.judge]
        system_prompt = "Review."
        message_template = "Here is a story."
        tools = []
        "#,
        provider_toml("local", server, "mock-model")
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).unwrap();
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        .args(["--config", "acton-ai.toml"])
        .args(args)
        .stdin(Stdio::null())
        .env_remove("ACTON_SESSION")
        .kill_on_drop(true)
        .output()
        .await
        .unwrap()
}

#[tokio::test]
async fn fields_from_more_specific_scopes_override_whole_values_for_that_run_only() {
    let server = MockServer::start(vec![Round::text("done"); 4]).await;
    let fields = r#"{"lora":[],"custom_job":{"a":[null,3.5,false]},"new_flag":true}"#;
    for args in [
        &["run-job", "write"][..],
        &["run-job", "write", "--extra-body", fields],
        &["run-job", "judge"],
        &["chat", "-m", "test", "--extra-body", fields],
    ] {
        let output = command(&server, args).await;
        assert!(output.status.success(), "{args:?}: {output:?}");
    }
    let requests = server.requests();
    assert_eq!(requests.len(), 4);
    for request in &requests {
        assert_eq!(request["custom"], true);
        assert!(request.get("extra_body").is_none());
    }
    assert_eq!(requests[0]["lora"], json!([{"id": 0, "scale": 1}]));
    assert_eq!(requests[0]["custom_job"], 9);
    for i in [1, 3] {
        assert_eq!(requests[i]["lora"], json!([]));
        assert_eq!(requests[i]["custom_job"], json!({"a":[null,3.5,false]}));
        assert_eq!(requests[i]["new_flag"], true);
    }
    assert_eq!(requests[2]["lora"], json!([{"id": 0, "scale": 0}]));
    assert!(requests[2].get("custom_job").is_none());
}

#[tokio::test]
async fn the_cli_rejects_invalid_extensions_before_sending_anything() {
    let server = MockServer::start(vec![]).await;
    for fields in [r#"{"tools":[]}"#, r#"{"messages":[]}"#, "[]", "{"] {
        let output = command(&server, &["run-job", "write", "--extra-body", fields]).await;
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        let diagnostic = String::from_utf8_lossy(&output.stderr);
        assert!(diagnostic.contains("invalid value"), "{diagnostic}");
    }
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn conversation_overrides_stay_on_its_actor_and_prompt_fields_preserve_sampling() {
    let server = MockServer::start(vec![Round::text("done"); 4]).await;
    let runtime = runtime_pointed_at(&server, "conversation-extra-body").await;
    let fields = ExtraBody::try_from(json!({"adapter": {"name": "writer"}})).unwrap();
    let writer = runtime
        .conversation()
        .extra_body(fields.clone())
        .build()
        .await;
    writer.send("draft").await.unwrap();
    runtime.prompt("judge").collect().await.unwrap();
    writer.send("revise").await.unwrap();
    runtime
        .prompt("finish")
        .temperature(0.25)
        .extra_body(fields)
        .collect()
        .await
        .unwrap();
    runtime.shutdown().await.unwrap();

    let requests = server.requests();
    assert_eq!(requests.len(), 4);
    for i in [0, 2, 3] {
        assert_eq!(requests[i]["adapter"], json!({"name": "writer"}));
        assert!(!requests[i]["messages"].to_string().contains("adapter"));
    }
    assert!(requests[1].get("adapter").is_none());
    assert_eq!(requests[3]["temperature"], 0.25);
}
