//! Verify that named TOML providers send their sampling settings to the model.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{runtime_pointed_at, MockServer, Round};

#[tokio::test]
async fn provider_reasoning_effort_is_scoped_to_the_selected_provider_and_overridable() {
    let server = MockServer::start(vec![Round::text("ok"); 4]).await;
    let config = acton_ai::config::from_str(&format!(
        r#"
        default_provider = "judge"

        [providers.judge]
        type = "openai-compatible"
        base_url = "{url}"
        model = "mock-model"
        reasoning_effort = "high"

        [providers.writer]
        type = "openai-compatible"
        base_url = "{url}"
        model = "mock-model"
        "#,
        url = server.base_url()
    ))
    .expect("provider configuration must parse");
    let ai = ActonAI::builder()
        .app_name("provider-reasoning-effort")
        .apply_config(config)
        .expect("the providers must be valid")
        .launch()
        .await
        .expect("the runtime must launch");

    ai.prompt("score").collect().await.unwrap();
    ai.prompt("score quickly")
        .reasoning_effort(ReasoningEffort::None)
        .collect()
        .await
        .unwrap();
    ai.prompt("revise")
        .provider("writer")
        .collect()
        .await
        .unwrap();
    ai.shutdown().await.unwrap();

    // The same request configured through the Rust API must match the TOML request.
    let api = runtime_pointed_at(&server, "programmatic-reasoning-effort").await;
    api.prompt("score")
        .reasoning_effort(ReasoningEffort::High)
        .collect()
        .await
        .unwrap();
    api.shutdown().await.unwrap();

    assert_eq!(server.request_count(), 4);
    let requests = server.requests();
    assert_eq!(requests[0]["reasoning_effort"], "high");
    assert_eq!(requests[1]["reasoning_effort"], "none");
    assert!(requests[2].get("reasoning_effort").is_none());
    assert_eq!(requests[0], requests[3]);
}

#[tokio::test]
async fn extra_body_keeps_provider_defaults_local_during_failover() {
    let primary = MockServer::start(vec![Round::server_error()]).await;
    let backup = MockServer::start(vec![Round::text("ok")]).await;
    let config = acton_ai::config::from_str(&format!(
        r#"
        default_provider = "writer"

        [providers.writer]
        type = "openai-compatible"
        base_url = "{}"
        model = "gemma"
        failover = ["backup"]
        extra_body = {{ lora = [{{ id = 0, scale = 1 }}], priority = 1 }}

        [providers.backup]
        type = "openai-compatible"
        base_url = "{}"
        model = "base"
        extra_body = {{ keep_alive = "1m", priority = 2 }}
        "#,
        primary.base_url(),
        backup.base_url()
    ))
    .unwrap();
    let ai = ActonAI::builder()
        .app_name("provider-extra-body")
        .apply_config(config)
        .unwrap()
        .launch()
        .await
        .unwrap();

    let params = SamplingParams::new()
        .with_extra_body(serde_json::json!({"priority": 3}))
        .unwrap();
    let response = ai.prompt("draft").sampling(params).collect().await.unwrap();
    ai.shutdown().await.unwrap();
    assert_eq!(response.text, "ok");
    let sent = &primary.requests()[0];
    let retried = &backup.requests()[0];
    assert_eq!(sent["priority"], 3);
    assert_eq!(retried["priority"], 3);
    assert_eq!(sent["lora"][0]["scale"], 1);
    assert!(sent.get("keep_alive").is_none());
    assert_eq!(retried["keep_alive"], "1m");
    assert!(retried.get("lora").is_none());
}
