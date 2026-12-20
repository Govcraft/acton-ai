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
