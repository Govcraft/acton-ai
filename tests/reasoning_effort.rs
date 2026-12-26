//! Reasoning effort from a configuration to the request, and a model's
//! thinking through a turn with a tool.

use acton_ai::prelude::*;
use axum::extract::State;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

type Received = Arc<Mutex<Vec<Value>>>;

async fn serve(router: Router) -> String {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", socket.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(socket, router).await.unwrap();
    });
    base
}

/// Claude: thinks and calls `look`, then answers.
async fn claude() -> (Received, String) {
    async fn answer(State(received): State<Received>, Json(body): Json<Value>) -> Json<Value> {
        let answered = body["messages"].as_array().unwrap().len() > 1;
        received.lock().unwrap().push(body);
        let (stop, content) = if answered {
            ("end_turn", json!([{"type": "text", "text": "Nothing."}]))
        } else {
            (
                "tool_use",
                json!([
                    {"type": "thinking", "thinking": "Look first.", "signature": "c2lnbmVk"},
                    {"type": "tool_use", "id": "one", "name": "look", "input": {}}
                ]),
            )
        };
        Json(json!({
            "id": "msg_1", "model": "claude", "stop_reason": stop, "content": content,
            "usage": {"input_tokens": 5, "output_tokens": 5}
        }))
    }
    let received = Received::default();
    let router = Router::new()
        .route("/v1/messages", post(answer))
        .with_state(received.clone());
    (received, serve(router).await)
}

fn launch(name: &str, provider: ProviderConfig) -> ActonAIBuilder {
    ActonAI::builder()
        .app_name(name)
        .provider_named("one", provider)
}

fn with_effort(provider: ProviderConfig, effort: ReasoningEffort) -> ProviderConfig {
    provider.with_sampling(SamplingParams::default().with_reasoning_effort(effort))
}

#[tokio::test]
async fn a_turn_sends_the_effort_and_gives_claude_its_thinking_back() {
    let (received, base) = claude().await;
    let provider = ProviderConfig::anthropic("key")
        .with_model("claude-opus-5-6")
        .with_base_url(base)
        .without_streaming();
    let ai = launch("effort-turn", with_effort(provider, ReasoningEffort::XHigh))
        .launch()
        .await
        .expect("launches");
    let look = ToolDefinition {
        name: "look".to_string(),
        description: "Looks.".to_string(),
        input_schema: json!({"type": "object", "properties": {}}),
        idempotent: false,
        parallel: false,
    };
    let answer = ai
        .prompt("What is new?")
        .with_tool(look, |_args| async { Ok(json!({"seen": "nothing"})) })
        .collect()
        .await
        .expect("answered");
    assert_eq!(answer.text, "Nothing.");
    ai.shutdown().await.expect("shutdown");

    let sent = received.lock().unwrap().clone();
    assert_eq!(sent.len(), 2);
    for request in &sent {
        assert_eq!(request["output_config"], json!({"effort": "xhigh"}));
        assert_eq!(request["thinking"]["type"], "adaptive");
    }
    assert_eq!(
        sent[1]["messages"][1]["content"][0],
        json!({"type": "thinking", "thinking": "Look first.", "signature": "c2lnbmVk"})
    );
}

#[tokio::test]
async fn a_provider_with_a_level_its_model_lacks_does_not_start() {
    let provider = ProviderConfig::anthropic("key").with_model("claude-sonnet-4-6");
    let refused = launch(
        "effort-refused",
        with_effort(provider, ReasoningEffort::XHigh),
    )
    .launch()
    .await
    .expect_err("refused")
    .to_string();
    assert!(
        refused.contains("providers.one.reasoning_effort"),
        "{refused}"
    );
    assert!(
        refused
            .contains("claude-sonnet-4-6 has no `xhigh`. It takes none, low, medium, high or max"),
        "{refused}"
    );
}

/// An Ollama whose model thinks at two levels.
async fn ollama() -> (Received, String) {
    async fn chat(State(received): State<Received>, Json(body): Json<Value>) -> Json<Value> {
        received.lock().unwrap().push(body);
        Json(json!({
            "model": "thinker", "done": true, "done_reason": "stop",
            "message": {"role": "assistant", "content": "Hello."},
            "prompt_eval_count": 1, "eval_count": 1
        }))
    }
    let received = Received::default();
    let router = Router::new()
        .route(
            "/api/version",
            get(|| async { Json(json!({"version": "1.0.0"})) }),
        )
        .route(
            "/api/show",
            post(|| async {
                Json(json!({
                    "parameters": "num_ctx 16384",
                    "thinking": {"values": ["low", "high"], "default": "low"}
                }))
            }),
        )
        .route("/api/chat", post(chat))
        .with_state(received.clone());
    (received, serve(router).await)
}

#[tokio::test]
async fn ollamas_own_levels_are_offered_and_held_to() {
    let (received, base) = ollama().await;
    let provider = || {
        ProviderConfig::ollama("thinker")
            .with_base_url(&base)
            .without_streaming()
    };

    let refused = launch(
        "effort-ollama-refused",
        with_effort(provider(), ReasoningEffort::Max),
    )
    .launch()
    .await
    .expect_err("refused")
    .to_string();
    assert!(refused.contains("It takes low or high"), "{refused}");

    let ai = launch("effort-ollama", provider())
        .launch()
        .await
        .expect("launches");
    let info = ai.provider_info("one").expect("configured");
    assert_eq!(
        info.reasoning_efforts,
        [ReasoningEffort::Low, ReasoningEffort::High]
    );
    // One prompt can ask for a level too, and is told what there is.
    let refused = ai
        .prompt("Hello")
        .reasoning_effort(ReasoningEffort::Medium)
        .collect()
        .await
        .expect_err("refused")
        .to_string();
    assert!(refused.contains("It takes low or high"), "{refused}");
    assert!(received.lock().unwrap().is_empty(), "nothing was sent");

    ai.prompt("Hello")
        .reasoning_effort(ReasoningEffort::High)
        .collect()
        .await
        .expect("answered");
    assert_eq!(received.lock().unwrap()[0]["think"], "high");
    ai.shutdown().await.expect("shutdown");
}
