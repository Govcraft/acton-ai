//! Reasoning effort from a configuration to the request, and a model's
//! thinking through a turn with a tool.

use acton_ai::prelude::*;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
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

/// What Claude thinks and says on the way to its call: it thinks again after
/// the text.
fn first_reply() -> Value {
    json!([
        {"type": "thinking", "thinking": "Look first.", "signature": "c2lnbmVk"},
        {"type": "text", "text": "I'll look.\n"},
        {"type": "thinking", "thinking": "At this.", "signature": "bW9yZQ=="},
        {"type": "tool_use", "id": "one", "name": "look", "input": {}}
    ])
}

/// Claude: thinks and calls `look`, then answers.
async fn claude() -> (Received, String) {
    async fn answer(State(received): State<Received>, Json(body): Json<Value>) -> Json<Value> {
        let answered = body["messages"].as_array().unwrap().len() > 1;
        received.lock().unwrap().push(body);
        let (stop, content) = if answered {
            ("end_turn", json!([{"type": "text", "text": "Nothing."}]))
        } else {
            ("tool_use", first_reply())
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
    assert!(answer.text.ends_with("Nothing."), "{}", answer.text);
    ai.shutdown().await.expect("shutdown");

    let sent = received.lock().unwrap().clone();
    assert_eq!(sent.len(), 2);
    for request in &sent {
        assert_eq!(request["output_config"], json!({"effort": "xhigh"}));
        assert_eq!(request["thinking"]["type"], "adaptive");
    }
    let mut back = sent[1]["messages"][1]["content"].clone();
    // The runtime's own name for the call, and its mark for the cache.
    back[3]["id"] = json!("one");
    back[3].as_object_mut().unwrap().remove("cache_control");
    assert_eq!(back, first_reply());
}

#[tokio::test]
async fn a_model_without_effort_starts_and_is_sent_none() {
    let (received, base) = claude().await;
    let provider = ProviderConfig::anthropic("key")
        .with_model("claude-haiku-4-5")
        .with_base_url(base)
        .without_streaming();
    let ai = launch("effort-none", with_effort(provider, ReasoningEffort::High))
        .launch()
        .await
        .expect("launches");
    let said = ai.launch_notices("one");
    assert!(
        said.iter()
            .any(|line| line.contains("claude-haiku-4-5 takes no reasoning effort")),
        "{said:?}"
    );
    let _ = ai.prompt("Hello").collect().await;
    let sent = received.lock().unwrap()[0].clone();
    assert_eq!(sent.get("output_config"), None);
    assert_eq!(sent.get("thinking"), None);

    // One that a prompt asks for is refused by name.
    let before = received.lock().unwrap().len();
    let refused = ai
        .prompt("Hello")
        .reasoning_effort(ReasoningEffort::Low)
        .collect()
        .await
        .expect_err("refused")
        .to_string();
    assert!(
        refused.contains("claude-haiku-4-5 takes no reasoning effort"),
        "{refused}"
    );
    assert_eq!(received.lock().unwrap().len(), before, "nothing was sent");
    ai.shutdown().await.expect("shutdown");
}

/// Claude, with its large model out of requests for now.
async fn limited_claude() -> (Received, String) {
    async fn answer(State(received): State<Received>, Json(body): Json<Value>) -> Response {
        let model = body["model"].clone();
        received.lock().unwrap().push(body);
        if model == "claude-opus-5-6" {
            return (StatusCode::TOO_MANY_REQUESTS, [("retry-after", "60")]).into_response();
        }
        Json(json!({
            "id": "msg_1", "model": model, "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "Hello."}],
            "usage": {"input_tokens": 5, "output_tokens": 5}
        }))
        .into_response()
    }
    let received = Received::default();
    let router = Router::new()
        .route("/v1/messages", post(answer))
        .with_state(received.clone());
    (received, serve(router).await)
}

#[tokio::test]
async fn a_fallback_model_gets_the_nearest_level_it_has() {
    for (fallback, gets, says) in [
        (
            "claude-opus-4-6",
            json!({"effort": "high"}),
            "sent with `high`",
        ),
        ("claude-haiku-4-5", Value::Null, "carry none"),
    ] {
        let (received, base) = limited_claude().await;
        let provider = ProviderConfig::anthropic("key")
            .with_model("claude-opus-5-6")
            .with_fallback_model(fallback)
            .with_base_url(base)
            .without_streaming();
        let ai = launch(
            "effort-fallback",
            with_effort(provider, ReasoningEffort::XHigh),
        )
        .launch()
        .await
        .expect("launches");
        let said = ai.launch_notices("one");
        assert!(
            said.iter()
                .any(|line| line.contains(fallback) && line.contains(says)),
            "{said:?}"
        );
        let answer = ai.prompt("Hello").collect().await.expect("answered");
        assert_eq!(answer.text, "Hello.");
        ai.shutdown().await.expect("shutdown");

        let sent = received.lock().unwrap().clone();
        assert_eq!(sent[0]["output_config"], json!({"effort": "xhigh"}));
        let last = sent.last().unwrap();
        assert_eq!(last["model"], fallback);
        assert_eq!(last["output_config"], gets);
    }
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
