//! `extract` with a Claude model that refuses a forced tool call: the answer
//! is asked for as the reply, and a reply that did not fit is asked for
//! again.

use acton_ai::prelude::*;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Eq)]
struct Count {
    /// How many there are.
    total: u32,
    note: Option<String>,
}

/// Why a reply ended, and its text.
type Said = (&'static str, &'static str);

/// Claude with the replies it still has to give, and the requests it got.
#[derive(Clone, Default)]
struct Claude {
    replies: Arc<Mutex<VecDeque<Said>>>,
    received: Arc<Mutex<Vec<Value>>>,
}

impl Claude {
    async fn start(replies: &[Said]) -> (Self, String) {
        let claude = Self {
            replies: Arc::new(Mutex::new(replies.iter().copied().collect())),
            ..Self::default()
        };
        let router = Router::new()
            .route("/v1/messages", post(answer))
            .with_state(claude.clone());
        let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", socket.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(socket, router).await.unwrap();
        });
        (claude, base)
    }

    fn received(&self) -> Vec<Value> {
        self.received.lock().unwrap().clone()
    }
}

async fn answer(State(claude): State<Claude>, Json(body): Json<Value>) -> Response {
    let (stop, text) = claude.replies.lock().unwrap().pop_front().unwrap();
    let streams = body["stream"] == true;
    claude.received.lock().unwrap().push(body);
    let usage = json!({"input_tokens": 5, "output_tokens": 7});
    if !streams {
        return Json(json!({
            "id": "m", "model": "claude", "stop_reason": stop, "usage": usage,
            "content": [{"type": "text", "text": text}]
        }))
        .into_response();
    }
    let events: String = [
        json!({"type": "message_start", "message": {"id": "m", "usage": usage}}),
        json!({"type": "content_block_start", "index": 0,
               "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0,
               "delta": {"type": "text_delta", "text": text}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": stop}, "usage": usage}),
        json!({"type": "message_stop"}),
    ]
    .iter()
    .map(|event| format!("data: {event}\n\n"))
    .collect();
    ([("content-type", "text/event-stream")], events).into_response()
}

async fn launch(name: &str, base: String, streams: bool) -> ActonAI {
    let provider = ProviderConfig::anthropic("key")
        .with_model("claude-opus-5-6")
        .with_base_url(base);
    let provider = if streams {
        provider
    } else {
        provider.without_streaming()
    };
    ActonAI::builder()
        .app_name(name)
        .provider(provider)
        .launch()
        .await
        .expect("launches")
}

#[tokio::test]
async fn an_answer_that_fails_its_check_is_corrected_in_the_same_form() {
    for streams in [false, true] {
        let (claude, base) = Claude::start(&[
            ("end_turn", r#"{"total": -1, "note": null}"#),
            ("end_turn", r#"{"total": 3, "note": null}"#),
        ])
        .await;
        let ai = launch("claude-extract", base, streams).await;
        let count = ai.prompt("Count them.").extract::<Count>().await.unwrap();
        assert_eq!((count.total, count.note), (3, None));

        let received = claude.received();
        for request in &received {
            assert_eq!(request["tool_choice"], json!({"type": "none"}));
            let format = &request["output_config"]["format"];
            assert_eq!(format["type"], "json_schema");
            assert_eq!(format["schema"]["additionalProperties"], json!(false));
            assert_eq!(
                format["schema"]["properties"]["note"]["anyOf"],
                json!([{"type": "string"}, {"type": "null"}])
            );
        }
        // The rejected answer went back as a call, with what was wrong.
        let messages = &received[1]["messages"];
        let call = &messages[1]["content"][0];
        assert_eq!(call["name"], STRUCTURED_OUTPUT_TOOL);
        assert_eq!(call["input"]["total"], -1);
        let result = &messages[2]["content"][0];
        assert_eq!(result["tool_use_id"], call["id"]);
        assert!(result["content"].as_str().unwrap().contains("total"));
        ai.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn a_reply_that_failed_its_schema_is_asked_for_again() {
    for streams in [false, true] {
        let (claude, base) = Claude::start(&[
            // Whole and valid, and still not to be used.
            ("schema_enforcement_failed", r#"{"total": 1, "note": null}"#),
            ("end_turn", r#"{"total": 3, "note": null}"#),
        ])
        .await;
        let ai = launch("claude-schema-retry", base, streams).await;
        let count = ai.prompt("Count them.").extract::<Count>().await.unwrap();
        assert_eq!(count.total, 3);
        // The same request, with nothing of the discarded reply in it.
        let received = claude.received();
        assert_eq!(received.len(), 2);
        assert_eq!(received[0], received[1]);
        ai.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn a_schema_that_is_never_met_ends_the_turn_and_says_why() {
    let failed = ("schema_enforcement_failed", "");
    let (claude, base) = Claude::start(&[failed; 3]).await;
    let ai = launch("claude-schema-failed", base, true).await;
    let error = ai
        .prompt("Count them.")
        .extract::<Count>()
        .await
        .expect_err("there is no answer");
    assert!(
        error
            .to_string()
            .contains("could not make its reply fit the schema"),
        "{error}"
    );
    assert_eq!(claude.received().len(), 3);
    ai.shutdown().await.unwrap();
}
