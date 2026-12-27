//! A stand-in for Anthropic's Messages API.

use acton_llm::{build_client, LLMClient, ProviderConfig};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::{routing::post, Json, Router};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// The blocks of a reply, and why it ended.
pub struct Reply {
    stop_reason: &'static str,
    blocks: Vec<Value>,
}

/// Blocks on their own end with a tool call.
impl From<Vec<Value>> for Reply {
    fn from(blocks: Vec<Value>) -> Self {
        ("tool_use", blocks).into()
    }
}

impl From<(&'static str, Vec<Value>)> for Reply {
    fn from((stop_reason, blocks): (&'static str, Vec<Value>)) -> Self {
        Self {
            stop_reason,
            blocks,
        }
    }
}

/// A stand-in for Anthropic that answers in either response mode, and
/// hands over each request it gets.
pub struct Claude {
    /// Where it listens.
    pub base: String,
    /// The requests nobody has looked at yet.
    pub bodies: mpsc::UnboundedReceiver<Value>,
}

impl Claude {
    /// Replies with what `answer` gives, or refuses with its words.
    pub async fn answering<R: Into<Reply>>(
        answer: impl Fn(&Value) -> Result<R, &'static str> + Clone + Send + Sync + 'static,
    ) -> Self {
        let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", socket.local_addr().unwrap());
        let (tx, bodies) = mpsc::unbounded_channel();
        let handler = move |Json(body): Json<Value>| {
            let streams = body["stream"] == true;
            let answer = answer(&body).map(Into::into);
            tx.send(body).unwrap();
            async move {
                match answer {
                    Err(message) => {
                        let error = json!({"type": "invalid_request_error", "message": message});
                        let body = Json(json!({"type": "error", "error": error}));
                        (StatusCode::BAD_REQUEST, body).into_response()
                    }
                    Ok(reply) if streams => {
                        let events = as_events(&reply);
                        ([("content-type", "text/event-stream")], events).into_response()
                    }
                    Ok(reply) => Json(json!({
                        "id": "msg_1", "model": "claude", "stop_reason": reply.stop_reason,
                        "content": reply.blocks, "usage": {"input_tokens": 1, "output_tokens": 2}
                    }))
                    .into_response(),
                }
            }
        };
        let router = Router::new().route("/v1/messages", post(handler));
        tokio::spawn(async move {
            axum::serve(socket, router).await.unwrap();
        });
        Self { base, bodies }
    }

    pub fn client(&self, model: &str) -> Arc<dyn LLMClient> {
        self.client_with_key(model, "key")
    }

    pub fn client_with_key(&self, model: &str, key: &str) -> Arc<dyn LLMClient> {
        let config = ProviderConfig::anthropic(key)
            .with_model(model)
            .with_base_url(&self.base);
        build_client(&config).unwrap()
    }

    pub fn received(&mut self) -> Value {
        self.bodies.try_recv().expect("a request arrived")
    }
}

/// `reply` as a stream sends it.
fn as_events(reply: &Reply) -> String {
    let mut events = vec![
        json!({"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1}}}),
    ];
    for (index, block) in reply.blocks.iter().enumerate() {
        let (start, deltas) = match block["type"].as_str().unwrap() {
            "thinking" => (
                json!({"type": "thinking", "thinking": "", "signature": ""}),
                vec![
                    json!({"type": "thinking_delta", "thinking": block["thinking"]}),
                    json!({"type": "signature_delta", "signature": block["signature"]}),
                ],
            ),
            "redacted_thinking" => (block.clone(), Vec::new()),
            "text" => (
                json!({"type": "text", "text": ""}),
                in_two(block["text"].as_str().unwrap())
                    .map(|text| json!({"type": "text_delta", "text": text}))
                    .to_vec(),
            ),
            _ => {
                let mut start = block.clone();
                start["input"] = json!({});
                let input = block["input"].to_string();
                (
                    start,
                    vec![json!({"type": "input_json_delta", "partial_json": input})],
                )
            }
        };
        events.push(json!({"type": "content_block_start", "index": index, "content_block": start}));
        events.extend(
            deltas.into_iter().map(
                |delta| json!({"type": "content_block_delta", "index": index, "delta": delta}),
            ),
        );
        events.push(json!({"type": "content_block_stop", "index": index}));
    }
    events.push(
        json!({"type": "message_delta", "delta": {"stop_reason": reply.stop_reason},
                       "usage": {"output_tokens": 2}}),
    );
    events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect()
}

/// Text arrives in pieces.
fn in_two(text: &str) -> [String; 2] {
    let half = text.chars().count() / 2;
    [
        text.chars().take(half).collect(),
        text.chars().skip(half).collect(),
    ]
}
