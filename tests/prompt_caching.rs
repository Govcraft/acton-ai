//! A real conversation with an Anthropic provider, read as Anthropic's cache
//! reads it: what a request marked must stand at the start of the next.
//!
//! Where the marks go is tested in `crates/acton-llm/tests/prompt_caching.rs`.
//! These tests are about the text between them, which the runtime builds, and
//! about what a cached token is counted as costing.

use acton_ai::prelude::*;
use axum::extract::State;
use axum::{routing::post, Json, Router};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

/// Answers each request with the next scripted reply and keeps what it was
/// sent.
#[derive(Clone)]
struct Claude {
    replies: Arc<Mutex<std::vec::IntoIter<Value>>>,
    received: Arc<Mutex<Vec<Value>>>,
}

async fn answer(State(claude): State<Claude>, Json(body): Json<Value>) -> Json<Value> {
    claude.received.lock().unwrap().push(body);
    let reply = claude.replies.lock().unwrap().next();
    Json(reply.expect("a reply was scripted for every request"))
}

impl Claude {
    async fn start(replies: Vec<Value>) -> (Self, String) {
        let claude = Self {
            replies: Arc::new(Mutex::new(replies.into_iter())),
            received: Arc::default(),
        };
        let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", socket.local_addr().unwrap());
        let router = Router::new()
            .route("/v1/messages", post(answer))
            .with_state(claude.clone());
        tokio::spawn(async move {
            axum::serve(socket, router).await.unwrap();
        });
        (claude, base)
    }

    fn received(&self) -> Vec<Value> {
        self.received.lock().unwrap().clone()
    }
}

fn reply(stop_reason: &str, content: Value) -> Value {
    json!({
        "id": "msg_1",
        "model": "claude",
        "stop_reason": stop_reason,
        "content": [content],
        "usage": {
            "input_tokens": 1_000_000,
            "output_tokens": 0,
            "cache_creation_input_tokens": 1_000_000,
            "cache_read_input_tokens": 1_000_000
        }
    })
}

fn call(id: &str) -> Value {
    reply(
        "tool_use",
        json!({"type": "tool_use", "id": id, "name": "look", "input": {}}),
    )
}

fn text(text: &str) -> Value {
    reply("end_turn", json!({"type": "text", "text": text}))
}

async fn launch(base: &str, name: &str, rates: ModelPricing) -> ActonAI {
    ActonAI::builder()
        .app_name(name)
        .provider_named(
            "claude",
            ProviderConfig::anthropic("key")
                .with_model("claude-opus-5-6")
                .with_base_url(base)
                .without_streaming(),
        )
        .pricing("claude", rates)
        .launch()
        .await
        .expect("launching the runtime must succeed")
}

/// The blocks of a request in the order the cache reads them, with the
/// marks taken out, and the positions that were marked.
fn blocks(request: &Value) -> (Vec<Value>, Vec<usize>) {
    let mut blocks = Vec::new();
    let mut marked = Vec::new();
    let mut add = |role: &str, block: &Value| {
        let mut block = block.clone();
        if let Some(fields) = block.as_object_mut() {
            if fields.remove("cache_control").is_some() {
                marked.push(blocks.len());
            }
        }
        blocks.push(json!([role, block]));
    };
    let mut add_all = |role: &str, content: &Value| match content {
        Value::String(text) => add(role, &json!({"type": "text", "text": text})),
        content => content
            .as_array()
            .into_iter()
            .flatten()
            .for_each(|block| add(role, block)),
    };
    add_all("tools", &request["tools"]);
    add_all("system", &request["system"]);
    for message in request["messages"].as_array().unwrap() {
        add_all(message["role"].as_str().unwrap(), &message["content"]);
    }
    (blocks, marked)
}

/// How many blocks of `next` the cache can serve, after `earlier` was sent:
/// up to the last mark of `earlier` that `next` still begins with.
fn served(earlier: &Value, next: &Value) -> usize {
    let (earlier, marked) = blocks(earlier);
    let (next, _) = blocks(next);
    marked
        .into_iter()
        .map(|at| at + 1)
        .filter(|end| next.get(..*end) == earlier.get(..*end))
        .max()
        .unwrap_or(0)
}

#[tokio::test]
async fn each_request_begins_with_what_the_one_before_it_marked() {
    let (claude, base) = Claude::start(vec![
        call("one"),
        call("two"),
        text("It says hello."),
        text("As I said."),
    ])
    .await;
    let rates = ModelPricing::from_dollars_per_mtok(4.0, 20.0);
    let ai = launch(&base, "prompt-cache-prefix", rates).await;
    let look = ToolDefinition {
        name: "look".to_string(),
        description: "Looks at the file.".to_string(),
        input_schema: json!({"type": "object", "properties": {}}),
        idempotent: false,
        parallel: false,
    };
    let conversation = ai
        .conversation()
        .system("Be brief.")
        .keep_tool_rounds(true)
        .with_tool(look, |_args| async { Ok(json!({"seen": "hello"})) })
        .expect("the name is free")
        .build()
        .await;

    conversation.send("What is in it?").await.expect("answered");
    conversation.send("Are you sure?").await.expect("answered");

    let sent = claude.received();
    assert_eq!(sent.len(), 4);
    // In a turn, a round is served everything the round before it sent.
    for round in [0, 1] {
        assert_eq!(
            served(&sent[round], &sent[round + 1]),
            blocks(&sent[round]).0.len(),
            "round {round}"
        );
    }
    // The next turn is served the tools, the system prompt and the first
    // question at least.
    assert!(served(&sent[2], &sent[3]) >= 3, "{:#}", sent[3]);
    ai.shutdown().await.expect("shutdown");
}

/// What one request with a million tokens of each kind of input costs.
async fn cost_of_one_request(name: &str, rates: ModelPricing) -> CostBreakdown {
    let (_claude, base) = Claude::start(vec![text("Hello.")]).await;
    let ai = launch(&base, name, rates).await;
    ai.prompt("Hello?").collect().await.expect("answered");
    ai.runtime()
        .broker()
        .ask(acton_reactive::prelude::FlushBroadcasts)
        .await
        .expect("the broker answers");
    let cost = ai.usage().await.expect("usage").cost.expect("priced");
    ai.shutdown().await.expect("shutdown");
    cost
}

#[tokio::test]
async fn a_cache_write_is_charged_above_input_when_no_rate_was_given() {
    let rates = ModelPricing::from_dollars_per_mtok(4.0, 20.0);
    let cost = cost_of_one_request("prompt-cache-rates", rates).await;

    assert_eq!(cost.input_microusd, 4_000_000);
    assert_eq!(cost.cache_creation_microusd, 5_000_000);
    assert_eq!(cost.cache_read_microusd, 400_000);
}

#[tokio::test]
async fn a_cache_rate_that_was_given_is_the_one_charged() {
    let rates = ModelPricing::from_dollars_per_mtok(4.0, 20.0)
        .with_cache_read_per_mtok(0.2)
        .with_cache_creation_per_mtok(8.0);
    let cost = cost_of_one_request("prompt-cache-own-rates", rates).await;

    assert_eq!(cost.cache_creation_microusd, 8_000_000);
    assert_eq!(cost.cache_read_microusd, 200_000);
}
