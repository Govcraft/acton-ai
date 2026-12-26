#![cfg(feature = "transport")]

//! What a reasoning effort makes of a request to Anthropic, and what comes
//! of the thinking in its replies.

use acton_llm::{
    build_client, ClientRequest, LLMClient, LLMError, LLMErrorKind, LLMStreamEvent, Message,
    ProviderConfig, ReasoningEffort, ReasoningState, SamplingParams, StopReason, ToolCall,
    ToolDefinition,
};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::{routing::post, Json, Router};
use futures::StreamExt;
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// A stand-in for Anthropic that thinks and calls a tool, in either
/// response mode, and hands over each request it gets.
struct Claude {
    base: String,
    bodies: mpsc::UnboundedReceiver<Value>,
}

fn thinking() -> Value {
    json!({"type": "thinking", "thinking": "Look first.", "signature": "c2lnbmVk"})
}

fn redacted() -> Value {
    json!({"type": "redacted_thinking", "data": "aGlkZGVu"})
}

fn blocks() -> Vec<Value> {
    vec![
        thinking(),
        redacted(),
        json!({"type": "tool_use", "id": "call_1", "name": "look", "input": {}}),
    ]
}

impl Claude {
    async fn start() -> Self {
        Self::answering(|_| Ok(blocks())).await
    }

    /// Replies with the blocks `answer` gives, or refuses with its words.
    async fn answering(
        answer: impl Fn(&Value) -> Result<Vec<Value>, &'static str> + Clone + Send + Sync + 'static,
    ) -> Self {
        let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", socket.local_addr().unwrap());
        let (tx, bodies) = mpsc::unbounded_channel();
        let handler = move |Json(body): Json<Value>| {
            let streams = body["stream"] == true;
            let answer = answer(&body);
            tx.send(body).unwrap();
            async move {
                match answer {
                    Err(message) => {
                        let error = json!({"type": "invalid_request_error", "message": message});
                        let body = Json(json!({"type": "error", "error": error}));
                        (StatusCode::BAD_REQUEST, body).into_response()
                    }
                    Ok(blocks) if streams => {
                        let events = as_events(&blocks);
                        ([("content-type", "text/event-stream")], events).into_response()
                    }
                    Ok(blocks) => Json(json!({
                        "id": "msg_1", "model": "claude", "stop_reason": "tool_use",
                        "content": blocks, "usage": {"input_tokens": 1, "output_tokens": 2}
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

    fn client(&self, model: &str) -> Arc<dyn LLMClient> {
        self.client_with_key(model, "key")
    }

    fn client_with_key(&self, model: &str, key: &str) -> Arc<dyn LLMClient> {
        let config = ProviderConfig::anthropic(key)
            .with_model(model)
            .with_base_url(&self.base);
        build_client(&config).unwrap()
    }

    fn received(&mut self) -> Value {
        self.bodies.try_recv().expect("a request arrived")
    }
}

/// What `model` is sent for `sampling`.
async fn sent(model: &str, sampling: SamplingParams) -> Result<Value, LLMError> {
    let mut claude = Claude::start().await;
    let messages = [Message::user("Hello")];
    claude
        .client(model)
        .send_request(ClientRequest::new(&messages).sampling(&sampling))
        .await?;
    Ok(claude.received())
}

fn effort(effort: ReasoningEffort) -> SamplingParams {
    SamplingParams::default().with_reasoning_effort(effort)
}

#[tokio::test]
async fn an_effort_goes_out_with_adaptive_thinking() -> Result<(), LLMError> {
    let body = sent("claude-opus-4-8", effort(ReasoningEffort::XHigh)).await?;
    assert_eq!(body["output_config"], json!({"effort": "xhigh"}));
    assert_eq!(body["thinking"]["type"], "adaptive");

    // The one model that has levels and no adaptive thinking.
    let body = sent("claude-opus-4-5", effort(ReasoningEffort::Low)).await?;
    assert_eq!(body["output_config"], json!({"effort": "low"}));
    assert_eq!(body.get("thinking"), None);

    let body = sent("claude-opus-4-8", effort(ReasoningEffort::None)).await?;
    assert_eq!(body["thinking"], json!({"type": "disabled"}));
    assert_eq!(body.get("output_config"), None);

    // With nothing set, the model's own default holds.
    let body = sent("claude-opus-4-8", SamplingParams::default()).await?;
    assert_eq!(body.get("thinking"), None);
    assert_eq!(body.get("output_config"), None);
    Ok(())
}

#[tokio::test]
async fn a_level_the_model_lacks_is_refused_before_it_is_sent() {
    for (model, level, takes) in [
        (
            "claude-sonnet-4-6",
            ReasoningEffort::XHigh,
            "none, low, medium, high or max",
        ),
        (
            "claude-opus-5-6",
            ReasoningEffort::None,
            "low, medium, high, xhigh or max",
        ),
        (
            "claude-haiku-4-5",
            ReasoningEffort::High,
            "takes no reasoning effort",
        ),
    ] {
        let mut claude = Claude::start().await;
        let messages = [Message::user("Hello")];
        let sampling = effort(level);
        let refused = claude
            .client(model)
            .send_request(ClientRequest::new(&messages).sampling(&sampling))
            .await
            .expect_err("refused");
        assert!(matches!(refused.kind, LLMErrorKind::InvalidConfig { .. }));
        let said = refused.to_string();
        assert!(said.contains(model) && said.contains(takes), "{said}");
        assert!(claude.bodies.try_recv().is_err(), "nothing was sent");
    }
}

#[tokio::test]
async fn fields_written_by_hand_are_kept_beside_an_effort() -> Result<(), LLMError> {
    let by_hand = json!({
        "thinking": {"type": "adaptive", "display": "omitted"},
        "output_config": {"format": {"type": "json_schema"}}
    });
    let sampling = effort(ReasoningEffort::Max).with_extra_body(by_hand)?;
    let body = sent("claude-opus-5-6", sampling).await?;
    assert_eq!(body["thinking"]["display"], "omitted");
    assert_eq!(
        body["output_config"],
        json!({"format": {"type": "json_schema"}, "effort": "max"})
    );
    Ok(())
}

fn look() -> ToolDefinition {
    ToolDefinition {
        name: "look".to_string(),
        description: "Looks.".to_string(),
        input_schema: json!({"type": "object"}),
        idempotent: false,
        parallel: false,
    }
}

/// `messages` with one more round: Claude's call and its result.
fn and_a_round(messages: &[Message], id: &str, state: ReasoningState) -> Vec<Message> {
    let call = ToolCall {
        id: id.to_string(),
        name: "look".to_string(),
        arguments: json!({}),
    };
    let mut messages = messages.to_vec();
    messages.push(
        Message::assistant("")
            .with_tool_calls(vec![call])
            .with_reasoning_state(state),
    );
    messages.push(Message::tool(id, "Nothing new."));
    messages
}

/// The kinds of block each assistant message of a request holds.
fn kinds(body: &Value) -> Vec<Vec<&str>> {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "assistant")
        .map(|message| {
            message["content"]
                .as_array()
                .unwrap()
                .iter()
                .map(|block| block["type"].as_str().unwrap())
                .collect()
        })
        .collect()
}

const WHOLE: [&str; 3] = ["thinking", "redacted_thinking", "tool_use"];
const CUT: [&str; 1] = ["tool_use"];

async fn state_of(client: &dyn LLMClient, messages: &[Message]) -> ReasoningState {
    let tools = [look()];
    client
        .send_request(ClientRequest::new(messages).tools(&tools))
        .await
        .expect("answered")
        .reasoning_state
        .expect("it thought")
}

#[tokio::test]
async fn both_response_modes_keep_the_blocks_as_they_came() {
    let claude = Claude::start().await;
    let client = claude.client("claude-opus-5-6");
    let messages = [Message::system("Be brief."), Message::user("What is new?")];
    let whole = state_of(&*client, &messages).await;
    assert_eq!(whole.items, [thinking(), redacted()]);
    assert_eq!(whole.text, "Look first.");

    let tools = [look()];
    let mut stream = client
        .send_streaming_request(ClientRequest::new(&messages).tools(&tools))
        .await
        .expect("streams");
    let mut streamed = None;
    let mut shown = String::new();
    while let Some(event) = stream.next().await {
        match event.expect("no error") {
            LLMStreamEvent::Reasoning { text } => shown.push_str(&text),
            LLMStreamEvent::ReasoningState { state } => streamed = Some(state),
            LLMStreamEvent::End { stop_reason, .. } => {
                assert_eq!(stop_reason, StopReason::ToolUse);
                assert!(streamed.is_some(), "it comes before the end");
            }
            _ => {}
        }
    }
    assert_eq!(shown, "Look first.");
    assert_eq!(streamed, Some(whole));
}

#[tokio::test]
async fn thinking_goes_back_with_its_call_until_what_came_before_it_changes() {
    let mut claude = Claude::start().await;
    let client = claude.client("claude-opus-5-6");
    let start = vec![Message::system("Be brief."), Message::user("What is new?")];
    let first = and_a_round(&start, "call_1", state_of(&*client, &start).await);
    let second = and_a_round(&first, "call_2", state_of(&*client, &first).await);
    let third = and_a_round(&second, "call_3", state_of(&*client, &second).await);

    // Unchanged, every round's thinking goes back as it came, first in its
    // message, and carries no cache mark.
    state_of(&*client, &third).await;
    for _ in 0..3 {
        claude.received();
    }
    let body = claude.received();
    assert_eq!(kinds(&body), [WHOLE, WHOLE, WHOLE]);
    assert_eq!(body["messages"][1]["content"][0], thinking());
    assert_eq!(body["messages"][1]["content"][1], redacted());

    // The first round's result is cut to fit the window. What Claude
    // thought before that still stands on what it read. What it thought
    // after does not, and an unbroken run is all the service takes.
    let mut cut = third.clone();
    cut[3].content = "(cut)".into();
    state_of(&*client, &cut).await;
    assert_eq!(kinds(&claude.received()), [CUT.as_slice(), &CUT, &CUT]);

    // A round added after the cut starts a new run, and only that is sent.
    let after = and_a_round(&cut, "call_4", state_of(&*client, &cut).await);
    claude.received();
    state_of(&*client, &after).await;
    assert_eq!(
        kinds(&claude.received()),
        [CUT.as_slice(), &CUT, &CUT, &WHOLE]
    );

    // Another system prompt, or another account.
    let mut told = third.clone();
    told[0] = Message::system("Be thorough.");
    state_of(&*client, &told).await;
    assert_eq!(kinds(&claude.received()), [CUT, CUT, CUT]);
    let elsewhere = claude.client_with_key("claude-opus-5-6", "another key");
    state_of(&*elsewhere, &third).await;
    assert_eq!(kinds(&claude.received()), [CUT, CUT, CUT]);
}

#[tokio::test]
async fn reasoning_from_another_provider_is_left_out() {
    let mut claude = Claude::start().await;
    let client = claude.client("claude-opus-5-6");
    let theirs = ReasoningState::new("chatgpt", vec![json!({"type": "reasoning"})]);
    let messages = and_a_round(&[Message::user("What is new?")], "call_1", theirs);
    state_of(&*client, &messages).await;
    assert_eq!(kinds(&claude.received()), [CUT]);
}

/// A reply that thinks again between two calls, with text before the first
/// and before the second.
fn interleaved() -> Vec<Value> {
    let call = |id: &str, path: &str| json!({"type": "tool_use", "id": id, "name": "look", "input": {"at": path}});
    let progress =
        json!({"type": "thinking", "thinking": "Now the other.", "signature": "bW9yZQ=="});
    vec![
        thinking(),
        json!({"type": "text", "text": "I'll look – "}),
        call("a", "one"),
        progress,
        json!({"type": "text", "text": "twice."}),
        call("b", "two"),
    ]
}

/// `blocks` as a stream sends them.
fn as_events(blocks: &[Value]) -> String {
    let mut events = vec![
        json!({"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1}}}),
    ];
    for (index, block) in blocks.iter().enumerate() {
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
                vec![json!({"type": "text_delta", "text": block["text"]})],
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
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                       "usage": {"output_tokens": 2}}),
    );
    events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect()
}

/// The message a runtime keeps of a reply, read in either response mode.
async fn reply_to(client: &dyn LLMClient, messages: &[Message], streams: bool) -> Message {
    let tools = [look()];
    let request = ClientRequest::new(messages).tools(&tools);
    let (mut text, mut calls, mut state) = (String::new(), Vec::new(), None);
    if streams {
        let mut stream = client.send_streaming_request(request).await.unwrap();
        while let Some(event) = stream.next().await {
            match event.unwrap() {
                LLMStreamEvent::Token { text: more } => text.push_str(&more),
                LLMStreamEvent::ToolCall { tool_call } => calls.push(tool_call),
                LLMStreamEvent::ReasoningState { state: kept } => state = Some(kept),
                _ => {}
            }
        }
    } else {
        let reply = client.send_request(request).await.unwrap();
        (text, calls, state) = (reply.content, reply.tool_calls, reply.reasoning_state);
    }
    Message::assistant(text)
        .with_tool_calls(calls)
        .with_reasoning_state(state.expect("it thought"))
}

#[tokio::test]
async fn thinking_between_two_calls_goes_back_where_it_stood() {
    for streams in [false, true] {
        let mut claude = Claude::answering(|_| Ok(interleaved())).await;
        let client = claude.client("claude-opus-5-6");
        let mut messages = vec![Message::user("What is new?")];
        let reply = reply_to(&*client, &messages, streams).await;
        assert_eq!(reply.content.to_text(), "I'll look – twice.");
        claude.received();
        messages.extend([
            reply,
            Message::tool("a", "Nothing."),
            Message::tool("b", "Nothing."),
        ]);
        state_of(&*client, &messages).await;
        let body = claude.received();
        assert_eq!(body["messages"][1]["content"], json!(interleaved()));

        // A call was taken out, so the place of what follows is lost.
        let mut fewer = messages.clone();
        fewer[1].tool_calls.as_mut().unwrap().pop();
        fewer.pop();
        state_of(&*client, &fewer).await;
        assert_eq!(kinds(&claude.received()), [["text", "tool_use"]]);

        // So is it when the text is another.
        let mut reworded = messages.clone();
        reworded[1].content = "(cut)".into();
        state_of(&*client, &reworded).await;
        assert_eq!(
            kinds(&claude.received()),
            [["text", "tool_use", "tool_use"]]
        );
    }
}

const BOUND: &str = "messages.1.content.0: Invalid `signature` in `thinking` block. The block is \
                     bound to a different conversation.";

fn thinks(body: &Value) -> bool {
    kinds(body).concat().contains(&"thinking")
}

#[tokio::test]
async fn refused_thinking_is_left_out_once_and_stays_out() {
    for streams in [false, true] {
        // The service will not have the first two rounds' thinking.
        let mut claude = Claude::answering(|body| {
            let first = &body["messages"][1]["content"][0]["type"];
            if first == "thinking" {
                Err(BOUND)
            } else {
                Ok(vec![thinking(), interleaved()[2].clone()])
            }
        })
        .await;
        let client = claude.client("claude-opus-5-6");
        let mut messages = vec![Message::user("What is new?")];
        messages.push(reply_to(&*client, &messages, streams).await);
        messages.push(Message::tool("a", "Nothing."));
        claude.received();

        let answered = reply_to(&*client, &messages, streams).await;
        let state = answered.reasoning_state.as_ref().unwrap();
        assert_eq!(state.earlier_refused(), Some(BOUND));
        assert!(thinks(&claude.received()));
        assert!(!thinks(&claude.received()), "sent again without");

        // What came after the refusal goes back, and nothing older, so the
        // service has nothing to refuse again.
        messages.extend([answered, Message::tool("a", "Nothing.")]);
        let next = reply_to(&*client, &messages, streams).await;
        assert_eq!(next.reasoning_state.unwrap().earlier_refused(), None);
        assert_eq!(
            kinds(&claude.received()),
            [vec!["tool_use"], vec!["thinking", "tool_use"]]
        );
        assert!(claude.bodies.try_recv().is_err());
    }
}

#[tokio::test]
async fn no_other_refusal_is_tried_again() {
    for refusal in [
        "max_tokens: 1 is too low",
        "thinking.type: `disabled` is not supported on this model",
        "messages.0.content.0: text content blocks must be non-empty",
    ] {
        let mut claude = Claude::answering(move |body| {
            if body["messages"].as_array().unwrap().len() > 1 {
                Err(refusal)
            } else {
                Ok(vec![thinking(), interleaved()[2].clone()])
            }
        })
        .await;
        let client = claude.client("claude-opus-5-6");
        let mut messages = vec![Message::user("What is new?")];
        messages.push(reply_to(&*client, &messages, false).await);
        messages.push(Message::tool("a", "Nothing."));
        claude.received();
        let refused = client
            .send_request(ClientRequest::new(&messages))
            .await
            .expect_err("refused");
        assert!(refused.to_string().contains(refusal));
        claude.received();
        assert!(claude.bodies.try_recv().is_err(), "sent once");
    }

    // Nor one of thinking when none was sent.
    let mut claude = Claude::answering(|_| Err(BOUND)).await;
    let messages = [Message::user("What is new?")];
    let client = claude.client("claude-opus-5-6");
    client
        .send_request(ClientRequest::new(&messages))
        .await
        .expect_err("refused");
    claude.received();
    assert!(claude.bodies.try_recv().is_err(), "sent once");
}
