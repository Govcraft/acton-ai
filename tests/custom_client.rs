//! A client the application supplies, driven through the real runtime.
//!
//! Every test here registers an [`LLMClient`] with
//! [`ActonAIBuilder::provider_client`] and then uses the runtime exactly as
//! it would with a built-in provider. No HTTP server is involved: the client
//! is the scripted model. What is under test is everything between the
//! caller and the client — the prompt loop, the provider actor's queue,
//! retries, circuit and cancellation, failover, usage, and the run record.
//!
//! # Determinism
//!
//! Nothing sleeps. A scripted client answers at once, and the one client
//! that never answers is observed through a notification sent when its
//! future is dropped.

use acton_ai::prelude::*;
use serde_json::json;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;

// =============================================================================
// Harness
// =============================================================================

/// A model that answers from a script and remembers what it was asked.
#[derive(Debug, Default)]
struct ScriptedClient {
    script: Mutex<VecDeque<Result<LLMClientResponse, LLMError>>>,
    seen: Mutex<Vec<Seen>>,
    streamed: AtomicUsize,
}

/// What one request held, copied out because the request only borrows it.
#[derive(Debug, Clone)]
struct Seen {
    messages: Vec<Message>,
    tools: Vec<String>,
    temperature: Option<f64>,
}

impl ScriptedClient {
    fn new(script: impl IntoIterator<Item = Result<LLMClientResponse, LLMError>>) -> Arc<Self> {
        Arc::new(Self {
            script: Mutex::new(script.into_iter().collect()),
            ..Self::default()
        })
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

#[async_trait]
impl LLMClient for ScriptedClient {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        self.seen.lock().unwrap().push(Seen {
            messages: request.messages.to_vec(),
            tools: request
                .tools
                .unwrap_or_default()
                .iter()
                .map(|tool| tool.name.clone())
                .collect(),
            temperature: request.sampling.and_then(|sampling| sampling.temperature),
        });
        self.script
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Err(LLMError::invalid_request("the script ran out")))
    }

    fn provider_name(&self) -> &'static str {
        "scripted"
    }
}

/// A scripted client that counts calls to the streaming method and then
/// lets the default implementation do the work, to show which method the
/// provider chose.
#[derive(Debug)]
struct CountsStreaming(Arc<ScriptedClient>);

#[async_trait]
impl LLMClient for CountsStreaming {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        self.0.send_request(request).await
    }

    async fn send_streaming_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMEventStream, LLMError> {
        self.0.streamed.fetch_add(1, Ordering::SeqCst);
        Ok(self.send_request(request).await?.into_stream())
    }

    fn provider_name(&self) -> &'static str {
        "scripted"
    }
}

/// A client that streams `The salt` and never says that the reply is over.
#[derive(Debug)]
struct BreaksOff;

#[async_trait]
impl LLMClient for BreaksOff {
    async fn send_request(&self, _: ClientRequest<'_>) -> Result<LLMClientResponse, LLMError> {
        answer("not asked for")
    }

    async fn send_streaming_request(
        &self,
        _: ClientRequest<'_>,
    ) -> Result<LLMEventStream, LLMError> {
        let text = "The salt".to_string();
        let events = [Ok(LLMStreamEvent::Token { text })];
        Ok(Box::pin(futures::stream::iter(events)))
    }

    fn provider_name(&self) -> &'static str {
        "breaks-off"
    }
}

/// Whoever wrote the client, its answer is whole only when it says so.
#[tokio::test]
async fn a_stream_without_an_end_is_a_reply_that_was_cut_off() {
    let ai = runtime("custom-breaks-off", config(), Arc::new(BreaksOff)).await;
    let error = ai.prompt("go").collect().await.expect_err("it broke off");
    assert!(
        error.to_string().contains("the connection was lost"),
        "{error}"
    );
}

fn answer(text: &str) -> Result<LLMClientResponse, LLMError> {
    Ok(
        LLMClientResponse::new(text, StopReason::EndTurn).with_usage(Usage {
            input_tokens: 10,
            output_tokens: 5,
            ..Usage::default()
        }),
    )
}

fn calls(
    id: &str,
    name: &str,
    arguments: serde_json::Value,
) -> Result<LLMClientResponse, LLMError> {
    Ok(
        LLMClientResponse::new("", StopReason::ToolUse).with_tool_calls(vec![ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments,
        }]),
    )
}

/// A configuration with no circuit breaker, so a test about one failure is
/// not also a test about how many failures trip the circuit.
fn config() -> ProviderConfig {
    ProviderConfig::custom("scripted-model").without_circuit_breaker()
}

async fn runtime(app: &str, config: ProviderConfig, client: Arc<dyn LLMClient>) -> ActonAI {
    ActonAI::builder()
        .app_name(app)
        .provider_client("mine", config, client)
        .launch()
        .await
        .expect("a runtime with a supplied client must launch")
}

/// A 1x1 PNG is more than these tests need; the signature is enough for the
/// media type check.
fn png() -> Image {
    Image::from_bytes(
        "image/png",
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
    )
}

// =============================================================================
// A prompt through a supplied client
// =============================================================================

#[tokio::test]
async fn a_prompt_reaches_the_client_and_its_answer_comes_back() {
    let client = ScriptedClient::new([answer("hello from a custom client")]);
    let ai = runtime("custom-client-prompt", config(), client.clone()).await;

    let tokens = Arc::new(Mutex::new(String::new()));
    let heard = tokens.clone();
    let response = ai
        .prompt("say hello")
        .system("be brief")
        .temperature(0.25)
        .on_token(move |token| heard.lock().unwrap().push_str(token))
        .collect()
        .await
        .expect("the turn must complete");

    assert_eq!(response.text, "hello from a custom client");
    // The default streaming method turned the whole answer into events, so
    // token callbacks work for a client that only implements send_request.
    assert_eq!(*tokens.lock().unwrap(), "hello from a custom client");
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.usage.output_tokens, 5);

    let seen = client.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].messages.len(), 2);
    assert_eq!(seen[0].messages[0].role, MessageRole::System);
    assert_eq!(seen[0].messages[0].content, "be brief");
    assert_eq!(seen[0].messages[1].content, "say hello");
    assert_eq!(seen[0].temperature, Some(0.25));

    assert_eq!(ai.provider_model("mine").as_deref(), Some("scripted-model"));
    let usage = ai.usage().await.expect("usage must be readable");
    assert_eq!(usage.providers["mine"].usage.input_tokens, 10);
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn streaming_is_the_default_and_can_be_turned_off() {
    let streaming = ScriptedClient::new([answer("streamed")]);
    let ai = runtime(
        "custom-client-streaming",
        config(),
        Arc::new(CountsStreaming(streaming.clone())),
    )
    .await;
    assert_eq!(ai.prompt("go").collect().await.unwrap().text, "streamed");
    assert_eq!(streaming.streamed.load(Ordering::SeqCst), 1);
    ai.shutdown().await.unwrap();

    let whole = ScriptedClient::new([answer("whole")]);
    let ai = runtime(
        "custom-client-non-streaming",
        config().without_streaming(),
        Arc::new(CountsStreaming(whole.clone())),
    )
    .await;
    assert_eq!(ai.prompt("go").collect().await.unwrap().text, "whole");
    assert_eq!(
        whole.streamed.load(Ordering::SeqCst),
        0,
        "with streaming off the provider must call send_request"
    );
    assert_eq!(whole.seen().len(), 1);
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn an_image_reaches_the_client_as_a_part_of_the_user_message() {
    let client = ScriptedClient::new([answer("a red square"), answer("still red")]);
    let ai = runtime("custom-client-image", config(), client.clone()).await;

    let response = ai
        .prompt("what is this?")
        .image(png())
        .collect()
        .await
        .expect("the turn must complete");
    assert_eq!(response.text, "a red square");

    let seen = client.seen();
    let user = &seen[0].messages[0];
    assert_eq!(user.role, MessageRole::User);
    assert_eq!(user.text(), "what is this?");
    let images: Vec<&Image> = user.content.images().collect();
    assert_eq!(images, vec![&png()]);

    // A conversation keeps the image in its history, so the second request
    // carries it again.
    let conversation = ai.conversation().build().await;
    conversation
        .send(Content::from("and this?").image(png()))
        .await
        .expect("the turn must complete");
    let history = conversation.history();
    assert!(history[0].content.has_images());
    assert_eq!(history[1].content, "still red");
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_tool_call_from_the_client_runs_and_its_result_goes_back() {
    let client = ScriptedClient::new([
        calls("call-1", "echo", json!({"value": "ping"})),
        answer("the tool said ping"),
    ]);
    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();
    let ai = ActonAI::builder()
        .app_name("custom-client-tool")
        .provider_client("mine", config(), client.clone())
        .with_tool(
            ToolDefinition::new(
                "echo",
                "Echoes its argument back.",
                json!({
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                }),
            ),
            move |args| {
                let counter = counter.clone();
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    Ok(args)
                }
            },
        )
        .launch()
        .await
        .expect("the runtime must launch");

    let response = ai.prompt("echo ping").collect().await.unwrap();

    assert_eq!(response.text, "the tool said ping");
    assert_eq!(ran.load(Ordering::SeqCst), 1);
    let seen = client.seen();
    assert_eq!(seen.len(), 2);
    assert!(seen[0].tools.contains(&"echo".to_string()));
    let result = seen[1]
        .messages
        .last()
        .expect("the second request has messages");
    assert_eq!(result.role, MessageRole::Tool);
    assert_eq!(result.tool_call_id.as_deref(), Some("call-1"));
    assert!(result.text().contains("ping"), "{:?}", result.content);
    ai.shutdown().await.unwrap();
}

/// A tool that gives its argument back.
fn echo() -> ToolDefinition {
    ToolDefinition::new(
        "echo",
        "Echoes its argument back.",
        json!({
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        }),
    )
}

#[tokio::test]
async fn reasoning_a_client_returns_with_its_calls_goes_back_for_the_rest_of_the_turn() {
    let item = json!({"type": "reasoning", "encrypted_content": "only-the-provider-reads-this"});
    let reasoned = |id: &str| {
        calls(id, "echo", json!({"value": id})).map(|reply| {
            reply.with_reasoning_state(ReasoningState::new("mine", vec![item.clone()]))
        })
    };
    for streaming in [true, false] {
        let client = ScriptedClient::new([
            reasoned("call-1"),
            // A round whose calls came with no reasoning has none sent.
            calls("call-2", "echo", json!({"value": "again"})),
            answer("done"),
            answer("and again"),
        ]);
        let ai = ActonAI::builder()
            .app_name("custom-client-reasoning")
            .provider_client(
                "mine",
                if streaming {
                    config()
                } else {
                    config().without_streaming()
                },
                client.clone(),
            )
            .with_tool(echo(), |args| async move { Ok(args) })
            .launch()
            .await
            .expect("the runtime must launch");
        let conversation = ai.conversation().build().await;

        let recorder = ai.record_run().await;
        conversation
            .send_with("echo", TurnOptions::new().record(&recorder))
            .await
            .unwrap();
        // The record of the turn has the calls, and says how much reasoning
        // went back with them. Its items only the provider can read.
        let record = recorder.finish().await.expect("the recorder answers");
        let written = serde_json::to_string(&record).expect("a record is JSON");
        assert!(written.contains("call-1"), "{written}");
        assert!(
            !written.contains("only-the-provider-reads-this"),
            "{written}"
        );
        let sent_back: Vec<&ReasoningState> = record
            .rounds
            .iter()
            .flat_map(|round| &round.messages_added)
            .filter_map(|message| message.reasoning_state.as_ref())
            .collect();
        assert_eq!(sent_back.len(), 1, "{written}");
        assert_eq!(sent_back[0].provider, "mine");
        assert_eq!(sent_back[0].not_shown.map(|size| size.items), Some(1));

        let seen = client.seen();
        assert_eq!(seen.len(), 3, "streaming: {streaming}");
        // Every later request of the turn carries it, on the message whose
        // calls it led to and on no other.
        for request in &seen[1..] {
            let with: Vec<&Message> = request
                .messages
                .iter()
                .filter(|message| message.reasoning_state.is_some())
                .collect();
            assert_eq!(with.len(), 1, "streaming: {streaming}");
            assert_eq!(with[0].role, MessageRole::Assistant);
            assert!(with[0].tool_calls.is_some());
            let state = with[0].reasoning_state.as_ref().unwrap();
            assert_eq!(state.provider, "mine");
            assert_eq!(state.items, vec![item.clone()]);
        }

        // The next turn's history is without the reasoning: it is kept
        // for the turn it belongs to and stored nowhere.
        conversation.send("more").await.unwrap();
        let next = client.seen().pop().expect("a fourth request");
        assert_eq!(client.seen().len(), 4);
        assert!(next
            .messages
            .iter()
            .all(|message| message.reasoning_state.is_none()));
        ai.shutdown().await.unwrap();
    }
}

// =============================================================================
// What the provider actor does around the client
// =============================================================================

#[tokio::test]
async fn a_rate_limit_from_the_client_is_queued_and_retried() {
    let client = ScriptedClient::new([
        Err(LLMError::rate_limited(Duration::from_millis(1))),
        answer("after the wait"),
    ]);
    let ai = runtime("custom-client-rate-limit", config(), client.clone()).await;

    let response = ai
        .prompt("patience")
        .collect()
        .await
        .expect("a rate limit with a retry-after is retried, not surfaced");

    assert_eq!(response.text, "after the wait");
    let seen = client.seen();
    assert_eq!(seen.len(), 2, "the same request must have been sent twice");
    assert_eq!(seen[0].messages, seen[1].messages);
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_failing_client_fails_over_to_the_next_provider() {
    let primary = ScriptedClient::new([Err(LLMError::api_error(500, "the primary is down", None))]);
    let backup = ScriptedClient::new([answer("served by the backup")]);
    let ai = ActonAI::builder()
        .app_name("custom-client-failover")
        .provider_client(
            "primary",
            ProviderConfig::custom("primary-model").with_failover(["backup"]),
            primary.clone(),
        )
        .provider_client(
            "backup",
            ProviderConfig::custom("backup-model"),
            backup.clone(),
        )
        .default_provider("primary")
        .launch()
        .await
        .expect("the runtime must launch");
    let recorder = ai.record_run().await;

    let response = ai
        .prompt("anyone?")
        .record(&recorder)
        .collect()
        .await
        .expect("the backup must serve");

    assert_eq!(response.text, "served by the backup");
    assert_eq!(primary.seen().len(), 1);
    assert_eq!(backup.seen().len(), 1);

    // The run record names each provider by its configured name and model,
    // in the order they were tried.
    let record = recorder.finish().await.expect("the recorder answers");
    let tried: Vec<(&str, &str)> = record
        .rounds
        .iter()
        .map(|round| (round.provider.as_str(), round.model.as_str()))
        .collect();
    assert_eq!(
        tried,
        vec![("primary", "primary-model"), ("backup", "backup-model")]
    );
    assert!(record.rounds[0].error.is_some());
    assert_eq!(record.final_text(), "served by the backup");
    ai.shutdown().await.unwrap();
}

/// A client that never answers, and says when its future is dropped.
#[derive(Debug)]
struct NeverAnswers {
    started: Arc<Notify>,
    dropped: Arc<Notify>,
}

struct TellOnDrop(Arc<Notify>);

impl Drop for TellOnDrop {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

#[async_trait]
impl LLMClient for NeverAnswers {
    async fn send_request(
        &self,
        _request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let _told = TellOnDrop(self.dropped.clone());
        self.started.notify_one();
        std::future::pending().await
    }

    fn provider_name(&self) -> &'static str {
        "never"
    }
}

#[tokio::test]
async fn dropping_a_turn_drops_the_clients_future() {
    let started = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let ai = runtime(
        "custom-client-cancel",
        config(),
        Arc::new(NeverAnswers {
            started: started.clone(),
            dropped: dropped.clone(),
        }),
    )
    .await;

    tokio::select! {
        outcome = ai.prompt("wait forever").collect() => {
            panic!("the client never answers: {outcome:?}")
        }
        () = started.notified() => {}
    }

    // Nothing releases the client, so only the provider dropping its future
    // ends this.
    tokio::time::timeout(Duration::from_secs(5), dropped.notified())
        .await
        .expect("a dropped turn must drop the request the client was working on");

    // A cancelled request is not a failure of the provider.
    let health = ai.provider_handle().ask(CheckHealth).await.unwrap();
    assert_eq!(
        health,
        ProviderHealth::Closed {
            consecutive_failures: 0
        }
    );
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn shutting_down_drops_a_request_the_client_is_still_working_on() {
    let started = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let ai = runtime(
        "custom-client-shutdown",
        config(),
        Arc::new(NeverAnswers {
            started: started.clone(),
            dropped: dropped.clone(),
        }),
    )
    .await;

    ai.provider_handle().send(LLMRequest::simple("wait")).await;
    started.notified().await;
    tokio::time::timeout(Duration::from_secs(5), ai.shutdown())
        .await
        .expect("shutdown must not wait for a client that never answers")
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), dropped.notified())
        .await
        .expect("stopping the provider must drop the client's future");
}

// =============================================================================
// The run record
// =============================================================================

#[tokio::test]
async fn one_turn_of_a_conversation_is_recorded_under_the_id_its_caller_chose() {
    let client = ScriptedClient::new([answer("first"), answer("second")]);
    let ai = runtime("custom-client-conversation-record", config(), client).await;
    let conversation = ai.conversation().build().await;
    conversation
        .send("not recorded")
        .await
        .expect("the first turn completes");

    let recorder = ai.record_run().await;
    let turn = TurnId::new();
    let response = conversation
        .send_with(
            "recorded",
            TurnOptions::new().record(&recorder).turn_id(turn.clone()),
        )
        .await
        .expect("the second turn completes");
    assert_eq!(response.text, "second");

    // The record holds the one turn it was given, under the id the caller
    // chose, with the conversation that led up to it as it was sent.
    let record = recorder.finish().await.expect("the recorder answers");
    assert_eq!(record.rounds.len(), 1);
    assert_eq!(record.rounds[0].turn_id, turn.to_string());
    assert_eq!(record.final_text(), "second");
    let sent: Vec<String> = record
        .messages
        .iter()
        .map(|message| message.content.to_transcript().into_owned())
        .collect();
    assert!(sent.contains(&"not recorded".to_string()), "{sent:?}");
    assert!(sent.contains(&"recorded".to_string()), "{sent:?}");
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn the_run_record_keeps_the_image_that_was_sent() {
    let client = ScriptedClient::new([answer("a chart")]);
    let ai = runtime("custom-client-record", config(), client).await;
    let recorder = ai.record_run().await;

    ai.prompt("describe")
        .image(png())
        .record(&recorder)
        .collect()
        .await
        .expect("the turn must complete");

    let record = recorder.finish().await.expect("the recorder answers");
    assert_eq!(record.rounds.len(), 1);
    assert_eq!(record.rounds[0].provider, "mine");
    assert_eq!(record.rounds[0].model, "scripted-model");

    // The record survives a trip through JSON with the image intact, so a
    // run can be read back exactly as it was sent.
    let json = serde_json::to_string(&record).expect("a record serializes");
    let read: acton_ai::record::RunRecord = serde_json::from_str(&json).expect("and reads back");
    let sent = read.request_messages(0).expect("the first request exists");
    assert_eq!(sent[0].text(), "describe");
    assert_eq!(sent[0].content.images().collect::<Vec<_>>(), vec![&png()]);
    ai.shutdown().await.unwrap();
}

// =============================================================================
// Launch
// =============================================================================

#[tokio::test]
async fn a_fallback_model_with_a_supplied_client_is_refused_at_launch() {
    let error = ActonAI::builder()
        .app_name("custom-client-fallback")
        .provider_client(
            "mine",
            ProviderConfig::custom("big").with_fallback_model("small"),
            ScriptedClient::new([]),
        )
        .launch()
        .await
        .expect_err("the runtime cannot build a second client for the fallback model");

    let message = error.to_string();
    assert!(message.contains("mine"), "{message}");
    assert!(message.contains("small"), "{message}");
    assert!(message.contains("with_failover"), "{message}");
}

#[tokio::test]
async fn a_custom_configuration_without_a_client_is_refused_at_launch() {
    let error = ActonAI::builder()
        .app_name("custom-client-missing")
        .provider_named("mine", ProviderConfig::custom("model"))
        .launch()
        .await
        .expect_err("a custom configuration has no client the runtime could build");

    let message = error.to_string();
    assert!(message.contains("mine"), "{message}");
    assert!(message.contains("provider_client"), "{message}");
}

#[tokio::test]
async fn registering_a_name_again_replaces_the_supplied_client() {
    let client = ScriptedClient::new([answer("unused")]);
    let error = ActonAI::builder()
        .app_name("custom-client-replaced")
        .provider_client("mine", config(), client)
        .provider_named("mine", ProviderConfig::custom("model"))
        .launch()
        .await
        .expect_err("the second registration has no client, and must not inherit the first");
    assert!(error.to_string().contains("provider_client"), "{error}");
}

// =============================================================================
// Review findings, each reproduced before it was fixed
// =============================================================================

#[tokio::test]
async fn several_images_in_one_message_still_reach_the_model() {
    // On default settings three images are more than the context budget by
    // estimate. The question used to be dropped whole, and the model was
    // sent an empty conversation while the caller got `Ok`.
    let client = ScriptedClient::new([answer("three squares"), answer("again")]);
    let ai = runtime("custom-client-three-images", config(), client.clone()).await;

    let response = ai
        .prompt("compare these")
        .image(png())
        .image(png())
        .image(png())
        .collect()
        .await
        .expect("the turn must complete");
    assert_eq!(response.text, "three squares");

    let conversation = ai.conversation().build().await;
    conversation
        .send(
            Content::from("and in a conversation")
                .image(png())
                .image(png())
                .image(png()),
        )
        .await
        .expect("the turn must complete");

    for seen in client.seen() {
        let user = seen
            .messages
            .iter()
            .find(|message| message.role == MessageRole::User)
            .expect("the question must be in the request");
        assert_eq!(user.content.images().count(), 3);
    }
    ai.shutdown().await.unwrap();
}

/// A client whose first call panics.
#[derive(Debug)]
struct Panics;

#[async_trait]
impl LLMClient for Panics {
    async fn send_request(
        &self,
        _request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        panic!("the client has a bug")
    }

    fn provider_name(&self) -> &'static str {
        "panics"
    }
}

#[tokio::test]
async fn a_panic_in_the_client_fails_the_round_instead_of_hanging() {
    let ai = runtime("custom-client-panic", config(), Arc::new(Panics)).await;

    let outcome = tokio::time::timeout(Duration::from_secs(10), ai.prompt("go").collect())
        .await
        .expect("a panicking client must not leave the caller waiting");
    assert!(outcome.is_err(), "{outcome:?}");

    // The provider is still there and counted the failure.
    let health = ai.provider_handle().ask(CheckHealth).await.unwrap();
    assert_ne!(
        health,
        ProviderHealth::Closed {
            consecutive_failures: 0
        }
    );
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_panic_in_the_client_fails_over_like_any_other_failure() {
    let backup = ScriptedClient::new([answer("served by the backup")]);
    let ai = ActonAI::builder()
        .app_name("custom-client-panic-failover")
        .provider_client(
            "primary",
            ProviderConfig::custom("primary-model").with_failover(["backup"]),
            Arc::new(Panics),
        )
        .provider_client("backup", ProviderConfig::custom("backup-model"), backup)
        .default_provider("primary")
        .launch()
        .await
        .expect("the runtime must launch");

    let response = tokio::time::timeout(Duration::from_secs(10), ai.prompt("go").collect())
        .await
        .expect("no hang")
        .expect("the backup must serve");
    assert_eq!(response.text, "served by the backup");
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn the_configured_timeout_ends_a_client_that_never_answers() {
    let started = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let ai = runtime(
        "custom-client-timeout",
        config().with_timeout(Duration::from_millis(50)),
        Arc::new(NeverAnswers {
            started,
            dropped: dropped.clone(),
        }),
    )
    .await;

    let outcome = tokio::time::timeout(Duration::from_secs(10), ai.prompt("go").collect())
        .await
        .expect("the provider must enforce the timeout for a supplied client");
    assert!(outcome.is_err(), "{outcome:?}");
    tokio::time::timeout(Duration::from_secs(5), dropped.notified())
        .await
        .expect("a timed-out request's future is dropped");
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_turn_says_when_no_connection_was_made_and_it_sent_nothing() {
    let nobody = || Err(LLMError::connection_failed("nobody is there"));
    // With and without a request that the provider answered before.
    for (answers, none) in [
        (vec![nobody()], true),
        (
            vec![Err(LLMError::rate_limited(Duration::ZERO)), nobody()],
            false,
        ),
        (vec![Err(LLMError::network("lost"))], false),
    ] {
        let client = ScriptedClient::new(answers);
        let ai = runtime("custom-client-unreached", config(), client).await;
        let error = ai.prompt("go").collect().await.expect_err("no answer");
        assert_eq!(error.had_no_connection(), none, "{error:?}");
        ai.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn a_turn_says_when_the_provider_refused_it() {
    for (fails, refused) in [
        (LLMError::authentication_failed("no"), true),
        (LLMError::api_error(404, "no such model", None), true),
        (LLMError::api_error(500, "oops", None), false),
        (LLMError::connection_failed("nobody is there"), false),
    ] {
        let client = ScriptedClient::new([Err(fails)]);
        let ai = runtime("custom-client-refused", config(), client).await;
        let error = ai.prompt("go").collect().await.expect_err("no answer");
        assert_eq!(error.was_refused(), refused, "{error:?}");
        assert!(!(refused && error.had_no_connection()), "{error:?}");
        ai.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn a_chain_had_no_connection_when_nobody_in_it_was_reached() {
    let nobody = || Err(LLMError::connection_failed("nobody is there"));
    for (backup, none) in [(nobody(), true), (Err(LLMError::network("lost")), false)] {
        let ai = ActonAI::builder()
            .app_name("custom-client-unreached-chain")
            .provider_client(
                "primary",
                ProviderConfig::custom("primary-model").with_failover(["backup"]),
                ScriptedClient::new([nobody()]),
            )
            .provider_client(
                "backup",
                ProviderConfig::custom("backup-model"),
                ScriptedClient::new([backup]),
            )
            .default_provider("primary")
            .launch()
            .await
            .expect("the runtime must launch");
        let error = ai.prompt("go").collect().await.expect_err("no answer");
        assert_eq!(error.had_no_connection(), none, "{error:?}");
        ai.shutdown().await.unwrap();
    }
}

/// A client that falls silent after the first word of its answer.
#[derive(Debug)]
struct FallsSilent;

#[async_trait]
impl LLMClient for FallsSilent {
    async fn send_request(&self, _: ClientRequest<'_>) -> Result<LLMClientResponse, LLMError> {
        std::future::pending().await
    }

    async fn send_streaming_request(
        &self,
        _: ClientRequest<'_>,
    ) -> Result<LLMEventStream, LLMError> {
        use futures::StreamExt;
        let first = LLMStreamEvent::Token {
            text: "Well".to_string(),
        };
        let first = futures::stream::iter([Ok(first)]);
        Ok(Box::pin(first.chain(futures::stream::pending())))
    }

    fn provider_name(&self) -> &'static str {
        "falls-silent"
    }
}

#[tokio::test]
async fn an_answer_that_had_begun_when_the_time_ran_out_was_not_finished() {
    let config = || config().with_timeout(Duration::from_millis(50));
    let ai = runtime("custom-client-half", config(), Arc::new(FallsSilent)).await;
    let outcome = ai.prompt("go").collect().await;
    let error = outcome.expect_err("no whole answer").to_string();
    assert!(
        error.contains("did not finish its answer within"),
        "{error}"
    );
    ai.shutdown().await.unwrap();

    let whole = config().without_streaming();
    let ai = runtime("custom-client-none", whole, Arc::new(FallsSilent)).await;
    let outcome = ai.prompt("go").collect().await;
    let error = outcome.expect_err("no answer").to_string();
    assert!(error.contains("did not answer within"), "{error}");
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn an_image_that_cannot_be_sent_is_refused_with_its_reason_and_harms_nobody() {
    let client = ScriptedClient::new([answer("fine")]);
    // The default breaker, which five failures would open.
    let ai = runtime(
        "custom-client-bad-image",
        ProviderConfig::custom("scripted-model"),
        client.clone(),
    )
    .await;
    let bitmap = || Image::from_bytes("image/bmp", b"BM not really");

    for _ in 0..6 {
        let error = ai
            .prompt("what is this?")
            .image(bitmap())
            .collect()
            .await
            .expect_err("a bitmap cannot be sent");
        let message = error.to_string();
        assert!(message.contains("image/bmp"), "{message}");
        assert!(message.contains("image/png"), "{message}");
    }

    // Nothing was sent, the provider is healthy, and the next caller is
    // served.
    assert!(client.seen().is_empty());
    let health = ai.provider_handle().ask(CheckHealth).await.unwrap();
    assert_eq!(
        health,
        ProviderHealth::Closed {
            consecutive_failures: 0
        }
    );
    assert_eq!(ai.prompt("hello").collect().await.unwrap().text, "fine");
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_refused_image_does_not_stay_in_the_conversation() {
    let client = ScriptedClient::new([answer("hello")]);
    let ai = runtime("custom-client-bad-image-history", config(), client).await;
    let conversation = ai.conversation().build().await;

    let error = conversation
        .send(Content::from("look").image(Image::from_bytes("image/bmp", b"BM")))
        .await
        .expect_err("a bitmap cannot be sent");
    assert!(error.to_string().contains("image/bmp"), "{error}");
    assert!(conversation.history().is_empty());

    let response = conversation
        .send("hi")
        .await
        .expect("the conversation is not poisoned by the refused message");
    assert_eq!(response.text, "hello");
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn an_image_attached_before_the_history_is_set_is_not_lost() {
    let client = ScriptedClient::new([answer("seen")]);
    let ai = runtime("custom-client-image-then-history", config(), client.clone()).await;

    ai.prompt("")
        .image(png())
        .messages([
            Message::user("earlier"),
            Message::assistant("noted"),
            Message::user("what is this?"),
        ])
        .collect()
        .await
        .expect("the turn must complete");

    let seen = client.seen();
    let question = seen[0].messages.last().expect("the request has messages");
    assert_eq!(question.text(), "what is this?");
    assert_eq!(question.content.images().collect::<Vec<_>>(), vec![&png()]);
    ai.shutdown().await.unwrap();
}

// =============================================================================
// Tools that return images
// =============================================================================

#[tokio::test]
async fn an_image_a_tool_returns_reaches_the_client_as_an_image() {
    use acton_ai::tools::ToolOutput;

    let client = ScriptedClient::new([
        calls("call-1", "screenshot", json!({})),
        answer("a login page"),
    ]);
    let ai = ActonAI::builder()
        .app_name("custom-client-tool-image")
        .provider_client("mine", config(), client.clone())
        .with_tool(
            ToolDefinition::new(
                "screenshot",
                "Takes a screenshot.",
                json!({ "type": "object", "properties": {} }),
            ),
            |_args| async move { Ok(ToolOutput::text("the page").image(png()).into()) },
        )
        .launch()
        .await
        .expect("the runtime must launch");

    let response = ai.prompt("what is on screen?").collect().await.unwrap();
    assert_eq!(response.text, "a login page");

    let seen = client.seen();
    let result = seen[1]
        .messages
        .last()
        .expect("the second request has messages");
    assert_eq!(result.role, MessageRole::Tool);
    assert_eq!(result.tool_call_id.as_deref(), Some("call-1"));
    assert_eq!(result.text(), "the page");
    assert_eq!(result.content.images().collect::<Vec<_>>(), vec![&png()]);

    // The caller still sees the result the tool returned, as JSON.
    assert_eq!(response.tool_calls.len(), 1);
    ai.shutdown().await.unwrap();
}
