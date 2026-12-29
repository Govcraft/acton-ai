---
title: Custom Model Clients
---

Acton AI ships clients for Anthropic and for OpenAI-compatible endpoints. To reach a model any other way, implement the `LLMClient` trait and register it as a provider. The runtime then treats it like a built-in one: prompts, conversations, tools, structured output, failover, rate limits, retries, budgets, usage, telemetry and the run record all work.

Typical reasons to write one are a vendor with its own protocol, an in-house gateway, a model running inside your process, and a scripted model for tests and evals.

## Write the client

A client has one required method. It receives the request and returns the whole answer.

```rust
use acton_ai::prelude::*;

#[derive(Debug)]
struct MyClient;

#[async_trait]
impl LLMClient for MyClient {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        // Turn `request` into a call to your model, then map the reply.
        let text = call_my_model(request.messages).await?;
        Ok(LLMClientResponse::new(text, StopReason::EndTurn))
    }

    fn provider_name(&self) -> &'static str {
        "my-vendor"
    }
}
```

`async_trait` is re-exported in the prelude, so you do not need the `async-trait` crate. The trait requires `Debug`, `Send` and `Sync`.

### What a request holds

| Field | Type | Meaning |
|---|---|---|
| `messages` | `&[Message]` | The conversation so far, system message first when there is one |
| `tools` | `Option<&[ToolDefinition]>` | The tools the model may call |
| `sampling` | `Option<&SamplingParams>` | Temperature, top-p, stop sequences and the rest |
| `tool_choice` | `Option<&ToolChoice>` | A tool the model is required to call, when one is |

`ClientRequest` may gain fields in later versions. Read the fields you need and your client keeps compiling.

Each message's `content` is a list of parts. Call `message.text()` for the text, and `message.content.images()` for the images. Use `message.content.parts()` when the order of text and images matters to your model.

### What to return

Build the answer with `LLMClientResponse::new(text, stop_reason)` and add to it:

```rust
LLMClientResponse::new("", StopReason::ToolUse)
    .with_tool_calls(vec![ToolCall {
        id: "call-1".to_string(),
        name: "search".to_string(),
        arguments: serde_json::json!({ "query": "rust actors" }),
    }])
    .with_usage(Usage { input_tokens: 420, output_tokens: 36, ..Usage::default() })
```

- Return `StopReason::ToolUse` with the tool calls when the model wants tools run. The runtime runs them and sends you the next request with their results as `tool` messages.
- Report `Usage` when you know it. Budgets, cost and the run record are computed from what the client reports. A client that reports no usage spends nothing as far as the runtime can tell, so a budget never stops it.
- Use `with_reasoning` for reasoning text the model shares.
- Use `with_reasoning_state` when the model's server wants the reasoning back. You find the same `ReasoningState` on the assistant message in later requests of the turn, or of the whole chat after `kept_for_the_chat()`. Put what a person can read in `with_text`, since a run record shows that and only counts the items. Check `provider` before you send a state back: it can come from another model, or be missing in a chat that was opened again.

### Errors

Return the same `LLMError` values the built-in clients do, and the runtime responds the same way.

| Return | The runtime |
|---|---|
| `LLMError::rate_limited(retry_after)` | queues the request and sends it again after the wait |
| A request that is refused, such as `LLMError::invalid_request(..)`, `LLMError::authentication_failed(..)` or `LLMError::api_error(404, message, None)` | fails the round. It does not count toward the circuit breaker, because the next request can be served. With a failover chain, the next provider is tried. Without one, the turn fails. |
| Any other error, such as `LLMError::network(..)` or `LLMError::api_error(503, message, None)` | fails the round and counts a failure toward the circuit breaker: `is_the_providers_failure()` tells the two apart. With a failover chain, the next provider is tried. Without one, the turn fails. |

### Streaming

`send_streaming_request` has a default that calls `send_request` and delivers the whole answer as one piece, so token callbacks fire once. Override it when your model can stream. Return a stream of `LLMStreamEvent`: `Start`, then `Token` and `ToolCall` events, then `End` with the stop reason and usage. `End` is required: a stream that stops without it is a reply that was cut off, so the turn asks again and then fails, as when a connection is lost.

## Register it

```rust
use std::sync::Arc;

let runtime = ActonAI::builder()
    .app_name("my-app")
    .provider_client("mine", ProviderConfig::custom("my-model-1"), Arc::new(MyClient))
    .launch()
    .await?;

let response = runtime.prompt("Hello").collect().await?;
```

`ProviderConfig::custom(model)` names the model that usage reports, price tables and run records show. The settings that govern what happens around a request apply to your client:

```rust
let config = ProviderConfig::custom("my-model-1")
    .with_rate_limit(RateLimitConfig::new(60, 0))
    .with_timeout(Duration::from_secs(120))
    .with_failover(["claude"])
    .without_streaming();
```

| Setting | With a supplied client |
|---|---|
| `rate_limit`, `retry`, `circuit_breaker`, `failover`, `streaming` | Applied by the provider, as for the built-in clients |
| `timeout` | Enforced by the provider for the whole request, from dispatch to the end of the answer. Past it, the request fails with a timeout and your client's future is dropped. The default is 300 seconds. |
| `sampling` | Merged with the prompt's own sampling and passed to you in `request.sampling`, including its `extra_body` |
| `max_tokens`, `api_key`, `base_url`, `api_version`, provider-level `extra_body` | Not passed to your client. They configure the built-in HTTP clients. Give your client its own settings when you construct it. |

A custom client can sit beside built-in providers, be the default, and appear in a failover chain in either direction.

Two combinations are refused at launch:

- A `fallback_model` on a provider with a supplied client. The runtime cannot build a second client for another model. Register that model as its own provider and name it in `with_failover`.
- A `ProviderConfig::custom` registered with `provider_named` or `provider`, which have no client to give it.

Custom clients are registered in code. A TOML config file cannot name one.

## How the runtime calls your client

Each provider is an actor, and the actor owns its client. `provider_client` hands your `Arc` to that actor at launch, and nothing else in the runtime keeps it.

- The provider calls your client from a task it tracks, not from inside a message handler. A slow model does not block the provider, and several requests can be in flight at once, so `send_request` takes `&self` and must be safe to call concurrently.
- When a turn is cancelled or dropped, or the runtime shuts down, the provider drops the future your client returned. Write the client so that being dropped at any `.await` is safe: hold no lock across an await, and release what you acquired in `Drop`.
- The provider calls `send_streaming_request` unless the configuration says `without_streaming()`, in which case it calls `send_request`.
- A panic in your client fails that request with `LLMErrorKind::ClientPanicked`: it counts toward the circuit breaker and the next provider in a failover chain is tried. The caller is not left waiting. A budget treats the cost of that request as unknown and not as zero, because the client may have sent it before the panic.
- A tool result can hold images. Your client receives them as image parts of the `tool` message. See [Returning images from a tool](/docs/tools-and-streaming#returning-images-from-a-tool).
- Images are checked before your client is called. A request with an inline image that is not JPEG, PNG, GIF or WebP is refused with the reason and never reaches you.
- Keep your own clone of the `Arc` if you want to inspect the client afterwards, as a test double does.

If you start actors yourself, `LLMProvider::spawn_with_client(&mut runtime, name, config, client)` does the same for one provider.

## Use it in tests

A scripted client makes a test of your agent exact and fast, with no HTTP server. This one answers from a queue and remembers what it was asked.

```rust
use acton_ai::prelude::*;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

#[derive(Debug, Default)]
struct Scripted {
    answers: Mutex<VecDeque<LLMClientResponse>>,
    asked: Mutex<Vec<Vec<Message>>>,
}

#[async_trait]
impl LLMClient for Scripted {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        self.asked.lock().unwrap().push(request.messages.to_vec());
        self.answers
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| LLMError::invalid_request("the script ran out"))
    }

    fn provider_name(&self) -> &'static str {
        "scripted"
    }
}

#[tokio::test]
async fn the_agent_answers_from_the_script() {
    let model = Arc::new(Scripted::default());
    model
        .answers
        .lock()
        .unwrap()
        .push_back(LLMClientResponse::new("42", StopReason::EndTurn));

    let runtime = ActonAI::builder()
        .app_name("test")
        .provider_client("scripted", ProviderConfig::custom("scripted"), model.clone())
        .launch()
        .await
        .unwrap();

    let response = runtime.prompt("What is 6 x 7?").collect().await.unwrap();

    assert_eq!(response.text, "42");
    assert_eq!(model.asked.lock().unwrap()[0][0].content, "What is 6 x 7?");
    runtime.shutdown().await.unwrap();
}
```

## A complete example

[`examples/custom_client.rs`](https://github.com/Govcraft/acton-ai/blob/main/examples/custom_client.rs) is a whole program with a client that needs no network. Run it with `cargo run --example custom_client`.

## Next steps

- [Providers and Configuration](/docs/providers-and-configuration) covers rate limits, retries, failover and sending images.
- [Testing Your Agents](/docs/testing) covers the other test tools.
