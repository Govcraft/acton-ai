# acton-llm

Send a single request to Anthropic, OpenAI, Ollama or an OpenAI-compatible
endpoint. Each client returns the same message, tool call, stop reason and
token usage types. Your application decides whether to run any tools, retry a
request or continue the conversation.

```no_run
# #[cfg(feature = "transport")]
# async fn example() -> Result<(), acton_llm::LLMError> {
use acton_llm::{build_client, ClientRequest, Message, ProviderConfig, ReasoningEffort, SamplingParams};

let config = ProviderConfig::openai_compatible("http://localhost:8080/v1", "thinking-model");
let client = build_client(&config)?;
let messages = [Message::user("What is a circuit breaker?")];
let sampling = SamplingParams::default()
    .with_top_k(64)
    .with_reasoning_effort(ReasoningEffort::High);
let response = client.send_request(ClientRequest::new(&messages).sampling(&sampling)).await?;
println!("{}", response.content);
# Ok(())
# }
```

Use a Tokio runtime for the HTTP clients. For incremental responses, use
`send_streaming_request` and consume the returned stream of `LLMStreamEvent`
values. The `End` event includes the stop reason and reported usage.

Replace the endpoint and model with your server's values. Both request
methods send `top_k` to OpenAI-compatible servers, Ollama and Anthropic.
The OpenAI provider omits it, including when you override its base URL.
Leave reasoning effort unset to accept the server default or pass
`ReasoningEffort::None` to request that a supported model disable reasoning.
Anthropic ignores this setting.

## Model-specific request fields

Use `extra_body` for request keys supported by your server. Both response
modes send these fields at the top level. Choose the wire names and types
from your model server's request schema.

```no_run
# #[cfg(feature = "transport")]
# async fn example() -> Result<(), acton_llm::LLMError> {
use acton_llm::{build_client, ClientRequest, Message, ProviderConfig, SamplingParams};
use serde_json::json;

let config = ProviderConfig::openai_compatible("http://localhost:8080/v1", "local-model")
    .with_extra_body(json!({"chat_template_kwargs": {"enable_thinking": false}}))?;
let client = build_client(&config)?;
let writing = SamplingParams::new()
    .with_extra_body(json!({"lora": [{"id": 0, "scale": 1}]}))?;
let messages = [Message::user("Rewrite the opening paragraph.")];
let answer = client.send_request(ClientRequest::new(&messages).sampling(&writing)).await?;
println!("{}", answer.content);
# Ok(())
# }
```

An override replaces a whole top-level value. Omit it on the next request
to reuse the provider defaults. Acton rejects non-objects and collisions
with typed fields, including `messages` and `tools`, even when omitted.
All clients accept extensions. The server determines which ones it supports.

## Upgrading to 0.4

`ToolDefinition` has a new `parallel` field. Add `parallel: false` to
literals or build definitions with `ToolDefinition::new()`. Use
`acton-inference-accounting` 0.4 with this version to share `Usage`.

## Upgrading to 0.3

Add `extra_body: acton_llm::ExtraBody::default()` to exhaustive
`SamplingParams` literals or use `..Default::default()`. Use
`acton-inference-accounting` 0.3 with this version to share `Usage`.

## Upgrading to 0.2

Add `reasoning: None` to `LLMClientResponse` literals and
`reasoning_tokens: 0` to `Usage` literals. Include a
`LLMStreamEvent::Reasoning { text }` arm when matching stream events
exhaustively. A repeated finish marker on the final usage chunk of an
OpenAI-compatible stream now leaves the original tool calls intact
without emitting them twice.

## Read reasoning separately from the answer

`LLMClientResponse.content` and `LLMStreamEvent::Token` contain answer text.
When a provider shares reasoning, read `response.reasoning.as_deref()` or
append the `text` of each `LLMStreamEvent::Reasoning` in arrival order.
Providers can return a summary, withhold the text, or produce no reasoning.
In the last two cases the field is `None` and the stream has no reasoning
events. Reasoning can contain sensitive information. `LLMClientResponse`
and `LLMStreamEvent` omit it from debug output, and the client keeps it
out of outgoing message history.

OpenAI-compatible endpoints may use `reasoning_content` or `reasoning`.
The first nonempty string in that order wins. Anthropic supplies `thinking`
blocks, with signatures and encrypted blocks excluded from the text.
`Usage.reasoning_tokens` reports the provider's breakdown when available
and defaults to zero. These tokens already count toward `output_tokens`
and `total_tokens()`, even if the provider withholds the reasoning text.

## Features

* `tls-ring` (default) enables HTTP clients with rustls and ring.
* `transport` alone enables plain HTTP for local endpoints.
* `fips` selects AWS-LC for rustls. Use a release build with defaults disabled.
* With default features disabled and no features enabled, the crate provides
  just the shared types, configuration, errors, history repair and circuit
  breaker logic. This mode works without HTTP clients or an async runtime.

A client performs one request per call. Retry settings, circuit breaker
configuration and provider chains describe policies for your application
to enforce. The `breaker` module provides pure state transitions.
