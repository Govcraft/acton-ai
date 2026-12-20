# acton-llm

Send a single request to Anthropic, OpenAI, Ollama or an OpenAI-compatible
endpoint. Each client returns the same message, tool call, stop reason and
token usage types. Your application decides whether to run any tools, retry a
request or continue the conversation.

```no_run
# #[cfg(feature = "transport")]
# async fn example() -> Result<(), acton_llm::LLMError> {
use acton_llm::{build_client, Message, ProviderConfig};

let config = ProviderConfig::ollama("llama3.2");
let client = build_client(&config)?;
let messages = [Message::user("What is a circuit breaker?")];
let response = client.send_request(&messages, None, None, None).await?;
println!("{}", response.content);
# Ok(())
# }
```

Use a Tokio runtime for the HTTP clients. For incremental responses, use
`send_streaming_request` and consume the returned stream of `LLMStreamEvent`
values. The `End` event includes the stop reason and reported usage.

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
