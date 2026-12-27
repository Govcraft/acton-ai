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
`ProviderConfig::reasoning_efforts` lists the levels a model takes, and a
request with a level it is known to lack is an `InvalidConfig` error, before
anything is sent. For Claude the level goes in `output_config.effort`.

## Responses or Chat Completions

`build_client` gives an OpenAI provider at OpenAI's own address, regional
addresses included, a client for the Responses API. OpenAI's newest models
take tool calls only there, or only without reasoning on Chat Completions. A
provider with another base URL gets a client for Chat Completions.
`ProviderConfig::with_api` chooses, and `ProviderConfig::openai_api` says
which one it is.

The Responses API has no seed, stop sequences or penalties. A request that
sets one is an `InvalidConfig` error that names it, before anything is sent.
`ProviderConfig::check_settings` and `SettingRules::check` find it earlier.
Replies are not stored by OpenAI, and a reasoning model's work comes back as
`LLMClientResponse::reasoning_state`: put it on the message that holds the
calls to hand it back.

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

## Send an image

A message's content is an ordered list of text and image parts. Both clients
send images in user messages.

```no_run
# fn example() -> std::io::Result<()> {
use acton_llm::{Content, Image, Message};

let chart = Image::from_file("chart.png")?;
let message = Message::user(Content::from("What does this show?").image(chart));
assert!(message.content.has_images());
assert_eq!(message.text(), "What does this show?");
# Ok(())
# }
```

Inline images must be JPEG, PNG, GIF or WebP. `Image::from_url` passes an
address for the provider to fetch, which Anthropic and OpenAI do and most
local servers do not.

## Write your own client

Implement `LLMClient` to reach a model the built-in clients do not. Only
`send_request` and `provider_name` are required. The default
`send_streaming_request` delivers the whole answer as one piece. The `client`
feature provides the trait without the HTTP clients.

```
# #[cfg(feature = "client")]
# mod example {
use acton_llm::{async_trait, ClientRequest, LLMClient, LLMClientResponse, LLMError, StopReason};

#[derive(Debug)]
struct Echo;

#[async_trait]
impl LLMClient for Echo {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let last = request.messages.last().map(|m| m.text().into_owned());
        Ok(LLMClientResponse::new(last.unwrap_or_default(), StopReason::EndTurn))
    }

    fn provider_name(&self) -> &'static str {
        "echo"
    }
}
# }
```

## Use a person's ChatGPT plan

A person who signs in with ChatGPT can let an open-source app that runs on
their own machine use their plan, so that no API key is needed. OpenAI
documents the route under
[ChatGPT plan usage](https://developers.openai.com/siwc/token-sharing-open-source).
It is a preview and names ChatGPT Plus and Pro as the plans that qualify.

**This route is for open-source apps that run locally.** A paid product, or
one that runs on a server for its users, is not covered by it and needs its
own agreement with OpenAI. That holds for a product built on this crate too.

`ResponsesClient::new` makes the client for a plan. Signing in, storing the tokens and
renewing them is your application's work: the client asks an `AccessTokens`
source for the token before each request, and for a replacement when the API
refuses one.

```no_run
# #[cfg(feature = "transport")]
# async fn example(tokens: std::sync::Arc<dyn acton_llm::AccessTokens>) -> Result<(), acton_llm::LLMError> {
use acton_llm::{ClientRequest, LLMClient, Message, ProviderConfig, ResponsesClient};

let client = ResponsesClient::new(&ProviderConfig::chatgpt_plan("gpt-5.2"), tokens)?;
for model in client.list_models().await? {
    println!("{} ({})", model.display_name, model.slug);
}
let reply = client.send_request(ClientRequest::new(&[Message::user("Hello!")])).await?;
println!("{}", reply.content);
# Ok(())
# }
```

The route accepts less than the API does with a key:

* A request cannot set `temperature`, `top_p`, a seed, stop sequences or a
  reply length. Setting one is an error that names it, before anything is
  sent. `ProviderConfig::max_tokens` is never sent.
* Reasoning effort and a JSON schema for the reply are sent.
* Tools are sent as one namespace named `tools`. Hosted tools are not used.
* A reply counts only once the service says it is complete. A stream that
  stops short is a `StreamError`.

Three error kinds belong to it. `PlanLimitReached` means the plan, or the
app's share of it, has no usage left: show `CHATGPT_USAGE_URL`, and do not
guess when the limit resets. `PlanNotEligible` means the account may not use
its plan in other apps. `SignInRequired` means the person has to sign in
again.

## Upgrading to 0.5

`Message::content` is a `Content`, not a `String`. Constructors still take
text. Read text with `message.text()`, or `message.content.as_text()` for a
borrowed `&str` when there are no images. Text-only messages serialize as
the same JSON as before.

`LLMClient` methods take one `ClientRequest`. Replace
`send_request(&messages, tools, sampling, tool_choice)` with
`send_request(ClientRequest::new(&messages))`, adding `.tools(..)`,
`.sampling(..)` and `.tool_choice(..)` as needed. Build `LLMClientResponse`
with `LLMClientResponse::new` in place of a struct literal. Add a wildcard
arm to a `match` on `LLMStreamEvent` or `ProviderType`. Use
`acton-inference-accounting` 0.5 with this version to share `Usage`.

`Message` has a new field, `reasoning_state`, and is `#[non_exhaustive]`: a
struct literal no longer compiles. Use `Message::user(..)`, `assistant(..)`,
`system(..)` or `tool(id, ..)`, or `Message::new(role, content)` with
`with_tool_calls`, `with_tool_call_id` and `with_reasoning_state`.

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
and `LLMStreamEvent` omit it from debug output.

Some OpenAI-compatible providers want the reasoning back in later requests,
and others refuse it. `ProviderConfig::with_reasoning_field` names the field
to send it in. The reply then has a `reasoning_state`: put it on the
assistant message with `Message::with_reasoning_state`. Without the setting
no reasoning is sent back.

Anthropic wants its thinking blocks back, signatures included, while a model
works through its tool calls. A reply that has any also has a
`reasoning_state`, to be put on the assistant message the same way. Claude
takes a block only in the conversation it was written in, so the client leaves
out blocks whose tools, system prompt or earlier messages have changed since.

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
