# acton-ai-testkit

Test an AI agent without a live model. You script what the model says, point
your agent at a local server that speaks OpenAI's Chat Completions and
Responses APIs, and check what the agent did.

Your agent, its tools, the HTTP client and the prompt loop all run for real.
Only the model is scripted, so a test gives the same result every time and
needs no API key or network.

```rust
# #[tokio::main(flavor = "current_thread")]
# async fn main() {
use acton_ai_testkit::{MockServer, Round};
use serde_json::json;

let server = MockServer::start(vec![
    Round::tool_call("call_1", "weather", json!({"city": "Paris"})),
    Round::text("It is sunny in Paris."),
])
.await;

// Point the agent under test here, with any model name and no API key.
assert!(server.base_url().starts_with("http://127.0.0.1:"));
# }
```

With `acton-ai`, pass
`ProviderConfig::openai_compatible(server.base_url(), "test-model")` to the
builder. The [testing guide](https://govcraft.github.io/acton-ai/docs/testing)
has complete tests. This crate does not depend on `acton-ai`, so it also works
with the `acton-ai` CLI and with other OpenAI-compatible clients.

`acton-ai` sends Chat Completions requests to this server. Add
`.with_api(OpenAiApi::Responses)`, or `api = "responses"` in a config file, to
test what your agent sends OpenAI itself.

## Script the model

The server answers one request with each `Round`, in order.

| Round | What the agent sees |
| --- | --- |
| `Round::text` | An answer that ends the turn |
| `Round::text_chunks`, `Round::text_by_word` | The same answer, streamed in pieces |
| `.paced` | A wait before each stream event, so the answer arrives over time |
| `Round::tool_call` | A request to run a tool |
| `.with_tool_call` | Another tool call in the same round |
| `.with_reasoning` | Reasoning before the answer |
| `.with_usage`, `.with_cached_usage` | Token counts, for cost and budget tests |
| `.with_finish_reason` | A different stop reason, such as `length` |
| `Round::rate_limited` | HTTP 429 with a `retry-after` header |
| `Round::server_error` | HTTP 500 |
| `Round::mid_stream_error` | A stream that breaks after some text |

A request past the end of the script gets HTTP 500, so an agent that loops
fails instead of hanging.

`MockServer::start_looping` starts the script again instead. Use it with
`.paced` for a stand-in model behind an app you run by hand, or for a test
that acts in the middle of an answer:

```rust,ignore
let server = MockServer::start_looping(vec![
    Round::text_by_word("A slow answer, one word at a time.")
        .paced(Duration::from_millis(40)),
])
.await;
```

## Check what the agent did

| Call | What it tells you |
| --- | --- |
| `server.requests()` | Every request body, as JSON |
| `server.request_count()` | How many times the agent called the model |
| `server.remaining_rounds()` | How much of the script is unused |
| `server.models_requested()` | Which model each request named |
| `tool_named(&request, name)` | The definition of a tool the agent offered |
| `tool_results(&request)` | What the tools returned to the model |

For a config file or a CLI test, `server.provider_toml(name, model)` renders
the provider block of an `acton-ai.toml`.

## Stand in for "Sign in with ChatGPT"

With the `chatgpt` feature, `acton_ai_testkit::chatgpt::StandIn` is a local
stand-in for OpenAI's sign-in service and the API a ChatGPT plan is used
through. It checks what the real service checks (the registration client ID
on a first sign-in, the PKCE proof, a refresh token that works once) and
signs its ID tokens with a key that exists only for tests.

```toml
[dev-dependencies]
acton-ai-testkit = { version = "0.1", features = ["chatgpt"] }
```

```rust,ignore
use acton_ai_testkit::chatgpt::{browse, Person, StandIn};

let stand_in = StandIn::start("my-app").await;
// Point acton-ai's `ChatGptApp::with_endpoints` at `stand_in.base`,
// begin a sign-in, then play the person:
stand_in.with(|service| service.person = Person::Declines);
let page = browse(sign_in.url()).await;
```

`stand_in.with(|service| ...)` also reads what it saw: the bearer token of
each API request, the tokens revoked at sign-out, how many refreshes.

## Limits

The server speaks OpenAI's two APIs, `/v1/chat/completions` and
`/v1/responses`, from the same script. A Responses request with a field that
only Chat Completions has is refused with HTTP 400, as OpenAI does. It does not
check tool arguments against a schema, and it cannot tell you whether a real model
would pick the right tool. Rounds go out in the order requests arrive, so give
each agent its own server when several run at once.
