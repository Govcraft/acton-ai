---
title: Providers and Configuration
---

acton-ai supports multiple LLM providers and can be configured programmatically, via TOML config files, or both. Each provider is backed by its own [actor](/docs/actor-model-for-ai), giving you independent rate limiting, retry logic, and connection management per provider.

## Supported providers

| Provider | Constructor | API Key Required | Notes |
|---|---|---|---|
| **Anthropic** (Claude) | `ProviderConfig::anthropic(key)` | Yes | Default model: `claude-sonnet-4-20250514` |
| **OpenAI** (GPT) | `ProviderConfig::openai(key)` | Yes | Default model: `gpt-4o` |
| **Ollama** (local) | `ProviderConfig::ollama(model)` | No | Default URL: `http://localhost:11434`. Speaks Ollama's own API: see [Ollama](#ollama). |
| **OpenAI-compatible** | `ProviderConfig::openai_compatible(url, model)` | No | Works with vLLM, LocalAI, LiteLLM, etc. |
| **ChatGPT plan** | `ProviderConfig::chatgpt_plan(model)` with `chatgpt(..)` | No | A person signs in. For open-source apps that run locally: see [Use a ChatGPT plan](#use-a-chatgpt-plan). |
| **Your own client** | `ProviderConfig::custom(model)` with `provider_client(..)` | No | Any `LLMClient` you implement. See [Custom Model Clients](/docs/custom-model-clients). |

All providers use the same streaming and tool-calling interface. You can switch between them without changing your application code.

## Single-provider setup

For most applications, a single provider is all you need. The builder offers shorthand methods:

```rust
use acton_ai::prelude::*;

#[tokio::main]
async fn main() -> Result<(), ActonAIError> {
    // Ollama (local, no API key)
    let runtime = ActonAI::builder()
        .app_name("my-app")
        .ollama("qwen2.5:7b")
        .launch()
        .await?;

    runtime
        .prompt("What is the capital of France?")
        .on_token(|t| print!("{t}"))
        .collect()
        .await?;

    Ok(())
}
```

Other single-provider shortcuts:

```rust
// Anthropic Claude
ActonAI::builder().anthropic("sk-ant-...").launch().await?;

// Anthropic with specific model
ActonAI::builder().anthropic_model("sk-ant-...", "claude-3-haiku-20240307").launch().await?;

// OpenAI
ActonAI::builder().openai("sk-...").launch().await?;

// OpenAI with specific model
ActonAI::builder().openai_model("sk-...", "gpt-4-turbo").launch().await?;

// Ollama on a different host
ActonAI::builder().ollama_at("http://192.168.1.100:11434", "llama3.2").launch().await?;

// Any OpenAI-compatible endpoint
ActonAI::builder()
    .provider(ProviderConfig::openai_compatible("http://localhost:8080/v1", "my-model"))
    .launch()
    .await?;
```

## Multi-provider setup

Register multiple providers with `provider_named()` and set which one is the default:

```rust
use acton_ai::prelude::*;

#[tokio::main]
async fn main() -> Result<(), ActonAIError> {
    let runtime = ActonAI::builder()
        .app_name("my-app")
        .provider_named("claude", ProviderConfig::anthropic("sk-ant-..."))
        .provider_named("local", ProviderConfig::ollama("qwen2.5:7b"))
        .default_provider("local")
        .launch()
        .await?;

    // Uses the default provider ("local")
    runtime.prompt("Quick question").collect().await?;

    // Uses a specific provider
    runtime
        .prompt("Complex reasoning task")
        .provider("claude")
        .collect()
        .await?;

    Ok(())
}
```

{% callout type="note" title="Default provider resolution" %}
If only one provider is registered, it automatically becomes the default. If multiple providers exist and no default is specified, `launch()` returns an error. You can inspect available providers with `runtime.provider_names()` and `runtime.has_provider("name")`.
{% /callout %}

### Several models of one provider

In a configuration file, a provider's further models go under the provider, so the address and the key are written once:

```toml
default_provider = "claude"

[providers.claude]
type = "anthropic"
model = "claude-sonnet-5-6"
api_key_env = "ANTHROPIC_API_KEY"

[providers.claude.models."claude-opus-5-6"]
reasoning_effort = "high"
```

A further model is called `claude/claude-opus-5-6`, and that name works wherever a provider's name does:

```rust
runtime
    .prompt("Complex reasoning task")
    .provider("claude/claude-opus-5-6")
    .collect()
    .await?;
```

A cap on `claude` covers all of its models together. The [reference](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/providers.md#several-models-under-one-provider) lists what a model's table may set and what it takes from the provider.

A model that is not in the file can join while the runtime runs, with [`add_model()`](/docs/api-acton-ai#add-model).

## Selecting a provider per-prompt

Use `.provider("name")` on a `PromptBuilder` to route a specific prompt to a named provider:

```rust
// Route expensive tasks to Claude, cheap tasks to local Ollama
let response = runtime
    .prompt("Analyze this complex codebase...")
    .provider("claude")
    .system("You are a senior software architect.")
    .on_token(|t| print!("{t}"))
    .collect()
    .await?;
```

If the named provider does not exist, `collect()` returns a configuration error with the list of available providers.

## ProviderConfig builder methods

`ProviderConfig` supports a fluent builder pattern for fine-tuning:

```rust
use std::time::Duration;
use acton_ai::prelude::*;

let config = ProviderConfig::anthropic("sk-ant-...")
    .with_model("claude-3-haiku-20240307")
    .with_max_tokens(1024)
    .with_timeout(Duration::from_secs(30))
    .with_rate_limit(RateLimitConfig::new(100, 100_000))
    .with_retry(RetryConfig::new(5));
```

Available builder methods:

| Method | Description | Default |
|---|---|---|
| `.with_model(model)` | Set the model name | Provider-dependent |
| `.with_max_tokens(n)` | Maximum tokens to generate | `4096` |
| `.with_timeout(duration)` | Request timeout | `120s` for Anthropic and OpenAI, `300s` for Ollama and OpenAI-compatible providers |
| `.with_api_key(key)` | Set/override API key | From constructor |
| `.with_base_url(url)` | Override the API base URL | Provider-dependent |
| `.with_rate_limit(config)` | Client-side request budget | Unlimited for Ollama and OpenAI-compatible providers, 50 req/min for Anthropic and OpenAI |
| `.without_streaming()` | Deliver one complete response instead of tokens. `on_token` receives the whole answer in one call | Streaming on |
| `.with_retry(config)` | Retry settings | 3 retries, exponential backoff |
| `.with_sampling(params)` | Set all sampling parameters at once | None |
| `.with_extra_body(json)` | Validate and set model-specific request fields | Empty object |
| `.with_temperature(f64)` | Set sampling temperature | Provider default |
| `.with_top_p(f64)` | Set nucleus sampling (top-p) | Provider default |
| `.with_top_k(u32)` | Set top-k sampling (Anthropic, Ollama, OpenAI-compatible) | Provider default |
| `.with_stop_sequences(vec)` | Set custom stop sequences | None |
| `.with_api(api)` | [Which of OpenAI's two APIs](#responses-or-chat-completions) to use | Responses at OpenAI's own address, Chat Completions elsewhere |
| `.with_reasoning_field(field)` | [Send the model's reasoning back](#sending-reasoning-back) in this field (OpenAI-compatible) | Not sent back |

## Sampling parameters

Sampling parameters control the randomness and diversity of LLM output. You can set defaults at the provider level, and optionally override them per-prompt via the [PromptBuilder](/docs/api-prompt-builder).

Provider-level defaults apply to every request sent through that provider. Per-prompt overrides (set on `PromptBuilder`) take precedence and are merged on top -- only the fields you set are overridden, the rest fall back to the provider default.

### Programmatic configuration

```rust
use acton_ai::prelude::*;

// Set defaults on the provider
let config = ProviderConfig::anthropic("sk-ant-...")
    .with_temperature(0.7)
    .with_top_p(0.9);

// Or set all parameters at once
let config = ProviderConfig::openai("sk-...")
    .with_sampling(SamplingParams {
        temperature: Some(0.8),
        top_p: Some(0.95),
        ..Default::default()
    });
```

### TOML configuration

Sampling fields are set directly on the provider section:

```toml
[providers.claude]
type = "anthropic"
model = "claude-sonnet-4-20250514"
api_key_env = "ANTHROPIC_API_KEY"
temperature = 0.7
top_p = 0.9
top_k = 40

[providers.openai]
type = "openai"
model = "gpt-4o"
api_key_env = "OPENAI_API_KEY"
api = "chat-completions"   # the penalties need it
temperature = 0.8
frequency_penalty = 0.5
presence_penalty = 0.3

[providers.judge]
type = "openai-compatible"
base_url = "http://localhost:8080/v1"
model = "thinking-model"
top_k = 64
reasoning_effort = "high"
```

The `chat` and `run-job` commands inherit the selected provider's `reasoning_effort`. Omit the key to leave the model's default in place. Set it to `"none"` to request that a model disable reasoning. The available levels [depend on the model](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/providers.md#reasoning-effort). That page also says what happens with a level the model lacks.

In 0.41 and later, [override sampling and configuration per call](/docs/running-jobs#change-one-invocation) with options such as `--seed 43`, `--reasoning-effort none` or `--set providers.judge.timeout_secs=90`. Jobs can supply defaults for the same sampling fields.

### Available parameters

| Parameter | Type | Supported by | Description |
|---|---|---|---|
| `temperature` | `f64` | All providers | Controls randomness (0.0 = deterministic, higher = more random) |
| `top_p` | `f64` | All providers | Nucleus sampling -- consider tokens within this cumulative probability |
| `top_k` | `u32` | Anthropic, Ollama, OpenAI-compatible | Only consider the top-k most likely tokens |
| `frequency_penalty` | `f64` | OpenAI's [Chat Completions](#responses-or-chat-completions) and compatible endpoints | Penalize tokens based on their frequency in the text so far |
| `presence_penalty` | `f64` | OpenAI's Chat Completions and compatible endpoints | Penalize tokens that have appeared at all in the text so far |
| `seed` | `u64` | OpenAI's Chat Completions and compatible endpoints | Seed for reproducible sampling (best effort) |
| `stop_sequences` | `Vec<String>` | All providers, on OpenAI only over Chat Completions | Custom sequences that cause the model to stop generating |
| `reasoning_effort` | `ReasoningEffort` | All providers, where the model takes it | `"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"` or `"max"` |

{% callout type="note" title="Provider-specific parameters" %}
Set `type = "openai-compatible"` for servers such as llama-server or vLLM that accept `top_k`. With `type = "openai"`, the client omits `top_k` even if you set a custom base URL. If you leave `top_k` unset, the server chooses its default.
{% /callout %}

## Responses or Chat Completions

OpenAI's newest models take tool calls only on its Responses API, or on Chat Completions only with reasoning turned off. An `openai` provider at OpenAI's own address, regional addresses included, therefore uses Responses. One with another `base_url` uses Chat Completions. Set `api` to choose:

```toml
[providers.openai]
type = "openai"
model = "gpt-4o"
api_key_env = "OPENAI_API_KEY"
api = "chat-completions"   # or "responses"
```

{% callout type="warning" title="Seeds, stop sequences and penalties" %}
The Responses API has no `seed`, `stop_sequences`, `frequency_penalty` or `presence_penalty`. A provider or job that sets one is refused before any request is sent, and the error gives the line to add: `api = "chat-completions"`.
{% /callout %}

In Rust, use `ProviderConfig::with_api(OpenAiApi::ChatCompletions)`. `ActonAI::check_sampling` tells you before a run whether a provider, and those that may take over from it, have a field for every setting. A run record names the API of each request. The [provider reference](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/providers.md#responses-or-chat-completions) has the rest, such as what `extra_body` may hold.

## Model-specific request fields

Use `extra_body` for a field the server accepts beyond the typed settings. Match the server's key and value type. The client adds each field to the top level of the request in both streaming and non-streaming modes. The server decides which extensions it supports.

For example, a local provider can set template options while only the writing job activates a loaded adapter.

```toml
[providers.local]
type = "openai-compatible"
model = "local-model"
base_url = "http://127.0.0.1:8080/v1"
extra_body = { chat_template_kwargs = { enable_thinking = false } }

[jobs.write]
provider = "local"
system_prompt = "Edit the paragraph. Return only the revision."
message_template = "{{input}}"
tools = []
extra_body = { lora = [{ id = 0, scale = 1 }] }
```

Pass `--extra-body` to `run-job` or `chat` for a single invocation. Here the server receives the provider's `chat_template_kwargs` and the new `lora` array.

```bash
acton-ai run-job write --extra-body '{"lora":[{"id":0,"scale":0.5}]}' < draft.txt
```

The flag takes precedence over the job, which takes precedence over the provider. A matching key replaces the entire value. During failover the next provider uses its own defaults. Job and request overrides follow the request, so use fields suitable for every possible destination.

In Rust, set provider defaults with `ProviderConfig` and per-request overrides with `SamplingParams`. Both builders reject non-objects and reserved keys such as `messages`, `tools`, `model`, `temperature` and `stream`, even if a key would otherwise be omitted.

```rust
use acton_ai::prelude::*;
use serde_json::json;

let provider = ProviderConfig::openai_compatible("http://127.0.0.1:8080/v1", "local-model")
    .with_extra_body(json!({"chat_template_kwargs": {"enable_thinking": false}}))?;
let writing = SamplingParams::new()
    .with_extra_body(json!({"lora": [{"id": 0, "scale": 1}]}))?;
```

Pass `writing` to `.sampling(writing)` or set fields on the [prompt builder](/docs/api-prompt-builder#sampling-parameters).

## Reading provider reasoning

Use the [acton-llm](https://docs.rs/acton-llm) client directly when your application needs the reasoning text a provider chooses to share. The answer and reasoning arrive in separate fields.

```rust
use acton_llm::{build_client, Message, ProviderConfig, ReasoningEffort, SamplingParams};

let config = ProviderConfig::openai_compatible("http://localhost:8080/v1", "thinking-model");
let client = build_client(&config)?;
let messages = [Message::user("How many minutes are in three days?")];
let sampling = SamplingParams::default()
    .with_top_k(64)
    .with_reasoning_effort(ReasoningEffort::High);
let response = client.send_request(&messages, None, Some(&sampling), None).await?;
println!("{}", response.content);
let reasoning = response.reasoning.as_deref();
```

For a stream, collect `LLMStreamEvent::Reasoning { text }` fragments in order, separately from answer tokens. The `End` event carries the reported usage. The high-level runtime keeps reasoning out of `on_token` and collected answer text, and sends it back to the model only as [the next section](#sending-reasoning-back) says. Treat any reasoning you store as sensitive.

OpenAI-compatible servers can send `reasoning_content` or `reasoning`. The client takes the first nonempty value in that order. Anthropic can return `thinking` blocks. The text excludes signatures and redacted blocks. Within a turn the client sends the blocks back whole, as Anthropic requires when the model calls tools. A provider may withhold reasoning even when it reports a token count.

`Usage.reasoning_tokens` defaults to zero when the provider omits the breakdown. The count is already included in `output_tokens` and `total_tokens()`. Use the totals directly for cost accounting.

## Sending reasoning back

A model that reasons between tool calls does better when it sees its earlier reasoning, and some providers refuse a request that leaves it out. Others refuse one that has it, and they don't agree on the field's name. So an OpenAI-compatible provider gets reasoning back only when you name the field:

```toml
[providers.deepseek]
type = "openai-compatible"
base_url = "https://api.deepseek.com/v1"
model = "deepseek-v4-flash"
api_key_env = "DEEPSEEK_API_KEY"
reasoning_field = "reasoning_content"
```

`reasoning_field` takes `"reasoning_content"`, `"reasoning"` or `"reasoning_details"`. In Rust, use `ProviderConfig::with_reasoning_field(ReasoningField::ReasoningContent)`. When a provider refuses a request over one of these fields, the error names the setting and the value to give it.

**These settings come from the providers' documentation and from bug reports. None has been tried with a real account yet.** The behavior was tested against a stand-in server that refuses requests as DeepSeek and Groq are reported to.

| Provider | `reasoning_field` | What is known |
|---|---|---|
| DeepSeek | `"reasoning_content"` | [Its guide](https://api-docs.deepseek.com/guides/thinking_mode/): with tools, the reasoning of all earlier turns must be sent back, or the request fails with HTTP 400. |
| Kimi (`kimi-k3`) | `"reasoning_content"` | [Its guide](https://platform.kimi.ai/docs/guide/use-kimi-k2-thinking-model) asks for it in tool rounds and later turns. It names no error. |
| GLM (Z.ai) | `"reasoning_content"` | [Its guide](https://docs.z.ai/guides/capabilities/thinking-mode) asks for it with tool results. Before GLM-5.4 the standard endpoint also needs `extra_body = { thinking = { type = "enabled", clear_thinking = false } }` to use the reasoning of earlier turns. |
| MiniMax | `"reasoning_content"` | [Its guide](https://platform.minimax.io/docs/guides/text-m3-function-call) asks for it in tool rounds. |
| OpenRouter | `"reasoning_details"` | [Its guide](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) takes this or `"reasoning"`. Only this one carries encrypted and signed reasoning. |
| vLLM | `"reasoning"` | [Its guide](https://docs.vllm.ai/en/latest/features/interleaved_thinking.html) sends it back in this field. |
| Groq | leave it out | Bug reports say it refuses `reasoning_content`. Its documentation doesn't say. |
| Others | leave it out | Set it only if the provider's documentation asks for it. |

What happens to the reasoning:

- It stays with the message it belongs to for as long as the chat is open, and goes back only to the address and model it came from. After a failover, or when you choose another model, the other one doesn't get it.
- It counts toward the size of the conversation and toward the tokens you pay for. It leaves together with its message when the history is shortened, and is no part of a summary.
- It is never saved with a chat. In a chat you open again, and after a crash, earlier messages have no reasoning. With `"reasoning_content"` they are sent with an empty text, which [one report](https://github.com/Oaklight/llm-rosetta/issues/948) found DeepSeek accepts. The other two fields are left out.
- A conversation with `keep_tool_rounds(false)` keeps it for one turn only.
- A [run record](/docs/running-jobs#keep-a-record-of-each-attempt) shows what was sent: the text, and for entries only the provider can read, how many there were and their size.

A request served by a provider's `fallback_model` goes without the reasoning of the main model, and with what the fallback model wrote itself. A record names the model each request went to and holds what that model was sent.

## Sending images

A message can carry images along with its text. Both built-in clients send them, and a [custom client](/docs/custom-model-clients) receives them as parts of the message.

```rust
use acton_ai::prelude::*;

let response = runtime
    .prompt("What does this chart show?")
    .image(Image::from_file("chart.png")?)
    .collect()
    .await?;
```

Call `.image()` once per image. To place images between pieces of text, build the content yourself and pass it to `prompt()` or to a conversation:

```rust
let content = Content::from("Compare the first chart")
    .image(Image::from_file("q1.png")?)
    .text("with the second one.")
    .image(Image::from_file("q2.png")?);

let response = conversation.send(content).await?;
```

A conversation keeps images in its history, so later messages can refer to them, and each later request sends them again.

### Where an image comes from

| Constructor | Use it for |
|---|---|
| `Image::from_file(path)` | A file. The media type is read from the file's first bytes, not its name. |
| `Image::from_bytes(media_type, &bytes)` | Bytes you already hold |
| `Image::from_base64(media_type, data)` | Data that is already base64 |
| `Image::from_url(url)` | An address the provider fetches itself |

Inline images must be JPEG, PNG, GIF or WebP, for every provider including a custom client. A prompt with any other media type fails with an error that names the type, before anything is sent, and does not count against the provider's circuit breaker. A conversation does not keep a message that was refused this way. Anthropic and OpenAI fetch an image from a URL. Ollama and most local servers do not, so send those an inline image.

`image.with_detail(ImageDetail::Low)` asks an OpenAI-compatible model to look less closely and spend fewer tokens. `ImageDetail::Original` keeps the image at its own dimensions on OpenAI models that support it. Anthropic ignores the setting.

Images belong in user messages. A system or assistant message with an image is refused. Whether a model accepts images at all is up to the model: one that cannot see answers with the provider's own error.

### From the command line

`chat` and `run-job` take `--image PATH`, which can be repeated. The images are sent before the message text.

```sh
acton-ai chat --message "What is in this screenshot?" --image screen.png
acton-ai run-job review --image before.png --image after.png --record runs/ < notes.txt
```

In an interactive chat, name an image with `@`, as in `@docs/shot.png`, or drop its file on the terminal. The chat puts a mention in the place of the path the terminal pastes, and sends that image from wherever it is. Ctrl+Z puts the path back as text. In a command that starts with `!` or `/` a dropped path stays a path.

### Images and limits

- **Context window.** The conversation's token estimate counts each image as 1,600 tokens, whatever its size. Providers charge by pixel dimensions, which the runtime does not read. The figure suits a typical image on older models and is low for large images on newer ones: Claude 4.7 and later can use up to 4,784 tokens for one image. Raise it with `CharRatioEstimator::default().with_image_tokens(n)` or `TiktokenEstimator::with_image_tokens` if you send large images to those models.
- **The newest message is always sent.** When history is trimmed to fit, older exchanges are dropped first. The message being answered is sent even when its own estimate exceeds the budget, and the provider decides whether it is too large.
- **Compaction.** When history is summarized, an image is described to the summarizer as a placeholder such as `[image: image/png, 412 KB]`. The summary does not contain the image.
- **Storage.** Sessions, checkpoints and run records keep images inline, as base64. A run record with images can be read back exactly as it was sent, and is as large as its images.
- **Checkpoints.** A turn's fingerprint covers its images, so resuming with a different image is refused as a different prompt.

## Ollama

A provider of `type = "ollama"` speaks Ollama's own API (`/api/chat`). Ollama's OpenAI-compatible endpoint cannot say how large a context window the model is loaded with, and the server's default is 4096 tokens on a machine with less than 24 GiB of video memory. The built-in tools, the system prompt and a reply do not fit in that. Ollama's own API takes the window on each request, so the runtime can ask for one an agent can work in.

```toml
[providers.local]
type = "ollama"
model = "qwen3:4b"
# base_url = "http://localhost:11434"     # the default
# context_window_tokens = 32768           # to choose the window yourself
```

### The window the model is loaded with

The window is settled once, when the runtime starts, and every request then names the same size: a turn, a summary and a delegated task alike. A request that named another size would make Ollama load the model again.

- **You set `context_window_tokens`** (or `[context] max_tokens`, or a window in code). The model is loaded with exactly that. If it cannot be, the launch fails and the error carries the server's own words, such as `insufficient memory`. Nothing smaller is tried: a number you chose is not changed for you. A size larger than the model was trained for is refused the same way.
- **You set nothing, and the server already gives the model 8192 tokens or more.** That size is kept, whether the model is running for another program or the server was started with `OLLAMA_CONTEXT_LENGTH`.
- **You set nothing, and the server gives less.** The runtime asks for 16,384 tokens. If the model does not fit in memory with that, it tries 8192, and then keeps the server's size. A warning at launch says which size was loaded and why.
- **The model's Modelfile sets `num_ctx`.** That size is kept.
- **Ollama runs the model on another machine** (a cloud model, or a provider pointed at `https://ollama.com`). The window is the one the model has there. Nothing is loaded and no size is sent.

A model that fits in video memory at the server's default and no longer fits at 16,384 tokens runs partly on the CPU, which is much slower. The runtime then tries 8192 and keeps it if the model is back in video memory. It does not go below 8192 for speed alone. A model that is too large for the card at any size keeps 16,384.

A larger window takes more memory. Measured with `qwen3:4b` (Q4_K_M) on Ollama 0.40: 3.3 GiB at 4096 tokens, 4.0 at 8192, 5.1 at 16,384, 7.4 at 32,768 and 12.2 at 65,536.

Settling the window loads the model, so the first launch waits as long as the model takes to load: once for the server's own size and once more when a larger one is asked for. The log says what the launch is waiting for after two seconds. Later launches find the model loaded and wait for nothing.

The launch waits 75 seconds at most, or as long as `ActonAIBuilder::model_wait` says. If the server has not settled a window by then, the launch goes on with the 8192 tokens it assumes for a model it knows nothing about, says so, and asks the model for that size on every request. Whatever the server settles afterwards is not used until the next launch, so the history is never trimmed to one size while the model is loaded with another.

An application that draws its own screen can take these messages in place of the log's warnings. `ActonAIBuilder::launch_reporter` hands it a `LaunchEvent::Waiting` once a provider's server has been waited on for two seconds, and a `LaunchEvent::Notice` for each thing there is to say about the window that was settled: a smaller one than asked for, one the server did not settle in time, or one too small to work in comfortably. Each carries a plain sentence to print. `ActonAI::launch_notices(provider)` returns the notices again later. With a reporter set, the log keeps the same words at debug level.

```rust
let ai = ActonAI::builder()
    .app_name("chat")
    .from_config()?
    .launch_reporter(|event| match event {
        LaunchEvent::Waiting { text, .. } | LaunchEvent::Notice { text, .. } => eprintln!("{text}"),
        _ => {}
    })
    .launch()
    .await?;
```

To see what was settled, read the `context window resolved` log line, or call `ActonAI::context_window_for(provider)`.

### What is sent

| Setting | Ollama field |
|---|---|
| `temperature`, `top_p`, `top_k`, `seed`, `stop_sequences`, `frequency_penalty`, `presence_penalty` | the same names under `options` |
| `max_tokens` | `options.num_predict` |
| the settled context window | `options.num_ctx` |
| `reasoning_effort` | `think` (`false` for `none`, else the level by name). A level the server does not name for the model is refused before the request is sent, because Ollama would use the model's default instead without saying so. |
| a response schema | `format` |
| `api_key`, `api_key_env`, `api_key_file` | an `Authorization: Bearer` header, for a server behind a proxy or `https://ollama.com` |
| `extra_body` | top-level fields as written, such as `keep_alive`. Fields under `options` are kept beside the ones above. |

`extra_body = { options = { num_ctx = 32768 } }` counts as a window you set. Setting it and a different `context_window_tokens` is an error at launch.

Ollama has no field that forces a tool call. Naming one tool as the tool choice offers the model only that tool, and a choice of none offers no tools.

An image goes as its bytes. An image given as a URL is refused before the request is sent, because Ollama does not fetch addresses.

### Other servers, and the OpenAI-compatible endpoint

`type = "ollama"` is for an Ollama server. Pointed at llama.cpp, LM Studio or vLLM, the launch fails and names the configuration to use:

```toml
[providers.local]
type = "openai-compatible"
base_url = "http://localhost:8080/v1"
model = "my-model"
```

The same configuration with `base_url = "http://localhost:11434/v1"` reaches Ollama through its OpenAI-compatible endpoint. The window is then whatever the server loads the model with, and the runtime only reads it.

An address ending in `/v1` on a `type = "ollama"` provider, as earlier releases wanted it, names the same server and keeps working.

## Use a ChatGPT plan

A person who signs in with ChatGPT can let an open-source app that runs on their own machine use their plan, with no API key. OpenAI documents this as [Sign in with ChatGPT: ChatGPT plan usage](https://developers.openai.com/siwc/token-sharing-open-source). It is a preview, and it names ChatGPT Plus and Pro as the plans that qualify.

{% callout type="warning" title="Open-source, locally run apps only" %}
OpenAI offers this route to open-source apps that run on the person's own machine. A paid product, or one hosted for its users, is not covered and needs its own agreement with OpenAI. That holds for a product built on acton-ai too.
{% /callout %}

From the CLI, run `acton-ai login chatgpt` once. At a terminal it asks which model to use and adds the provider to your config file; `--model` does the same without asking. Where the file has a dollar budget, it also needs a cap in tokens for the plan, which it asks for or takes from `--token-cap`, and it leaves the file alone without one. This is what it writes:

```toml
[providers.chatgpt]
type = "chatgpt"
model = "gpt-5.2"
```

In an application, name your app and the folder it keeps its sign-in in. Both are required: the person sees the name when they approve, and two apps must not share a folder.

```rust
use acton_ai::chatgpt::ChatGptApp;
use acton_ai::prelude::*;

let runtime = ActonAI::builder()
    .app_name("my-app")
    .provider_named("chatgpt", ProviderConfig::chatgpt_plan("gpt-5.2"))
    .chatgpt(ChatGptApp::new("My App", credential_folder))
    .launch()
    .await?;

let chatgpt = runtime.chatgpt().expect("a ChatGPT provider is configured");
if !chatgpt.status().await?.can_use_plan() {
    let sign_in = chatgpt.begin_sign_in().await?;
    open_in_browser(sign_in.url());      // yours: a button, a web view, a printed link
    let account = sign_in.finished().await?;
    println!("signed in as {:?}", account.email);
}
```

An app that keeps its providers in a configuration file asks `PlanProvider` what that file needs, and saves the changes where it keeps its own settings:

```rust
use acton_ai::chatgpt::{PlanProvider, PlanProviderChoice};

let provider = PlanProvider::of(&config);
let mut choice = PlanProviderChoice::one_of(&models_on_the_plan, "gpt-5.2")?;
if provider.needs_token_cap() {      // the config has a budget in dollars, and a plan has no price
    choice = choice.token_cap(cap_from_the_person);
}
let change = provider.change(&choice)?;   // change.changes: Vec<SettingChange>
```

Launching does not need anyone to be signed in. Until someone is, a request to that provider fails with `LLMErrorKind::SignInRequired`, and `status()` reports no account, which an app shows as "not signed in". `SessionStatus::plan_unavailable()` says why the plan cannot be used. One actor owns the tokens and renews them before they expire; a `SessionEnded` broadcast says when a sign-in can no longer be renewed.

What to know:

- The label OpenAI asks for on the button is "Continue with ChatGPT". Tell the person once, before the first request, that the app uses their ChatGPT plan: `AccountStatus::first_time` says whether that is still owed, and `mark_welcomed()` records that it was said.
- The address from `begin_sign_in` can carry a token as a hint. Open it or show it; do not log it.
- The sign-in returns to an address on `127.0.0.1`, so the browser has to run on the same machine.
- The token is sent to OpenAI's API only. A `base_url` on a ChatGPT provider is refused at launch.
- `temperature`, `top_p`, `top_k`, the penalties, `seed` and `stop_sequences` are refused by name, and `max_tokens` is not sent.
- A plan that has run out fails the request with `LLMErrorKind::PlanLimitReached`. It does not count against the provider's circuit breaker.

## Context window size

Models have very different context limits, from a few thousand tokens on a small local model to a million on current hosted ones. You do not have to set one: the runtime knows the size of models served by their own vendor, loads an [Ollama](#ollama) model with a window it can work in, and asks the server for any other, including llama.cpp, LM Studio, vLLM and OpenRouter. A model nothing is known about gets 8192 tokens and a warning in the log. So does a model loaded with too little to work in: see [A window too small to work in](/docs/conversation-management#a-window-too-small-to-work-in).

Each provider section also accepts a `context_window_tokens` field. Set it to use less than the model can hold, or when your server does not report a size. On an Ollama provider it is also the size the model is loaded with:

```toml
[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"
context_window_tokens = 32000

[providers.claude]
type = "anthropic"
model = "claude-sonnet-4-20250514"
context_window_tokens = 200000
```

When set, this value wins over the global `[context] max_tokens` and over anything the runtime finds. Leave it off to use the model's real window.

A larger window means larger requests: a long run on a one-million-token model sends far more tokens per request than it did under the old 8192 default. See [What a larger window costs](/docs/conversation-management#what-a-larger-window-costs) for how to cap it. See [Conversation management → Context window management](/docs/conversation-management#context-window-management) for full details on truncation strategy, token estimation, and opt-out.

## Rate limiting configuration

Each provider has its own rate limit, which [its models](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/providers.md#several-models-under-one-provider) share. `ollama` and `openai-compatible` have no client-side limit by default. `anthropic` and `openai` default to 50 requests per minute. All providers still honor server-reported rate limits, including HTTP 429 responses.

To cap requests for a local model, add a `rate_limit` table under its provider. Set `requests_per_minute = 0` to disable the local request cap. The TOML table requires both keys. The runtime tracks estimated tokens but only the request count controls queueing.

```toml
[providers.ollama.rate_limit]
requests_per_minute = 100
tokens_per_minute = 0
```

In Rust, use `RateLimitConfig::unlimited()` to disable the client-side limit or supply a custom budget.

```rust
use acton_ai::prelude::*;

// Custom rate limits
let rate_limit = RateLimitConfig::new(100, 0) // 100 requests per minute
    .with_max_queue_size(50);                 // Queue up to 50 when rate-limited

// Disable queueing (requests fail immediately when rate-limited)
let strict = RateLimitConfig::new(50, 40_000)
    .without_queueing();

let config = ProviderConfig::anthropic("sk-ant-...")
    .with_rate_limit(rate_limit);
```

When `queue_when_limited` is `true` (the default), requests that exceed the rate limit are queued and processed when the window resets. When `false`, they fail immediately with a rate limit error.

## Retry configuration

Failed requests are retried with exponential backoff:

```rust
use std::time::Duration;
use acton_ai::prelude::*;

let retry = RetryConfig::new(5)                              // Up to 5 retries
    .with_initial_backoff(Duration::from_secs(1))            // Start at 1 second
    .with_max_backoff(Duration::from_secs(30))               // Cap at 30 seconds
    .with_backoff_multiplier(2)                              // Double each retry
    .without_jitter();                                       // Disable random jitter

// Or disable retries entirely
let no_retry = RetryConfig::no_retries();
```

## Configuration via TOML file

Instead of hardcoding provider settings, you can load them from a TOML config file:

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .from_config()?    // Searches for config file
    .with_builtins()
    .launch()
    .await?;
```

`from_config()` searches for configuration in this order:

1. `./acton-ai.toml` (project-local, checked first)
2. `~/.config/acton-ai/config.toml` (XDG config directory)

If no config file is found, `from_config()` is a no-op. If a file exists but cannot be parsed, it returns an error.

The `acton-ai` command line holds most settings of `./acton-ai.toml` back until you agree to the file: everything but the model, limits, prompts, jobs, tools to refuse and paths inside the folder. See [A project's own file](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#a-projects-own-file). `from_config()` in the library applies the file as it is, so an application that opens folders it did not create should load the person's own file with `config::from_path` instead.

### Config file format

```toml
# Default provider when none is specified
default_provider = "ollama"

[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"
base_url = "http://localhost:11434"

[providers.claude]
type = "anthropic"
model = "claude-sonnet-4-20250514"
api_key_env = "ANTHROPIC_API_KEY"  # Read API key from environment variable

[providers.openai]
type = "openai"
model = "gpt-4o"
api_key_env = "OPENAI_API_KEY"

[providers.custom]
type = "openai-compatible"
model = "my-model"
base_url = "http://localhost:8080/v1"
```

{% callout type="warning" title="Never put API keys directly in config files" %}
Use `api_key_env` to reference environment variables instead of storing keys in plain text. The config file should be safe to commit to version control.
{% /callout %}

### Writing a first file from your own app

`acton_ai::first_model` holds what the CLI's first run is built on, for an app that wants to offer the same. It says what the machine has, asks a server for its models, and creates the file. The questions and their words are yours.

```rust
use acton_ai::first_model::{FirstModel, Notes, Starter};
use acton_ai::prelude::*;
use std::path::Path;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (_host, mut actors) = ActorHost::launch().await?;
    let first = FirstModel::start(&mut actors).await;

    let machine = first.look_around().await?;
    let model = machine.ollama.as_ref().and_then(|models| models.first());
    if let (Some(provider), Some(model)) = (machine.suggested(), model) {
        let starter = Starter::new(provider, &model.name).ok_or("no model")?;
        first.create(Path::new("my-app.toml"), &starter, Notes::default()).await?;
    }
    actors.shutdown_all().await?;
    Ok(())
}
```

- The file is created for its owner only, and a file that exists is never replaced: `create` returns `CreateError::AlreadyThere`.
- No key passes through it. `Machine` says whether a variable is set in this process, a server is asked without a key, and the file names the variable a key is read from. An app started from a desktop menu often does not get the variables of your shell.
- `ServerAddress::parse` refuses an address with a user name, a password or a query in it, because that is where a key would be.
- An app that is itself an actor can send `LookAround`, `ListModels` and `CreateStarter` to `first.handle()` and get the replies in its own mailbox.

`Choosing` is the state of the whole choice, for an app that shows it step by step. It holds what was found, which server was asked last and what it said, and how far the file is. It listens only to the server that was asked last, takes no provider whose key was not found, and writes one file for one choice. `first.chooser(&mut actors, notes)` starts an actor that holds one. Send it a `Choice` and draw its view:

```rust
let chooser = first.chooser(&mut actors, Notes::default()).await;
let mut view = chooser.view();

chooser.send(Choice::Look).await;
chooser.send(Choice::AskAt("http://localhost:8080/v1".to_string())).await;
while view.changed().await.is_ok() {
    let now = view.borrow_and_update().clone();
    // Draw `now.machine`, `now.server` and `now.writing`.
}
```

A front end that is an actor can hold a `Choosing` itself, as the CLI's first run does. `choose` returns a `Todo`, whose `send` goes to `first.handle()`. Hand the replies to `found`, `listed` and `created`.

### Loading from a specific path

```rust
// Load from a specific file
let runtime = ActonAI::builder()
    .app_name("my-app")
    .from_config_file("/etc/acton-ai/config.toml")?
    .launch()
    .await?;
```

### Merging config with programmatic settings

Config file providers are merged with any providers registered programmatically. Programmatic settings take precedence:

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .from_config()?                                          // Load from file
    .provider_named("fast", ProviderConfig::ollama("phi3"))  // Add another
    .default_provider("fast")                                // Override default
    .launch()
    .await?;
```

## Timeout configuration

Timeouts control how long to wait for a response from the LLM API:

```rust
use std::time::Duration;

// Short timeout for fast models
let config = ProviderConfig::ollama("phi3")
    .with_timeout(Duration::from_secs(30));

// Longer timeout for complex reasoning
let config = ProviderConfig::anthropic("sk-ant-...")
    .with_timeout(Duration::from_secs(300));
```

Default timeouts:
- **Anthropic and OpenAI**: 120 seconds
- **Ollama and OpenAI-compatible**: 300 seconds (local inference can be slower)

## Next steps

- [Tools and Streaming](/docs/tools-and-streaming) -- Add tools and handle streamed responses
- [The Two API Levels](/docs/two-api-levels) -- Understand the high-level and low-level APIs
- [Conversation Management](/docs/conversation-management) -- Multi-turn conversations with automatic history
