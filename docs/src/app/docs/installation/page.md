---
title: Installation
---

Install the CLI to run jobs from a terminal, or add the library to a Rust project. For an existing project, see [Upgrading to 0.44](/docs/upgrading-to-0-44).

## Prerequisites

Use a current stable [Rust toolchain](https://rustup.rs) and choose a model provider. Ollama can serve models locally. Anthropic and OpenAI require an API key. You can also connect to a server that supports OpenAI chat completions.

## Install the CLI

```bash
cargo install acton-ai --version 0.44.2
acton-ai --version
```

### Download a Linux binary

From version 0.44.0, each [release](https://github.com/Govcraft/acton-ai/releases) has static binaries that run on any Linux distribution and in any container image, with nothing to install first. Use `x86_64` or `aarch64` for your machine.

```bash
version=0.44.2
name="acton-ai-${version}-$(uname -m)-unknown-linux-musl"
curl -fsSL "https://github.com/Govcraft/acton-ai/releases/download/v${version}/${name}.tar.gz" | tar -xz
"./${name}/acton-ai" --version
```

- The archives named `linux-gnu` need glibc 2.39 or newer, as in Ubuntu 24.04 and Debian 13.
- The `bash` tool runs commands with `bash`. Alpine images don't include it, so add it there with `apk add bash`.
- The static binaries look up host names through DNS and `/etc/hosts` only. A name that your system finds another way, such as a `.local` name, needs an entry in `/etc/hosts` or the `linux-gnu` binary.

## Install the CLI skill

The [Acton AI skill](https://github.com/Govcraft/acton-ai/tree/main/skills/acton-ai) teaches a coding agent to run jobs, choose providers and check results. Each [platform archive](https://github.com/Govcraft/acton-ai/releases) includes the skill beside the CLI. Keep the references and starter files with `SKILL.md`.

For Codex, run these commands from an unpacked archive or repository root with `acton-ai` on your path.

```bash
mkdir -p "$HOME/.codex/skills"
cp -R skills/acton-ai "$HOME/.codex/skills/"
```

Start a new session and ask `$acton-ai` to run the starter jobs with your provider. The [upgrade guide](/docs/upgrading-to-0-40#run-a-job-with-a-prompt-and-schema-on-disk) also walks through the judge job step by step.

For [tool proposals and per-call settings](/docs/running-jobs), use the CLI and skill from version 0.41.0 or later. Check `acton-ai run-job --help` for `--tools`, `--seed` and `--set`.

## Add the library

```bash
cargo add acton-ai@0.44.2
cargo add tokio --features macros,rt-multi-thread
```

The examples use Tokio's `#[tokio::main]` macro to start the async runtime.

## Feature flags

| Feature | Default | Purpose |
| --- | --- | --- |
| `sandbox-hardening` | on | Apply Landlock and seccomp to sandbox subprocesses on Linux. The process sandbox requires no hypervisor. |
| `derive` | on | Define a tool with the `#[tool]` macro. |
| `otel` | on | Export telemetry over OTLP. |
| `ipc` | on | Inspect and control the runtime on Unix. |
| `pictures` | on | Take a picture that was copied, also as BMP, TIFF or bare pixels, and read the pictures that an answer names (`acton_ai::pictures`). Attaching a picture from a file needs no feature. |
| `tls-ring` | on | Use rustls with ring for HTTPS. |
| `fips` | off | Use the AWS-LC provider in a release build with default features disabled. |

To keep HTTPS and disable the other default features, use this dependency declaration.

```toml
[dependencies]
acton-ai = { version = "0.44", default-features = false, features = ["tls-ring"] }
```

## Provider setup

Acton AI supports four provider types out of the box. You can configure them in a config file, in code, or with a combination of both.

Without a provider, `launch()` fails with "no LLM provider configured". In code, name one with `ollama()`, `anthropic()`, `openai()` or `provider()`, as below, or read the config file with `from_config()`.

An error's text names the setting in the config file that helps. If you set everything up in code, print the advice for code beside it:

```rust
let runtime = match ActonAI::builder().app_name("my-app").launch().await {
    Ok(runtime) => runtime,
    Err(error) => {
        eprintln!("{}", error.problem());
        if let Some(advice) = error.advice().in_code {
            eprintln!("{advice}"); // the functions to call
        }
        return Err(error);
    }
};
```

See [Error handling](/docs/error-handling#advice-in-words) for the other parts of an error.

### Ollama (local, no API key)

[Ollama](https://ollama.com) runs models locally. Install it, pull a model, and you are ready:

```bash
# Install Ollama (macOS/Linux)
curl -fsSL https://ollama.com/install.sh | sh

# Pull a model
ollama pull qwen2.5:7b
```

Then configure acton-ai to use it:

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen2.5:7b")
    .launch()
    .await?;
```

If Ollama runs on a different host or port:

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama_at("http://192.168.1.100:11434", "qwen2.5:7b")
    .launch()
    .await?;
```

### Anthropic Claude

Set the `ANTHROPIC_API_KEY` environment variable, then:

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .anthropic(std::env::var("ANTHROPIC_API_KEY").unwrap())
    .launch()
    .await?;
```

Or specify a particular model:

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .anthropic_model(
        std::env::var("ANTHROPIC_API_KEY").unwrap(),
        "claude-sonnet-4-20250514",
    )
    .launch()
    .await?;
```

### OpenAI

Set the `OPENAI_API_KEY` environment variable, then:

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .openai(std::env::var("OPENAI_API_KEY").unwrap())
    .launch()
    .await?;
```

### OpenAI-compatible endpoints

Any endpoint that speaks the OpenAI chat completions protocol works:

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .provider(
        ProviderConfig::openai_compatible("http://localhost:8080/v1", "my-model")
    )
    .launch()
    .await?;
```

---

## Configuration file

For most projects, a config file is the preferred way to manage providers. It keeps API keys out of source code and lets you switch models without recompiling.

### File format

Configuration uses TOML. Here is a full example:

```toml
# Which provider to use when none is specified
default_provider = "ollama"

# --- Providers ---

[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"
base_url = "http://localhost:11434"
timeout_secs = 300

# Optional. Ollama and OpenAI-compatible providers have no client-side cap by default.
# [providers.ollama.rate_limit]
# requests_per_minute = 100
# tokens_per_minute = 0

[providers.claude]
type = "anthropic"
model = "claude-sonnet-4-20250514"
api_key_env = "ANTHROPIC_API_KEY"

[providers.fast]
type = "openai"
model = "gpt-4o-mini"
api_key_env = "OPENAI_API_KEY"

# --- Sandbox (optional) ---

[sandbox]
hardening = "besteffort"

[sandbox.limits]
max_execution_ms = 30000
max_memory_mb = 256
```

### Provider fields

Each `[providers.<name>]` section supports these fields:

| Field | Required | Description |
| --- | --- | --- |
| `type` | yes | Choose `"anthropic"`, `"openai"`, `"ollama"`, or `"openai-compatible"`. |
| `model` | yes | Model identifier (e.g., `"claude-sonnet-4-20250514"`, `"gpt-4o"`, `"qwen2.5:7b"`). |
| `api_key_env` | no | Name of the environment variable holding the API key. Recommended over `api_key`. |
| `api_key_file` | no | Path to a file containing the API key. |
| `api_key` | no | Direct API key value. Discouraged -- use `api_key_env` instead. |
| `base_url` | no | Overrides the endpoint. Ollama defaults to `http://localhost:11434` and OpenAI-compatible providers default to `http://localhost:8080/v1`. |
| `timeout_secs` | no | Request timeout in seconds. Defaults to 120 for cloud providers, 300 for local. |
| `max_tokens` | no | Maximum tokens to generate per response. Defaults to 4096. |
| `top_k` | no | Sample from the most likely k tokens. OpenAI omits this field. |
| `reasoning_effort` | no | How much the model reasons, on a model that takes the setting. |
| `api` | no | Which of OpenAI's [two APIs](/docs/providers-and-configuration#responses-or-chat-completions) an `openai` provider uses, `"responses"` or `"chat-completions"`. Defaults to Responses at OpenAI's own address and Chat Completions elsewhere. |
| `reasoning_field` | no | Send the model's reasoning back in this field. Some OpenAI-compatible providers [need it](/docs/providers-and-configuration#sending-reasoning-back). |
| `rate_limit` | no | Set a request cap. Ollama and OpenAI-compatible providers default to unlimited. |

See [Providers and Configuration](/docs/providers-and-configuration) for sampling levels, limits and per-prompt overrides.

### API key resolution order

When resolving the API key for a provider, acton-ai checks in this order:

1. The environment variable named in `api_key_env`
2. The standard environment variable for the provider type (`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`)
3. The trimmed contents of `api_key_file`
4. The `api_key` field in the config file
5. Empty string (appropriate for Ollama and other local providers)

{% callout type="warning" title="Never commit API keys" %}
Always use `api_key_env` to reference an environment variable rather than putting keys directly in your config file. If you must use `api_key`, make sure your config file is in `.gitignore`.
{% /callout %}

### Search paths

When you call `from_config()`, acton-ai looks for config files in this order:

1. **`./acton-ai.toml`** -- project-local config (checked first)
2. **`~/.config/acton-ai/config.toml`** -- XDG user config directory

The first file found wins. If no config file is found, `from_config()` returns an empty configuration (no error). If a file is found but contains invalid TOML, it returns an error.

You can also load from a specific path:

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .from_config_file("/etc/acton-ai/config.toml")?
    .launch()
    .await?;
```

### Loading config in code

```rust
use acton_ai::prelude::*;

// Load from acton-ai.toml or ~/.config/acton-ai/config.toml
let runtime = ActonAI::builder()
    .app_name("my-app")
    .from_config()?
    .launch()
    .await?;
```

You can combine config-file providers with programmatic ones. Providers registered in code are merged with those from the config file:

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .from_config()?                           // load ollama, claude from file
    .provider_named("custom",                 // add another in code
        ProviderConfig::openai_compatible("http://localhost:8080/v1", "my-model")
    )
    .default_provider("custom")               // override the file's default
    .launch()
    .await?;
```

---

## Environment variables

| Variable | Used by | Description |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | Anthropic provider | API key for Claude models. Checked automatically when provider type is `"anthropic"`. |
| `OPENAI_API_KEY` | OpenAI provider | API key for GPT models. Checked automatically when provider type is `"openai"`. |
| `RUST_LOG` | Logging | Controls log level via `tracing-subscriber`'s env filter (e.g., `RUST_LOG=acton_ai=debug`). |

You can also define custom environment variable names per provider using the `api_key_env` config field. For example, `api_key_env = "MY_CUSTOM_KEY"` tells acton-ai to read the key from `$MY_CUSTOM_KEY`.

---

## Verifying your setup

Here is a minimal program to verify everything works:

```rust
use acton_ai::prelude::*;

#[tokio::main]
async fn main() -> Result<(), ActonAIError> {
    let runtime = ActonAI::builder()
        .app_name("verify-setup")
        .from_config()?
        .launch()
        .await?;

    let response = runtime
        .prompt("Say hello in exactly three words.")
        .collect()
        .await?;

    println!("Response: {}", response.text);
    println!("Tokens: {}", response.usage.total_tokens());

    runtime.shutdown().await?;
    Ok(())
}
```

```bash
cargo run
```

If you see a response, your provider is configured correctly.

---

## Next steps

- [Providers and Configuration](/docs/providers-and-configuration) -- rate limiting, timeouts, and multi-provider patterns
- [Tools and Streaming](/docs/tools-and-streaming) -- enable built-in tools and handle streaming responses
- [Conversation Management](/docs/conversation-management) -- multi-turn conversations with automatic history
- [Architecture Overview](/docs/architecture-overview) -- understand the actor-based runtime
