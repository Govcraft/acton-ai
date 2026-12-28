---
title: Getting started
---

An agentic AI framework where each agent is an actor, built in Rust.

Acton AI combines the [actor model](https://en.wikipedia.org/wiki/Actor_model) with large language models. Connect to Anthropic, OpenAI, Ollama, or another OpenAI-compatible server. Stream responses, run tools in a process sandbox, and keep a conversation across turns.

In Acton AI 0.44, every prompt, tool call and agent runs as a supervised actor, and [tools you mark as safe](/docs/tools-and-streaming) can run in parallel. See [what changed since 0.42](/docs/upgrading-to-0-44) before upgrading an existing project.

{% quick-links %}

{% quick-link title="Installation" icon="installation" href="/docs/installation" description="Add acton-ai to your project and configure your first LLM provider." /%}

{% quick-link title="Core Concepts" icon="presets" href="/docs/architecture-overview" description="Understand the actor model, kernels, agents, and how they fit together." /%}

{% quick-link title="API Reference" icon="plugins" href="/docs/api-acton-ai" description="Explore ActonAI, PromptBuilder, Conversation, and built-in tools." /%}

{% quick-link title="Guides" icon="theming" href="/docs/tools-and-streaming" description="Learn about tool use, streaming, conversations, and multi-agent collaboration." /%}

{% /quick-links %}

---

## What the chat shows you

`acton-ai chat` is an agent in your terminal, in your repository. It lets you say why an answer was right, and find out whether it will be right again.

### A turn becomes a test

After any turn, `/case` asks the model, in a request of its own, what a right answer must pass, and checks this turn's answer against it. `/case keep` adds the case to `cases.jsonl` in your workspace. You can write the check yourself: `/case {"contains": "4 tests"}`.

{% terminal name="chat-case" alt="A terminal. The person types /case after a turn. The chat shows a case named refund-test-count with the check contains 4 tests and tools_called bash, and says this turn's answer passes it. The person types /case keep and the chat says the case was added to cases.jsonl and prints the eval command that runs it." /%}

The case runs with [`eval`](/docs/running-jobs) like any other:

```shell
$ acton-ai eval chat --dataset cases.jsonl --approval auto
[1/1] refund-test-count #1: pass (4.6s)
eval chat: 1 cases x 1 trials on local (scripted-model)

  PASS  refund-test-count  1/1

1 of 1 trials passed, pass rate 100.0% (1 trials: the true rate may be as low as 21%)
tokens 18880 in, 132 out, cost $0.0586, trial time 4.6s median, 4.6s p95
```

`/case keep` prints that command. `--approval auto` is in it because the turn ran a command and `eval` has nobody to ask.

### One answer is a sample

`/again 5` runs the same turn five more times and holds each answer to the case's check. In a git repository each run works on its own copy of your files, and commands run unasked only after the sandbox has refused a test write to your real workspace. A model you pay for by the request is described first, with what the runs can cost, and starts with `/again go`.

{% terminal name="chat-again" alt="A terminal. The person types /again 5. The chat says the turn runs 5 more times, each on its own copy of the files, with tools running unasked because the sandbox refused a test write, and what it will cost. After /again go, five rows each say passed, then: 5 of 5 passed, pass rate 100.0%, 5 runs: the true rate may be as low as 57%." /%}

Five passes out of five do not make a rate of 100%. The line says how low the true rate can still be.

Outside a git repository there is no copy to make, so the runs happen in place and a call that could change something is refused. A turn that ran commands then fails its runs, and the screen says why.

### Every turn leaves a record

The line under an answer says what the turn called, what you approved, how long it took and what it cost, in dollars when your config gives the provider a price and in tokens otherwise. `/receipt` shows the rest. The record is a JSON file on your disk, with provider keys redacted, and it names the setup the turn was made with, so two turns can be compared.

{% terminal name="chat-receipt" alt="A terminal. A question about tests, two bash commands each approved by the person, and the answer. Under it one line: 2 tool calls, 2 you approved, 12 seconds, 6 cents, recorded. Then /receipt lists the turn's id, model, setup id, tools, tokens, cost against a 5 dollar cap, and the record file." /%}

### Where an answer came from

An answer can say "according to the changelog" whether or not the model opened it. When a turn searched the web or fetched a page, the chat lists the pages under the answer: which it read, and which failed to open.

{% terminal name="chat-sources" alt="A terminal. The model fetches two pages and answers that it could not confirm a change. Under the answer a Sources block lists one address as read and the other as failed to open." /%}

### What the model lost

In a long conversation a model stops seeing things without your doing anything: older messages are summarized or left out, and large tool results are dropped. `/context` leads with that, then shows what the last request carried.

{% terminal name="chat-context" alt="A terminal. The person types /context. Under the heading What the model no longer has, a row says 2 tool results were replaced by a note that the output was dropped. Below it a table lists what the last request carried: instructions, tool definitions, messages, tool results and the provider's total." /%}

These pictures were captured from the program itself, with a scripted model in place of a provider. The figures in them show the layout and are not measurements.

---

## Quick start

Here is the fastest way to go from zero to a working AI prompt. This example uses [Ollama](https://ollama.com) running locally, so no API key is needed.

### 1. Add the dependency

```bash
cargo add acton-ai
```

### 2. Create a config file

Save this as `acton-ai.toml` in your project root:

```toml
default_provider = "ollama"

[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"
base_url = "http://localhost:11434"
```

### 3. Write your first prompt

```rust
use acton_ai::prelude::*;
use std::io::Write;

#[tokio::main]
async fn main() -> Result<(), ActonAIError> {
    // Load provider settings from acton-ai.toml
    let runtime = ActonAI::builder()
        .app_name("hello-acton")
        .from_config()?
        .launch()
        .await?;

    // Send a prompt and stream tokens as they arrive
    let response = runtime
        .prompt("What is the capital of France? Answer in one sentence.")
        .system("You are a helpful assistant. Be concise.")
        .on_token(|token| {
            print!("{token}");
            std::io::stdout().flush().ok();
        })
        .collect()
        .await?;

    println!();
    println!("[{} tokens, {:?}]", response.token_count, response.stop_reason);

    runtime.shutdown().await?;
    Ok(())
}
```

Run it:

```bash
cargo run
```

{% callout type="note" title="No config file? No problem." %}
You can skip the config file entirely and configure the provider in code:

```rust
let runtime = ActonAI::builder()
    .app_name("hello-acton")
    .ollama("qwen2.5:7b")
    .launch()
    .await?;
```

See [Installation](/docs/installation) for all the ways to configure providers.
{% /callout %}

---

## Key features

### Multi-provider LLM support

Connect to Anthropic Claude, OpenAI GPT, Ollama, or any OpenAI-compatible endpoint. Register multiple providers and switch between them per-prompt:

```rust
let runtime = ActonAI::builder()
    .app_name("multi-provider")
    .provider_named("claude", ProviderConfig::anthropic("sk-ant-..."))
    .provider_named("local", ProviderConfig::ollama("qwen2.5:7b"))
    .default_provider("local")
    .launch()
    .await?;

// Uses the default provider (local Ollama)
runtime.prompt("Quick question").collect().await?;

// Uses Claude for this specific prompt
runtime.prompt("Complex reasoning task").provider("claude").collect().await?;
```

### Streaming responses

Every prompt streams tokens by default. Attach a callback to process them as they arrive:

```rust
runtime
    .prompt("Explain the actor model")
    .on_token(|token| print!("{token}"))
    .collect()
    .await?;
```

### Built-in tools

Give your agents the ability to read files, run shell commands, search with glob and grep, fetch URLs, and more -- all with a single method call:

```rust
let runtime = ActonAI::builder()
    .app_name("tool-user")
    .from_config()?
    .with_builtins()   // enables read_file, bash, glob, grep, etc.
    .launch()
    .await?;

runtime
    .prompt("List all Rust source files in this project and count the lines")
    .collect()
    .await?;
```

### Multi-turn conversations

The `Conversation` API handles history management automatically. Each call to `send()` appends both the user message and the assistant response to the conversation history:

```rust
let conv = runtime.conversation()
    .system("You are a helpful Rust tutor.")
    .build()
    .await;

let r1 = conv.send("What is ownership in Rust?").await?;
println!("{}", r1.text);

// The conversation remembers the previous exchange
let r2 = conv.send("How does borrowing relate to that?").await?;
println!("{}", r2.text);
```

Or launch an interactive terminal chat in five lines:

```rust
ActonAI::builder()
    .app_name("chat")
    .from_config()?
    .with_builtins()
    .launch()
    .await?
    .conversation()
    .run_chat()
    .await
```

### Sandboxed tool execution

Sandboxed tool calls run in a subprocess with rlimits and a wall-clock timeout. On Linux (kernel 5.13+) the child additionally installs a best-effort `landlock` + `seccomp` filter before running the tool. No hypervisor required; works on Linux, macOS, and Windows.

```rust
let runtime = ActonAI::builder()
    .app_name("sandboxed")
    .from_config()?
    .with_builtins()
    .with_process_sandbox()   // Isolate sandboxed tools in a subprocess
    .launch()
    .await?;
```

---

## Next steps

- [Installation](/docs/installation) -- add acton-ai to your project and set up providers
- [Providers and Configuration](/docs/providers-and-configuration) -- deep dive into multi-provider setup and config files
- [Tools and Streaming](/docs/tools-and-streaming) -- understand tool use and streaming responses
- [Conversation Management](/docs/conversation-management) -- multi-turn conversations and history
- [Architecture Overview](/docs/architecture-overview) -- how actors, kernels, and agents work together
