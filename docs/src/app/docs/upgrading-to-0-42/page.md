---
title: Upgrading to 0.42
---

Acton AI 0.42.0 runs each prompt, tool call and agent as a supervised actor on Acton Reactive 11. If you only use the CLI or `ActonAI`, `prompt()` and `conversation()`, your code should compile unchanged. Review the sections below if you build a `ToolDefinition` by hand, start this crate's actors yourself, or use `Agent`.

## Update Rust dependencies

Run the command for each crate your project uses directly.

```bash
cargo add acton-ai@0.42.0
cargo add acton-llm@0.4.0
cargo add acton-inference-accounting@0.4.0
cargo add acton-audit@0.2.0
cargo add acton-reactive@11.1.0
```

Update them together. `acton-inference-accounting` shares `Usage` with `acton-llm`, and `acton-audit` now exposes identifiers from `mti` 2. If you use the CLI alone, install it with `cargo install acton-ai --version 0.42.0`.

## Add `parallel` to tool definitions

`ToolDefinition` has a new field. Code that names every field can add `parallel: false`, or call `ToolDefinition::new()` so that later fields need no change. Tools defined with `#[tool]` need no changes.

If you build `ActonAIDefaults` by naming every field, add `tool_timeout_secs: None` as well.

A tool runs alone unless you mark it. Set `.parallel()` or `#[tool(parallel)]` on a tool whose calls are safe to overlap with other calls. See [Tools and Streaming](/docs/tools-and-streaming) for the rules.

## Start actors with `ActorHost`

Skip this section if you launch with `ActonAI::builder()`.

Acton Reactive 11 schedules actors on its own threads. A provider or memory store started from `ActonApp::launch_async()` has no Tokio runtime to reach the network with. Launch an `ActorHost` instead and keep it for as long as the actors run.

```rust
use acton_ai::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (_host, mut runtime) = ActorHost::launch().await?;
    let provider = LLMProvider::spawn(
        &mut runtime,
        "default",
        ProviderConfig::ollama("qwen2.5:7b"),
    )
    .await;
    // Send requests to `provider` here.
    runtime.shutdown_all().await?;
    Ok(())
}
```

Bind the host to a name such as `_host`. A bare `_` drops it at once and stops the actors. Import `tokio` as a direct dependency, because the Acton prelude no longer re-exports it.

## Create and prompt agents

`Agent::create` takes a launched `ActonAI` and an `AgentConfig`. The runtime decides which tools exist, and the config names the ones this agent can use. Creating an agent fails if it names a tool the runtime lacks.

```rust
use acton_ai::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = ActonAI::builder()
        .app_name("my-app")
        .ollama("qwen2.5:7b")
        .with_builtin_tools(&["calculate"])
        .launch()
        .await?;

    let config = AgentConfig::new("You do arithmetic.").with_tools(&["calculate"]);
    let agent = Agent::create(&runtime, config)?.start().await;

    let answer = agent.ask(UserPrompt::new("What is 15% of 80?")).await?;
    println!("{}", answer.result?.text);

    runtime.shutdown().await?;
    Ok(())
}
```

| Before 0.42 | Now |
| --- | --- |
| `Agent::create(&mut runtime)` followed by `InitAgent` | `Agent::create(&runtime, config)` |
| `RegisterToolActors` and the `*ToolActor` types | Name tools in `AgentConfig`. Register your own with `with_tool` on the builder. |
| Subscribe to stream messages to read an answer | Handle the `AgentAnswer` sent in reply to `UserPrompt` |
| Public fields on `Agent` | Its state is private. Set it through `AgentConfig` and read results from `AgentAnswer`. |
| `ToolActor` and `ToolExecutorAsync` | Implement `ToolExecutorTrait`, or pass a closure to `with_tool`. |

An agent's turns follow the runtime's approval policy, budgets, audit trail and sandbox. The old tool actors ran outside the approval policy and the audit trail, so a call that used to run may now need approval.

## Check changed behavior

- Shutting down stops a running tool. Await any result you need before you call `shutdown()`.
- Dropping a `Conversation::send()` future stops its turn, and dropping a prompt closes its provider request.
- `ask` waits for a limited time. Use `ask_with_timeout` for agent prompts that take longer.
- Built-in tools that only read or compute can overlap. Results still reach the model in the order it asked, and nothing overlaps under a strict audit trail.
- The `calculate` tool returns the same results with different error text.

See the [changelog](https://github.com/Govcraft/acton-ai/blob/main/CHANGELOG.md) for every addition and fix.
