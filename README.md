# Acton AI

Acton AI is a Rust framework and CLI for building AI agents. Define tools as Rust functions or connect to a Model Context Protocol (MCP) server. Acton AI checks each tool request against your rules, runs allowed calls, and sends the results back to the model.

[Acton Reactive](https://govcraft.github.io/acton-reactive/) supervises each agent, prompt, and tool call. You can set tool timeouts, switch providers on failure, or let an [ESP32 control the agent loop](#run-the-agent-loop-on-an-esp32) while a host handles inference.

[Guides](https://govcraft.github.io/acton-ai/) · [Rust API](https://docs.rs/acton-ai/) · [Examples](https://github.com/Govcraft/acton-ai/tree/main/examples) · [CLI downloads](https://github.com/Govcraft/acton-ai/releases/latest) · [Upgrade to 0.42](https://govcraft.github.io/acton-ai/docs/upgrading-to-0-42)

## Try it locally

The [Rust](#give-an-agent-a-rust-function) and [CLI](#run-a-job-from-the-command-line) examples use [Ollama](https://ollama.com/) without an API key. If Ollama isn't running, start it with `ollama serve` in a separate terminal. Download the model once.

```sh
ollama pull qwen3:4b-instruct
```

You can also [configure Anthropic, OpenAI, or an OpenAI-compatible endpoint](https://govcraft.github.io/acton-ai/docs/providers-and-configuration).

### Give an agent a Rust function

With [stable Rust](https://rustup.rs/) installed, run `cargo new warehouse`. From the `warehouse` directory, add the dependencies.

```sh
cargo add acton-ai@0.42
cargo add tokio --features macros,rt-multi-thread
```

Replace `src/main.rs` with this example. The lookup stands in for a warehouse database.

```rust
use acton_ai::prelude::*;

/// Look up the warehouse location of a part by its part number.
#[tool]
async fn locate_part(number: String) -> Result<String, ToolError> {
    let location = match number.as_str() {
        "BX-42" => "Aisle 4, bin 12",
        _ => "Unknown part",
    };
    Ok(location.to_owned())
}

#[tokio::main]
async fn main() -> Result<(), ActonAIError> {
    let ai = ActonAI::builder()
        .app_name("warehouse")
        .ollama("qwen3:4b-instruct")
        .launch()
        .await?;

    let answer = ai
        .prompt("Where can I find part BX-42?")
        .add_tool(LocatePart)
        .collect()
        .await?;

    println!("{}", answer.text);
    ai.shutdown().await
}
```

Run the program with `cargo run`. The answer should point you to **aisle 4, bin 12**. The `#[tool]` macro generates `LocatePart` from the function's signature and doc comment. The prompt gives the model access to that one tool.

### Run a job from the command line

Download the [CLI for your platform](https://github.com/Govcraft/acton-ai/releases/latest) or run `cargo install acton-ai --locked`. Save this as `acton-ai.toml` in an empty directory.

```toml
[providers.local]
type = "ollama"
model = "qwen3:4b-instruct"
base_url = "http://127.0.0.1:11434"

[jobs.summarize]
system_prompt = "Summarize the warehouse update in one sentence."
tools = []
```

Run this command in the same directory to get a one-sentence summary.

```sh
echo "BX-42 arrived today. We put all 30 units in aisle 4, bin 12." | acton-ai run-job summarize
```

`tools = []` disables tools for this job. Omitting the setting offers the job every registered tool, but a run with nobody to ask refuses the ones that can change something unless you approve them. Name the tools a job needs in `tools` and they run. The CLI confines file and shell tools to the directory it runs in and runs shell commands in a sandbox. See [what a run may touch](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#what-a-run-may-touch). See the [CLI guide](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md) for chat, saved sessions, and jobs that return validated JSON.

Add `--record runs/` to keep a complete record of a run as JSON: every request and reply, every tool call and whether it was approved, tokens, cost, timing, and the configuration in force. See [record a run](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#record-a-run).

Add `--trajectory FILE` to write the run as an ATIF trajectory for an eval harness. The [Harbor adapter](https://github.com/Govcraft/acton-ai/tree/main/integrations/harbor) runs acton-ai on Harbor benchmarks such as Terminal-Bench.

`acton-ai eval JOB --dataset cases.jsonl` runs a job over a file of cases, checks each answer, repeats trials, compares the pass rate with an earlier run and exits nonzero on a regression. See [Evaluate a job](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#evaluate-a-job). `acton-ai case RECORD` turns the record of a run that went wrong into one of those cases.

## Run the agent loop on an ESP32

The `no_std` [acton-ai-core](https://github.com/Govcraft/acton-ai/tree/main/crates/acton-ai-core) crate lets a microcontroller approve, refuse, or delegate tool calls and decide when to stop. The host keeps the conversation, model credentials, and full tool arguments.

In the [recovery demo](https://github.com/Govcraft/acton-ai/tree/main/devices/agent), a host converts a simulated reading of 23 °C to 73.4 °F and saves the result. The reply gets lost and the host goes offline. When the controller retries, another host returns the saved result. The sensor and conversion tool each run once.

Try it without a board or Ollama. The native demo runs three replicas and a scripted model on your computer. With Rust, Bash, and Python 3 installed, run this from the repository root.

```sh
devices/agent/run.sh native
```

## Build on the examples

| To do this | Start here |
| --- | --- |
| Stream tokens or keep conversation history | [Conversations](https://govcraft.github.io/acton-ai/docs/conversation-management) and [streaming](https://govcraft.github.io/acton-ai/docs/tools-and-streaming) |
| Return a typed Rust value | [Structured output example](https://github.com/Govcraft/acton-ai/blob/main/examples/structured_output.rs) |
| Connect an MCP server | [MCP tools and event subscriptions](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/mcp.md) |
| Restrict tools and record approvals | [Tool policies and audit logs](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/tools.md) |
| Set spending limits and configure failover | [Providers and budgets](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/providers.md) |
| Survive a crash in the middle of a task | [Crash recovery example](https://github.com/Govcraft/acton-ai/blob/main/examples/crash_recovery.rs), which needs no model |
| Inspect a running agent or drain requests | [Runtime operations](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/operations.md) |
| Test an agent without a live model | [Testing guide](https://govcraft.github.io/acton-ai/docs/testing) |
| Coordinate agents with different tools | [Multi-agent example](https://github.com/Govcraft/acton-ai/blob/main/examples/multi_agent.rs) |
| Use individual libraries or embed a controller | [Standalone crates and device recovery](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/devices.md) |

## Contributing and license

See the [development setup](https://govcraft.github.io/acton-ai/docs/development-setup). Please [open an issue](https://github.com/Govcraft/acton-ai/issues) to discuss substantial changes before sending a pull request.

The [acton-ai crate](https://crates.io/crates/acton-ai) is published under the [MIT license](https://github.com/Govcraft/acton-ai/blob/main/LICENSE-MIT).

A built binary contains two crates under the [Mozilla Public License 2.0](https://www.mozilla.org/MPL/2.0/), both unchanged. Their source is on crates.io: [nucleo-matcher](https://crates.io/crates/nucleo-matcher) and [option-ext](https://crates.io/crates/option-ext).
