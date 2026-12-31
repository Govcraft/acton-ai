# Acton AI

**See how often your agent is right.** One good answer proves little. Acton AI runs the same turn again, holds every answer to your checks, and gives a pass rate that says how far off it can still be. Keep a turn as a test case, and [`acton-ai eval`](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#evaluate-a-job) can fail your build when a new prompt or model does worse.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Govcraft/acton-ai/main/docs/public/chat/chat-again-light.png">
  <img src="https://raw.githubusercontent.com/Govcraft/acton-ai/main/docs/public/chat/chat-again-dark.png" alt="A terminal. The person types /again 5. The chat says the turn runs 5 more times, each on its own copy of the files, with tools running unasked because the sandbox refused a test write, and what it will cost. After /again go, five rows each say passed, then: 5 of 5 passed, pass rate 100.0%, 5 runs: the true rate may be as low as 57%." width="760">
</picture>

```sh
cargo install acton-ai --locked
acton-ai chat
```

The first run sets up a provider with you: Anthropic, OpenAI, your ChatGPT plan, Ollama, or any server that speaks OpenAI's API. There are also [builds for Linux, macOS and Windows](https://github.com/Govcraft/acton-ai/releases/latest).

Acton AI is an agent in your terminal and a Rust framework, on one engine. Define tools as Rust functions or connect Model Context Protocol (MCP) servers. Each tool call is checked against your rules, and every run can leave a record of what the model was sent, what its tools did and what it cost. [Acton Reactive](https://govcraft.github.io/acton-reactive/) actors supervise each agent, prompt and tool call.

Prefer a window? [Acton AI Desktop](https://github.com/Govcraft/acton-ai-desktop) is an early version of an app on the same engine.

[Guides](https://govcraft.github.io/acton-ai/) · [Rust API](https://docs.rs/acton-ai/) · [Examples](https://github.com/Govcraft/acton-ai/tree/main/examples) · [CLI reference](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md) · [CLI downloads](https://github.com/Govcraft/acton-ai/releases/latest) · [Desktop app](https://github.com/Govcraft/acton-ai-desktop) · [Upgrade to 0.44](https://govcraft.github.io/acton-ai/docs/upgrading-to-0-44)

<sub>The reference on `main` describes the newest source, which is ahead of the latest release. Comparing several models in one `eval`, and projects whose agents work on tasks side by side, are in the source and not released yet.</sub>

## What the chat shows you

`acton-ai chat` works in your repository. It is built for the engineer who has to say why an answer was right, and whether it will be right again.

**A turn becomes a test.** After any turn, `/case` asks the model what a right answer must pass and checks this turn's answer against it. `/case keep` adds it to `cases.jsonl`, and `acton-ai eval chat --dataset cases.jsonl --approval auto` runs it like any other eval.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Govcraft/acton-ai/main/docs/public/chat/chat-case-light.png">
  <img src="https://raw.githubusercontent.com/Govcraft/acton-ai/main/docs/public/chat/chat-case-dark.png" alt="A terminal. The person types /case after a turn. The chat shows a case named refund-test-count with the check contains 4 tests and tools_called bash, and says this turn's answer passes it. The person types /case keep and the chat says the case was added to cases.jsonl and prints the eval command that runs it." width="760">
</picture>

**One answer is a sample.** `/again 5` runs the same turn five more times and holds every answer to the check. In a git repository each run works on its own copy of your files. The pass rate comes with how far off it can still be after that many runs. The picture at the top is one such run.

**Every turn leaves a record.** The line under an answer says what the turn called, what you approved, how long it took and what it cost, in dollars when your config gives the provider a price and in tokens otherwise. `/receipt` shows the rest, and the record is a JSON file on your disk.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Govcraft/acton-ai/main/docs/public/chat/chat-receipt-light.png">
  <img src="https://raw.githubusercontent.com/Govcraft/acton-ai/main/docs/public/chat/chat-receipt-dark.png" alt="A terminal. A question about tests, two bash commands each approved by the person, and the answer. Under it one line: 2 tool calls, 2 you approved, 12 seconds, 6 cents, recorded. Then /receipt lists the turn's id, model, setup id, tools, tokens, cost against a 5 dollar cap, and the record file." width="760">
</picture>

<sub>These pictures and the one at the top are captured from the program itself, with a scripted model in place of a provider. The figures show the layout and are not measurements.</sub>

The chat also lists [the pages an answer drew on](https://govcraft.github.io/acton-ai/#where-an-answer-came-from) and shows [what the model no longer has](https://govcraft.github.io/acton-ai/#what-the-model-lost) in a long conversation.

## Try it locally

The [Rust](#give-an-agent-a-rust-function) and [CLI](#run-a-job-from-the-command-line) examples use [Ollama](https://ollama.com/) without an API key. If Ollama isn't running, start it with `ollama serve` in a separate terminal. Download the model once.

```sh
ollama pull qwen3:4b-instruct
```

You can also [configure Anthropic, OpenAI, or an OpenAI-compatible endpoint](https://govcraft.github.io/acton-ai/docs/providers-and-configuration).

### Give an agent a Rust function

With [stable Rust](https://rustup.rs/) installed, run `cargo new warehouse`. From the `warehouse` directory, add the dependencies.

```sh
cargo add acton-ai@0.44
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

[CONTRIBUTING.md](https://github.com/Govcraft/acton-ai/blob/main/CONTRIBUTING.md) says how to build and test, and what a pull request needs. Report a security problem [privately](https://github.com/Govcraft/acton-ai/blob/main/SECURITY.md).

Acton AI is under the [MIT license](https://github.com/Govcraft/acton-ai/blob/main/LICENSE-MIT).

A built binary contains two crates under the [Mozilla Public License 2.0](https://www.mozilla.org/MPL/2.0/), both unchanged. Their source is on crates.io: [nucleo-matcher](https://crates.io/crates/nucleo-matcher) and [option-ext](https://crates.io/crates/option-ext).
