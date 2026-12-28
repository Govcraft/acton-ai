---
title: Architecture Overview
---

Acton-ai is an agentic AI framework where each agent is an actor. This page describes the system architecture, module responsibilities, and how data flows through the system.

---

## Design philosophy

The framework is built on three principles:

1. **Actor ownership.** [Acton Reactive 12](https://govcraft.github.io/acton-reactive/) manages the lifetimes and mailboxes of providers, turns, tool calls, conversations, agents and the memory store.

2. **Two API levels.** A high-level facade (`ActonAI`) hides actor plumbing for common use cases. The low-level API exposes the full actor system for advanced scenarios. Both levels are first-class citizens.

3. **Streaming.** A shared collector subscribes to the broker at launch. It routes each event by correlation ID to the prompt that requested it.

---

## High-level architecture

```text
ActonAI
  +-- PromptBuilder and Conversation
  +-- portable::RoundHost <--> acton-ai-core::Turn on a device
  +-- ActorRuntime
  |     +-- StreamCollector shared across rounds and prompts
  |     +-- LLMProvider per configured provider
  |     +-- CostAccountant
  |     +-- MCP supervision and persistence when configured
  +-- Tool definitions, executors and policy
```

## Device-controlled turns

The standalone `acton-ai-core` crate works without `std` or an allocator.
Its `Turn` owns the order of operations. It can cancel, enforce round and
call limits, refuse a proposal, run a local tool or delegate it to a host.
The application supplies the turn key, storage, transport and device policy.

`acton_ai::portable::RoundHost` retains the prompt, full JSON arguments and
model answer. Bind each tool to a stable numeric code and a function that
projects validated JSON onto a signed 32-bit input. For local tools that
input must completely describe the action. A delegated tool can use the
original JSON, so check every additional field before approving it.

1. Commit each 44-byte `Save` image. Only the matching acknowledgement
   can issue a local `Execution` permit.
2. Route each 33-byte `Request` over an authenticated channel to one host
   writer per turn. Its 40-byte `Response` echoes the entire request.
3. On `Review`, check the code and argument against current device policy.
   Hosted calls also pass through Acton AI's tool approval, timeout and
   audit paths. A host approval hook cannot substitute new arguments.
4. On `Finished(Stop::Answered)`, read the answer from `RoundHost::answer`.

Use `handle_durable` to atomically persist a host image before dispatch
and again before acknowledging a result. The image includes unredacted
history. Restore the latest image on each peer and prevent rollback.
An interrupted, unsafe tool reports uncertainty. An interrupted inference
requires explicit approval to risk a second charge. Duplicate completed
requests replay the original receipt.

The [device turn example](https://github.com/Govcraft/acton-ai/blob/main/examples/device_turn.rs)
simulates a lost reply and two restarts with RAM journals. Run
`cargo nextest run -p acton-ai --test portable` for a scripted provider.

### Resume after a device reset and a primary change

The `devices/agent` workspace connects the same decision loop to
Acton Reactive 12. The board samples a simulated thermometer, delegates
a conversion and asks a single logical host actor for each step. The
gateway drops the committed reply and the primary process exits. The
two survivors elect a successor. Its supervisor restores the worker
from the replicated journal and confirms a quorum write before exporting
the same URI. The board retries its original request and receives the
saved result. The sensor and conversion run once each.

Run these commands from the Acton AI root. Cargo resolves
[Acton Reactive 12](https://govcraft.github.io/acton-reactive/)
from crates.io.

```sh
devices/agent/run.sh test
devices/agent/run.sh native
```

The default provider is scripted. To use a local tool-capable model,
set `ACTON_AGENT_MODEL` to its name and `ACTON_AGENT_PORT` to the port
of its OpenAI-compatible endpoint on `127.0.0.1`. The model runs on
the gateway machine. Each worker reaches it through a pinned Acton actor.

The native run restarts the controller from a RAM journal.
`devices/agent/run.sh emulate` boots the ESP32-C6 firmware, resets the
chip, provisions a new authenticated channel and recovers from a two-bank
flash journal. The three TLS voters run in separate processes. To put
them on three authorized Linux hosts, set `ACTON_AGENT_VOTERS` to
three comma-separated Tailscale host names and run
`devices/agent/run.sh tailnet native`. See the
[device guide](https://github.com/Govcraft/acton-ai/tree/main/devices/agent)
for SSH and binary compatibility checks, the classic ESP32 partition
layout and hardware test results.

The test stops a voter process while the gateway and model keep running.
It deletes the test journals on exit. A production deployment also needs
persistent voter identities, retained journals, a plan to replace failed
replicas and recovery for the gateway and model service.

---

## Module organization

The crate is organized into the following modules. Each module maps to a directory under `src/` (or a single file for simpler modules).

### `facade` (`src/facade.rs`)

The high-level entry point. A single file containing `ActonAI` and `ActonAIBuilder`, which wrap the actor runtime, named LLM providers, and built-in tools behind a clean builder-pattern API. The facade is `Clone + Send + 'static` thanks to internal `Arc` sharing.

Key types:
- `ActonAI` -- the runtime handle returned by `ActonAIBuilder::launch()`
- `ActonAIBuilder` -- configures providers, builtins, and sandbox before launch
- `DEFAULT_PROVIDER_NAME` -- the name used for single-provider setups (`"default"`)

### `agent` (`src/agent/`)

Individual AI agents. Each agent is an actor with its own conversation history, state, tools and delegation tracker. It runs every `UserPrompt` as a turn, exactly as `ActonAI::prompt()` does, and replies with an `AgentAnswer`. The turn runs outside the agent's mailbox, so the agent can still report its status, cancel or stop.

Key types:
- `Agent` -- the agent actor
- `AgentConfig` -- agent configuration (system prompt, name, tools)
- `AgentState` -- what the agent is doing (Idle, Thinking, Executing, etc.)
- `DelegationTracker` -- tracks delegated and incoming tasks for multi-agent workflows

### `llm` (`src/llm/`)

The provider actor manages request limits, queueing, retries and streaming. The [acton-llm](https://docs.rs/acton-llm) crate implements the Anthropic and OpenAI-compatible HTTP clients. The [acton-inference-accounting](https://docs.rs/acton-inference-accounting) crate prices usage and checks spending limits.

Key types:
- `LLMProvider` -- the provider actor
- `LLMClient` -- trait (`Send + Sync + Debug`) abstracting provider-specific API calls
- `AnthropicClient`, `OpenAIClient` -- concrete implementations of `LLMClient`
- `ProviderConfig` -- model, API key, base URL, rate limits, timeouts
- `ProviderType` -- enum distinguishing Anthropic from OpenAI-compatible
- `LLMClientResponse` carries the answer in `content` and any provider-supplied reasoning in `reasoning`
- `LLMStreamEvent` distinguishes answer tokens, reasoning, tool calls, start, end, and error events
- `StreamAccumulator` -- accumulates streaming tokens into complete responses

### `tools` (`src/tools/`)

The tool system. Provides infrastructure for tool registration, execution, and sandboxing. Tools can be registered runtime-wide (via `ActonAIBuilder::with_tool`), per conversation or per prompt. An agent picks its tools by name from the runtime's.

Key submodules:
- `builtins/` -- pre-built tools (read_file, write_file, edit_file, list_directory, glob, grep, bash, calculate, web_fetch, web_search, latest_release, get_context_remaining, update_plan)
- `sandbox/` -- `Sandbox`/`SandboxFactory` traits plus the `process/` implementation (re-exec + rlimits + optional landlock/seccomp). See [Process Sandbox](/docs/sandbox).
- `security/` -- path validation and sanitization (`PathValidator`)
- `definition.rs` -- `ToolConfig`, `ToolExecutorTrait`, and boxed executor types

Key types:
- `ToolDefinition` -- JSON schema describing a tool's name, description, and parameters
- `ToolConfig` -- tool definition plus executor
- `ToolExecutorTrait` -- trait for implementing custom tool execution
- `BuiltinTools` -- collection of pre-built tools

### `memory` (`src/memory/`)

Persistence and context window management. The `MemoryStore` actor handles all database operations asynchronously using libSQL (Turso's SQLite fork). Supports storing agent state snapshots, conversation histories, and semantic memories with optional vector embeddings.

Key types:
- `MemoryStore` -- the persistence actor
- `FactStore` -- the actor that keeps what is known about projects, in a file several applications share
- `ProjectMemory` -- the actor that knows what one chat's model was told of a project's facts
- `PersistenceConfig` -- database connection configuration
- `Memory`, `ScoredMemory` -- memory entries with optional embeddings
- `EmbeddingProvider` -- trait for embedding generation services
- `ContextWindow`, `ContextWindowConfig` -- context window management and truncation strategies
- `AgentStateSnapshot` -- serializable agent state for persistence

### `conversation` (`src/conversation.rs`)

Actor-backed conversation handle for multi-turn interactions. `Conversation` is `Clone + Send + 'static` with all methods taking `&self`. A `ConversationActor` owns the history internally, and the mailbox serializes sends -- no mutexes needed.

Key types:
- `Conversation` -- the public handle
- `ConversationBuilder` -- configures system prompt, history restoration, exit tool
- `ChatConfig` -- configuration for the interactive chat loop (`user_prompt`, `assistant_prompt`, `map_input`)
- `StreamToken` -- individual streaming token message

### `code` (`src/code.rs`)

What each part of a line of code is, for a front end that colours the code in an answer. `CodeBlock::of("rust")` reads a block by the label of its fence, and each line gives `Part`s with a `Kind`, such as `Keyword` or `Comment`, and their place in it. The front end picks the colours. A line that is still arriving is read only as far as nothing can change it.

### `plain_math` (`src/plain_math.rs`)

Simple math in a model's answer as plain characters, for a front end that draws Markdown and no formulas: `plain(r"$32^\circ\text{F}$")` is `32°F`. It gives Markdown back, and leaves a formula it can't write whole as it was. Use it when an answer is shown, not on what is saved or sent. For a line that is still arriving, `settled` says how much of it can be shown and never changes.

### `shell` (`src/shell.rs`)

Commands the person runs themselves from a chat, such as the CLI's `!git status`. The `Shell` actor owns the one command that is running and reports to the front end's actor. It draws nothing.

Key types:
- `Shell`, `ShellOptions` -- starts the actor, one for each chat
- `RunCommand`, `StopCommand`, `OutputShown` -- what a front end sends
- `CommandStarted`, `CommandPrinted`, `CommandEnded` -- what it is sent
- `OutputLine`, `OutputSpan`, `Paint` -- output as text and colours, with every other terminal instruction left out

### `prompt` (`src/prompt.rs`)

The fluent `PromptBuilder` API for constructing single LLM requests. Supports system prompts, message history, tool definitions, streaming callbacks, and provider selection. The builder pattern makes it easy to construct complex requests step by step.

### `messages` (`src/messages/`)

All actor message types used throughout the framework. Contains `mod.rs` and `types.rs`. Messages are the currency of communication between actors. They implement the `ActonMessage` trait via the `#[acton_message]` derive macro, which requires `Any + Send + Sync + Debug + Clone + 'static`.

### `error` (`src/error.rs`)

The error type hierarchy. See the [Code Standards](/docs/code-standards) page for details on the error handling patterns.

### `types` (`src/types/`)

Core newtypes providing strong typing for identifiers. Each type has its own file: `AgentId`, `ConversationId`, `CorrelationId`, `MemoryId`, `MessageId`, `TaskId`, and `ToolName`. All implement `Clone`, `Debug`, `PartialEq`, `Eq`, `Hash`, `Serialize`, and `Deserialize` with validation on construction.

---

## Actor hierarchy

`ActonAI::builder().launch()` starts the runtime and its configured providers. Applications using the low-level API can also launch agents. Each agent supervises its own tool actors. When enabled, the process sandbox creates a child process on demand for each sandboxed tool call.

---

## Message flow: prompt to response

Here is how a typical `runtime.prompt("Hello").collect().await` flows through the system:

### 1. PromptBuilder constructs the request

The `PromptBuilder` (returned by `ActonAI::prompt()`) assembles a `LLMRequest` message containing:
- The user message
- An optional system prompt
- Conversation history (if provided via `.messages()`)
- Tool definitions (if builtins or custom tools are configured)
- A unique `CorrelationId` for tracking this request through the system

### 2. The prompt registers a round

At launch, the runtime subscribes one `StreamCollector` actor to `LLMStreamStart`, `LLMStreamToken`, `LLMStreamToolCall` and `LLMStreamEnd`. Each prompt registers a new `CorrelationId` before dispatch. The collector tracks active rounds independently, so concurrent prompts can share the subscription.

### 3. The provider decides when to dispatch

The provider actor owns request admission, including its rate limit, queue and backoff state. It uses scheduled messages to revisit queued requests. The actor tracks HTTP work with `tracker()` and cancels outstanding requests when it shuts down.

### 4. LLM Provider streams the response

The runtime calls the `LLMClient::send_streaming_request()` method, which returns an async stream of `LLMStreamEvent` items. As events arrive:
- Each `Token` event is broadcast via the pub/sub broker as `LLMStreamToken`
- `Reasoning` events stay with the direct `acton_llm` client. The actor keeps this text out of answer callbacks and conversation history.
- Each `ToolCall` event is broadcast as `LLMStreamToolCall`. A repeated finish marker on an OpenAI-compatible usage chunk leaves completed calls intact.
- The `End` event triggers `LLMStreamEnd` and the accumulated `LLMResponse`

### 5. The prompt processes events

The collector routes each event to the matching round. The prompt future runs its own `on_start`, `on_token` and `on_end` callbacks. Each callback sees only events for that prompt. A slow callback can delay its own turn while other prompts continue to receive events.

### 6. The prompt handles tool calls

The runtime checks each requested call against the [tool policy](/docs/tools-and-streaming#selecting-tools-for-a-job). It appends tool results or refusals to the message history and starts the next round with a fresh correlation ID. The turn ID remains the same across rounds.

### 7. The prompt returns the result

`collect().await` returns a [CollectedResponse](/docs/api-prompt-builder#collected-response). Read `text` for the answer and `tool_calls` for the calls made during the turn. Use `usage` for provider-reported counts across all rounds. The output total already includes any reported reasoning tokens. The separate `token_count` field counts streamed answer events.

---

## How streaming works internally

A custom actor can subscribe to the same broker messages as the shared collector. Check `CorrelationId` before combining events from a round. For high-level callbacks, [StreamContext](/docs/api-prompt-builder#streaming-callbacks) identifies the turn and round. A conversation retains its own history across turns while sharing the runtime's collector.

---

## How tool execution flows

Each turn filters definitions using the static [tool policy](/docs/tools-and-streaming#selecting-tools-for-a-job) and checks each call before execution.

### One actor per call

```text
Turn asks for a tool call
  |
  +-- Starts a ToolCall actor, supervised by the turn
        |
        +-- Consults the tool policy, and the approval hook if there is one
        |
        +-- Runs the tool, for no longer than tool_timeout
        |     |
        |     +-- (optional) Inside a ProcessSandbox child
        |
        +-- Writes the audit entry and announces ToolFinished
        |
        +-- Answers the turn with a message, then stops
```

Prompts, conversations and agents all run their tools this way. A tool that panics, hangs or blocks its thread affects only the turn that called it.

---

## The facade pattern

The `ActonAI` struct is a facade that wraps:

- An `ActorRuntime` (the tokio-based actor system)
- A `HashMap<String, ActorHandle>` of named LLM providers
- An optional `BuiltinTools` collection
- Shutdown state

The facade provides three main entry points:

| Method | Returns | Purpose |
| --- | --- | --- |
| `prompt()` | `PromptBuilder` | Single request with fluent API |
| `continue_with()` | `PromptBuilder` | Continue from existing message history |
| `conversation()` | `ConversationBuilder` | Multi-turn session with automatic history |

All three ultimately construct `LLMRequest` messages and send them to the appropriate `LLMProvider` actor. The facade insulates users from needing to understand actor handles, message types, or pub/sub subscription mechanics.

For users who need full control, the `runtime()` method provides an escape hatch to the underlying `ActorRuntime`, from which you can spawn custom actors and access the broker directly.

---

## Next steps

- [Actor Model for AI](/docs/actor-model-for-ai) -- why the actor model is a good fit for AI systems
- [Two API Levels](/docs/two-api-levels) -- detailed comparison of the facade vs. low-level API
- [Tools and Streaming](/docs/tools-and-streaming) -- working with tools and streaming responses
- [Code Standards](/docs/code-standards) -- coding conventions and error handling patterns
