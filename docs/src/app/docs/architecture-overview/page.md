---
title: Architecture Overview
---

Acton-ai is an agentic AI framework where each agent is an actor. This page describes the system architecture, module responsibilities, and how data flows through the system.

---

## Design philosophy

The framework is built on three principles:

1. **Actor ownership.** [acton-reactive 11](https://docs.rs/acton-reactive) manages the lifetimes and mailboxes of providers, agents, tool actors and the memory store.

2. **Two API levels.** A high-level facade (`ActonAI`) hides actor plumbing for common use cases. The low-level API exposes the full actor system for advanced scenarios. Both levels are first-class citizens.

3. **Streaming.** A shared collector subscribes to the broker at launch. It routes each event by correlation ID to the prompt that requested it.

---

## High-level architecture

```text
ActonAI
  +-- PromptBuilder and Conversation
  +-- ActorRuntime
  |     +-- StreamCollector shared across rounds and prompts
  |     +-- LLMProvider per configured provider
  |     +-- CostAccountant
  |     +-- MCP supervision and persistence when configured
  +-- Tool definitions, executors and policy
```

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

Individual AI agents. Each agent is an actor with its own conversation history, state machine, tool handles, and delegation tracker. The agent processes user prompts by sending LLM requests, handling streaming responses, and executing tool calls in a reasoning loop.

Key types:
- `Agent` -- the agent actor
- `AgentConfig` -- agent configuration (system prompt, name, tools)
- `AgentState` -- state machine (Idle, Thinking, Executing, etc.)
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

The tool system. Provides infrastructure for tool registration, execution, and sandboxing. Tools can be registered runtime-wide (via `ActonAIBuilder::with_tool`), per conversation, per prompt, or per-agent (via `ToolActor`). The per-agent approach is recommended for multi-agent systems because each tool actor is supervised as a child of its owning agent.

Key submodules:
- `builtins/` -- pre-built tools (read_file, write_file, edit_file, list_directory, glob, grep, bash, calculate, web_fetch, get_context_remaining, update_plan)
- `sandbox/` -- `Sandbox`/`SandboxFactory` traits plus the `process/` implementation (re-exec + rlimits + optional landlock/seccomp). See [Process Sandbox](/docs/sandbox).
- `security/` -- path validation and sanitization (`PathValidator`)
- `actor.rs` -- per-agent `ToolActor` implementation and the `ToolExecutor` trait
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

The prompt loop filters definitions using the static [tool policy](/docs/tools-and-streaming#selecting-tools-for-a-job) and checks each call before execution. The tool system supports these execution paths.

### Per-agent tool actors (recommended)

```text
Agent receives LLMStreamToolCall
  |
  +-- Looks up tool handle in self.tool_handles
  |
  +-- Sends ExecuteToolDirect to the ToolActor
  |
  +-- ToolActor executes the tool (via ToolExecutorTrait)
  |     |
  |     +-- (optional) Runs inside a ProcessSandbox child
  |
  +-- ToolActor responds with ToolActorResponse
  |
  +-- Agent appends tool result to conversation history
  |
  +-- Agent sends new LLMRequest with updated history
```

Each tool actor is a supervised child of its owning agent. If a tool actor crashes, only that agent is affected.

### Inline executors (via PromptBuilder)

The prompt loop executes tools registered with `.tool()` as asynchronous closures and sends their results back to the model. The shared stream collector only routes events.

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
