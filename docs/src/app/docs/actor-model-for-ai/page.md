---
title: Actor Model for AI
---

acton-ai is built on the **actor model** -- a concurrency paradigm where independent actors communicate exclusively through asynchronous message-passing. This design is a natural fit for AI agent systems, where multiple components (LLM providers, tool registries, agents, memory stores) must operate concurrently without stepping on each other's state.

## What is the actor model?

In the actor model, each **actor** is a lightweight concurrent entity that:

- Owns private, mutable state that no other actor can access directly
- Communicates with other actors only by sending and receiving messages
- Receives messages through its **mailbox** and serializes updates to its state
- Can create new actors, send messages, and update its own state in response to a message

This stands in contrast to shared-state concurrency (mutexes, locks, atomics), which is error-prone and difficult to reason about -- especially in async Rust.

## Why actors for AI agents?

AI agent systems have several properties that make the actor model an excellent fit:

1. **Multiple concurrent concerns** -- An LLM is generating tokens, tools are executing, memory is being persisted, and the user is waiting for streamed output. These happen simultaneously and need coordination without blocking each other.

2. **Natural isolation** -- Each agent should have its own conversation history, state machine, and tool set. Actors enforce this isolation structurally rather than through discipline.

3. **Message-driven workflows** -- The LLM request/response cycle is inherently message-based: send a prompt, receive streamed tokens, receive tool call requests, send tool results back. Actors model this directly.

4. **No shared mutable state** -- When multiple agents and providers are running, shared state (protected by `Mutex` or `RwLock`) becomes a bottleneck and a source of deadlocks. Actor ownership keeps changes to a given resource in one place.

## The acton-reactive foundation

Acton AI uses [**acton-reactive 11**](https://crates.io/crates/acton-reactive), a Rust actor framework for asynchronous message passing. It runs actors on its own scheduler, and Acton AI connects that scheduler to your application's Tokio runtime for network access. Its core features include the following.

- **`#[acton_actor]`** -- A derive macro for defining actor state
- **`ManagedActor`** -- A builder for configuring message handlers and lifecycle hooks
- **`ActorHandle`** -- A cheap, cloneable handle for sending messages to an actor
- **Message broker** -- A pub/sub system for broadcasting messages to all subscribers
- **Lifecycle hooks** -- `before_start`, `after_start`, `before_stop`, `after_stop`

acton-ai uses these primitives to build its entire runtime. You never need to use acton-reactive directly unless you are working with the [low-level API](/docs/two-api-levels).

## How acton-ai uses actors internally

The system is composed of several actor types that communicate through the message broker:

### LLMProvider

Each **LLMProvider** actor wraps a single LLM API connection (Anthropic, OpenAI, Ollama, or any OpenAI-compatible endpoint). It handles:

- Configurable [request limits](/docs/providers-and-configuration#rate-limiting-configuration) and server-directed backoff
- Request queuing when rate-limited
- Streaming token delivery via broadcast messages
- Retry logic with exponential backoff

When the provider receives an `LLMRequest`, it calls the API and broadcasts `LLMStreamStart`, `LLMStreamToken`, `LLMStreamToolCall`, and `LLMStreamEnd` messages. Any actor that has subscribed to these message types receives them.

### Agent

Each **Agent** actor maintains its own conversation history, state machine (`Idle`, `Thinking`, `Executing`, `Completed`), and tool definitions. It processes `UserPrompt` messages by sending `LLMRequest` to the provider and handling the streamed response. When the LLM requests tool calls, the agent transitions to the `Executing` state and dispatches tool executions.

### Tool actors

Tools offered to the model are plain specs carried by the prompt loop — registered per prompt, per conversation, or runtime-wide on `ActonAIBuilder`. For agent isolation, each agent supervises **per-agent tool actors** (`ToolActor`), so one agent's tools are never visible to another.

### MemoryStore

The **MemoryStore** actor handles persistent conversation storage, context windows, and semantic memory retrieval. It uses libsql for database operations, spawning them as tokio tasks to avoid blocking the actor mailbox.

## Message-passing vs shared state

The `ConversationActor` owns conversation history. Clone a `Conversation` handle to send requests from multiple tasks. The actor serializes changes to history.

## Mailbox serialization

Use `mutate_on` for handlers that update actor state. The runtime waits for the handler's reply future before proceeding. Read-only `act_on` work can overlap with other reads. The next mutation waits for those reads to finish.

```rust
// Inside an actor handler -- safe direct state mutation
collector.mutate_on::<LLMStreamToken>(move |actor, envelope| {
    let token = &envelope.message().token;

    // Direct mutation -- no locks, no contention
    actor.model.buffer.push_str(token);
    actor.model.token_count += 1;

    Reply::ready()
});
```

{% callout type="warning" title="Avoid circular waits" %}
A handler awaiting a message that only its own mailbox can process can stall the actor. Use a follow-up message for the result of long-running work and a scheduled send for delayed retries.
{% /callout %}

## The broadcast pattern

acton-ai uses the **broker** (a pub/sub message bus) extensively. When the LLM provider streams tokens, it broadcasts `LLMStreamToken` messages. Any actor that has subscribed to this message type receives a copy:

```text
LLMProvider --broadcast(LLMStreamToken)--> Broker
                                              |
                                    +---------+---------+
                                    |                   |
                               Agent actor        StreamCollector
                              (updates history)   (routes events by ID)
```

The runtime subscribes one collector at launch and tracks each active round by correlation ID. Callbacks run in the prompt future. The provider actor owns request admission and uses its `tracker()` to track HTTP work until completion or shutdown.

## Next steps

- [Providers and Configuration](/docs/providers-and-configuration) -- Set up LLM providers
- [Tools and Streaming](/docs/tools-and-streaming) -- Understand tool execution and streaming
- [The Two API Levels](/docs/two-api-levels) -- Choose between high-level and low-level APIs
