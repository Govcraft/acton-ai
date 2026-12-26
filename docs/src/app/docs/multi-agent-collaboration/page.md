---
title: Multi-Agent Collaboration
---

Acton AI lets you orchestrate multiple specialized agents that collaborate to solve complex tasks. Because every agent is an actor, they run concurrently with built-in fault isolation -- one agent crashing never takes down another.

This guide covers three ways to combine agents: chaining prompts yourself, running agents as actors with their own tools, and letting one agent call another as a tool.

---

## How agents collaborate

| You want | Use |
|---|---|
| Your code to decide each step and pass results along | Pattern 1, prompt chaining |
| Long-lived agents, each limited to its own tools | Pattern 2, agent actors |
| The model to decide when a specialist is needed | Pattern 3, delegation |

In the first two the application coordinates the workflow. In the third a model does: it is offered other agents as tools and calls them when it sees fit.

---

## Pattern 1: Sequential prompt chaining (high-level API)

The simplest multi-agent pattern chains prompts together, where each "agent" is a prompt with a distinct system prompt and tool set. The output of one feeds into the next.

```rust
use acton_ai::prelude::*;
use std::io::Write;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let runtime = ActonAI::builder()
        .app_name("multi-agent-research")
        .from_config()?
        .with_builtin_tools(&["web_fetch", "calculate"])
        .launch()
        .await?;

    let user_question = "What is the population of the USA, and what's 15% of that?";

    // === Agent 1: Researcher ===
    let research_result = runtime
        .prompt(&format!(
            "The user asked: \"{}\"\n\nFind the population data using web_fetch.",
            user_question
        ))
        .system(
            "You are a research specialist. Use the web_fetch tool to \
             retrieve factual data from URLs.",
        )
        .use_builtins()
        .on_token(|token| {
            print!("{token}");
            std::io::stdout().flush().ok();
        })
        .collect()
        .await?;

    // === Agent 2: Analyst ===
    let analysis_result = runtime
        .prompt(&format!(
            "Research findings: '{}'\n\nCalculate 15% of the population.",
            research_result.text
        ))
        .system(
            "You are a data analyst. ALWAYS use the calculate tool \
             for math operations.",
        )
        .use_builtins()
        .collect()
        .await?;

    // === Agent 3: Coordinator ===
    let final_answer = runtime
        .prompt(&format!(
            "Combine these findings into a clear answer:\n\n\
             Research: {}\nAnalysis: {}\nQuestion: {}",
            research_result.text, analysis_result.text, user_question
        ))
        .system(
            "You are a coordinator who synthesizes information from \
             specialists into concise, direct answers.",
        )
        .collect()
        .await?;

    println!("Final answer: {}", final_answer.text);

    // Token usage summary
    let total = research_result.usage.total_tokens()
        + analysis_result.usage.total_tokens()
        + final_answer.usage.total_tokens();
    println!("Total tokens used: {}", total);

    Ok(())
}
```

{% callout type="note" title="Each prompt is stateless" %}
In this pattern, each prompt is independent. The coordinator only knows what previous agents found because their results are included in its prompt. For stateful multi-turn collaboration, use the Conversation API or the low-level agent actor API described below.
{% /callout %}

---

## Pattern 2: Per-agent tool configuration (low-level API)

For fine-grained control, use the agent actors directly. Each agent gets its own `AgentConfig` that specifies exactly which tools it can access.

### Configuring agent tools

```rust
use acton_ai::agent::AgentConfig;

// Agent with specific tools
let reader_config = AgentConfig::new(
    "You are a file reader assistant. You can read files and search \
     for files using glob patterns.",
)
.with_tools(&["read_file", "glob"])
.with_name("FileReader");

// Agent with calculation and search tools
let researcher_config = AgentConfig::new(
    "You are a research assistant. You can search file contents \
     with grep and perform calculations.",
)
.with_tools(&["grep", "calculate"])
.with_name("Researcher");

// Agent with all builtin tools
let power_config = AgentConfig::new(
    "You are a power user with access to all available tools.",
)
.with_all_builtins()
.with_name("PowerUser");

// Agent with no tools (conversation only)
let conversational_config = AgentConfig::new(
    "You are a helpful conversational assistant with no tool access.",
)
.with_name("Conversational");
```

### Key `AgentConfig` methods

| Method | Description |
|---|---|
| `AgentConfig::new(system_prompt)` | Create config with a system prompt |
| `.with_tools(&["read_file", "bash"])` | Enable specific tools by name |
| `.with_tool("read_file")` | Add a single tool |
| `.with_all_builtins()` | Enable every builtin tool. The runtime needs all of them too |
| `.with_name("MyAgent")` | Set a display name |
| `.with_max_conversation_length(50)` | Limit conversation history |

### Starting and prompting an agent

```rust
use acton_ai::prelude::*;
use std::time::Duration;

// The runtime decides which tools exist
let ai = ActonAI::builder()
    .from_config()?
    .with_builtin_tools(&["read_file", "glob", "grep", "calculate"])
    .launch()
    .await?;

// Fails if the runtime does not have one of the tools named
let reader = Agent::create(&ai, reader_config)?.start().await;

// Asking waits 30 seconds by default, which a turn can easily exceed
let answer = reader
    .ask_with_timeout(
        UserPrompt::new("Which package does Cargo.toml define?"),
        Duration::from_secs(120),
    )
    .await?;
println!("{}", answer.result?.text);
```

Every prompt gets one `AgentAnswer`. Its `result` holds the response, or an `AgentError` that says why there is none. An agent answers one prompt at a time and refuses another with `InvalidState` while it is busy.

To stop a prompt, send the agent `CancelPrompt` with the prompt's `correlation_id`. Its request to the provider and any running tool are stopped. Giving up on an `ask` does not cancel the prompt.

An agent keeps prompts, final answers and messages from other agents in its history. Tool calls and their results stay within the turn that made them. A [`Conversation`](/docs/conversation-management#what-a-turns-tools-returned) keeps them; an agent does not.

### Prompting an agent from another actor

Use an envelope that carries your own address, and handle the answer like any other message:

```rust
coordinator.mutate_on::<ReadTheReadme>(|actor, ctx| {
    let reader = actor.model.reader.as_ref().expect("wired before start");
    let request = ctx.new_envelope(&reader.reply_address());
    Reply::pending(async move { request.send(UserPrompt::new("Read README.md")).await })
});
coordinator.mutate_on_sync::<AgentAnswer>(|actor, ctx| {
    actor.model.answers.push(ctx.message().clone());
});
```

{% callout type="warning" title="Tool isolation is per-agent" %}
An agent offers the model only the tools its `AgentConfig` names, and a call to any other is refused even if the runtime has it. The names can be built-in, MCP, skill or custom tools. The runtime's approval policy, budgets and audit trail cover agents as they do any other prompt.
{% /callout %}

---

## Pattern 3: Delegation (one agent calls another)

A `Delegate` offers an agent to a model as a tool. The model calls it with a task, the agent runs the task as a turn of its own, and the agent's final answer comes back as the tool's result.

```rust
use acton_ai::prelude::*;
use std::time::Duration;

let researcher = Agent::create(
    &ai,
    AgentConfig::new("You find facts.")
        .with_name("researcher")
        .with_tools(&["web_fetch"]),
)?
.start()
.await;

let response = ai
    .prompt("How many people live in France, and what is 15% of that?")
    .system("Ask the researcher for facts. Do not guess them.")
    .with_delegate(
        Delegate::new("researcher", "Finds facts on the web.", &researcher)
            .timeout(Duration::from_secs(120)),
    )
    .collect()
    .await?;
```

The calling model sees a tool named `researcher` that takes one string, `task`. Its result is a JSON object with the agent's `answer` and a `truncated` flag, which is `true` when the agent ran out of tokens mid-answer.

An agent can be given delegates too, so it can call other agents while it works:

```rust
let lead = AgentConfig::new("You answer questions. Use your specialists.")
    .with_delegate(Delegate::new("researcher", "Finds facts on the web.", &researcher))
    .with_delegate(Delegate::new("analyst", "Does arithmetic exactly.", &analyst));
let lead = Agent::create(&ai, lead)?.start().await;
```

`ConversationBuilder::with_delegate` offers an agent on every turn of a conversation.

### Every task starts clean

The called agent sees its own system prompt and the task. It does not see the caller's conversation, earlier tasks, or its own chat history. The same task is therefore the same input every time, and tasks can run side by side without affecting each other. Write the task so it stands alone, and tell the calling model to do the same in the delegate's description or its system prompt.

### What covers a delegated task

A task is an ordinary turn, so everything that governs a turn governs it.

| Concern | What happens |
|---|---|
| Tools | The agent uses only the tools in its own `AgentConfig`. It may have tools its caller lacks. |
| Approval | Each of the agent's tool calls passes the runtime's `ToolPolicy` and approval hook. `ToolInvocation::agent` names the agent, and `delegated_by` the turn that called it. |
| Per-turn caps | A `cap_per_turn` counts the caller and every agent below it together, including agents that work at the same time. Delegating does not reset a cap. A call that is waiting on an approval holds its place until it is decided. |
| Spending | The budget is checked before each of the agent's requests. Its usage is in the runtime's totals. |
| Failure | The caller's model gets a tool error with the reason, and its turn carries on. |
| Timeout | `Delegate::timeout`, ten minutes by default, replaces the caller's `tool_timeout` for the call. Time the agent's tools spend waiting on an approval hook does not count. When time is up, the agent's turn and its tools stop. |
| Cancellation | When the caller's turn is cancelled, every task below it stops. |
| Overlap | Calls to a delegate run one at a time unless you call `.parallel()` on it. |
| Pause and drain | A turn that is already running may still delegate. New turns are refused as usual. |
| Crash recovery | A task that was in flight when the process died is reported to the caller as uncertain and is not run again. |

### Agents that call each other

Two agents can each hold a delegate for the other. Neither exists when the other is configured, so add the second link once both are running:

```rust
let critic = Agent::create(&ai, critic_config)?.start().await;
let writer = Agent::create(
    &ai,
    writer_config.with_delegate(Delegate::new("critic", "Reviews a draft.", &critic)),
)?
.start()
.await;

let added = critic
    .ask(AddDelegate::new(Delegate::new("writer", "Rewrites a draft.", &writer)))
    .await?;
added.result?;
```

A chain of delegations stops three agents below the turn a caller started. The call that would go deeper fails with an error the model can read. `Delegate::max_depth` changes the limit for calls to that delegate.

### Following delegated work

The audit trail and the run record say whose work each entry was.

- **Audit trail:** the delegation is one tool entry. The agent's turn and each of its tool calls are entries too, with `agent` and `delegated_by` set. Following `delegated_by` leads from any call back to the turn a caller started. Entries without them are written as before, so existing trails still verify.
- **Run record:** a `RunRecorder` on the caller's prompt also captures the agent's requests and tool calls, each carrying the same two fields. `RunRecord::final_text` and `messages` stay the caller's own.

```rust
let recorder = ai.record_run().await;
let response = ai
    .prompt("...")
    .with_delegate(Delegate::new("researcher", "Finds facts on the web.", &researcher))
    .record(&recorder)
    .collect()
    .await?;

for round in &recorder.finish().await?.rounds {
    let who = round.agent.as_deref().unwrap_or("caller");
    println!("{who}: {} tokens", round.usage.total_tokens());
}
```

### Tasks sent as messages

An actor that is not a model can hand an agent work with `IncomingTask`. The agent runs it the same way and broadcasts the outcome, so subscribe to hear it.

```rust
handle.subscribe::<TaskCompleted>().await;
handle.subscribe::<TaskFailed>().await;

let task = IncomingTask::new(my_id, "code_review", serde_json::json!("fn main() {}"))
    .with_deadline(Duration::from_secs(60));
reviewer.send(task).await;
```

The agent broadcasts `TaskAccepted`, then `TaskCompleted` with the same `answer` and `truncated` fields, or `TaskFailed` with the reason. A task whose deadline passes fails and its turn stops.

`DelegationTracker` and `DelegatedTask` are plain bookkeeping types for code that wants to keep its own list of tasks it sent. They do not run anything.

---

## Agent states and lifecycle

Every agent transitions through a defined set of states during its lifecycle:

| State | Description | Can accept prompts? |
|---|---|---|
| `Idle` | Waiting for input | Yes |
| `Thinking` | Processing and reasoning about input | No |
| `Executing` | Running a tool | No |
| `Waiting` | Waiting for external input (tool result, user confirmation) | No |
| `Completed` | Task finished | Yes |
| `Stopping` | Agent is shutting down | No |

```rust
use acton_ai::agent::AgentState;

let state = AgentState::Idle;

assert!(state.can_accept_prompt());  // true for Idle and Completed
assert!(!state.is_active());          // true for Thinking, Executing, Waiting
assert!(!state.is_terminal());        // true only for Stopping
```

---

## Practical example: research team

`examples/multi_agent.rs` is a complete, runnable version of Pattern 3. A lead model is offered a researcher, which may use `web_fetch`, and an analyst, which may use `calculate`. The lead has no tools of its own.

```rust
let answer = runtime
    .prompt(question)
    .system(
        "You lead a small team. Ask the researcher for facts and the analyst for \
         any arithmetic; do neither yourself. Each of them sees only the task you \
         write, so put everything they need into it.",
    )
    .with_delegate(
        Delegate::new("researcher", "Finds facts on the web.", &researcher)
            .timeout(Duration::from_secs(120)),
    )
    .with_delegate(
        Delegate::new("analyst", "Does arithmetic exactly.", &analyst)
            .timeout(Duration::from_secs(60)),
    )
    .record(&recorder)
    .collect()
    .await?;
```

The example ends by printing, from the run record, which agent made each tool call and how many tokens each used.

```bash
cargo run --example multi_agent
```

---

## Next steps

- [Secure Tool Execution](/docs/secure-tool-execution) -- sandbox agent tool calls with the portable ProcessSandbox
- [Conversation Management](/docs/conversation-management) -- manage multi-turn state across agents
- [Error Handling](/docs/error-handling) covers errors in agent workflows
- [Testing Your Agents](/docs/testing) -- test multi-agent workflows with mock providers
