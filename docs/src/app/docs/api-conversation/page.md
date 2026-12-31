---
title: Conversation
---

Complete API reference for `Conversation`, `ConversationBuilder`, `ChatConfig`, `StreamToken`, `ToolPrompt`, and the `DEFAULT_SYSTEM_PROMPT` constant.

---

## Constants

### `DEFAULT_SYSTEM_PROMPT`

```rust
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a helpful assistant in a terminal. You have tools. Use them correctly. ...";
```

The default system prompt used by `Conversation::run_chat()` and by `acton-ai chat` when no system prompt has been set. It gives the model a short list of rules for using tools, and names three tools: `list_skills`, `activate_skill` and `exit_conversation`. The constant is the prompt as it reads when all three are offered.

A request is never told about a tool it is not offered. When a system prompt holds this text, the lines about a tool the request does not offer are left out of what is sent, and the remaining rules are numbered without a gap. This happens where the request is put together, so it applies to `chat`, `chat -m`, jobs, `run_chat` and a conversation of your own that set `.system(DEFAULT_SYSTEM_PROMPT)`. Text before or after the default is kept. A system prompt of your own is sent as you wrote it.

A request that can't read files, change them and run commands, as one of an agent with a few tools, is sent another opening: which tools it has, what it can't do, and that it should say so when it is asked for that. The rules then name only the work its tools can do.

### `ToolPrompt`

```rust
let prompt = ToolPrompt::new("You are the assistant of a shop.")
    .tools_in("/work/shop")
    .when(["list_skills"], "Look at the list of skills once.");
let whole = prompt.whole();
let ai = ActonAI::builder().tool_prompt(prompt) /* ... */;
let chat = ai.conversation().system(whole) /* ... */;
```

What a system prompt of your own says of tools, in parts that follow from the tools a request offers. Give it to the builder and use `whole()` in your system prompts. A request with every tool is sent that text as it is. Another is sent what is true of its tools in its place, and the text around it is kept.

`tools_in(folder)` says what the tools do and in which folder. `when(tools, text)` is said when all of `tools` are offered, and `when_any(text)` when there is any.

### `default_system_prompt`

```rust
pub fn default_system_prompt(tools: DefaultPromptTools) -> String
```

The default prompt for a given set of offered tools. `DefaultPromptTools::all()` gives `DEFAULT_SYSTEM_PROMPT`; `DefaultPromptTools::offered(names)` reads the three flags off a list of tool names. `propose_settings` is a flag of its own: it adds the rule that a wish to work differently from now on goes through the settings tool. A request that offers that tool with proposals is sent the rule; the constant is without it.

---

## Conversation

```rust
pub struct Conversation { /* fields omitted */ }
```

A managed conversation with automatic history tracking. `Conversation` is backed by an actor that serializes all operations through its mailbox, making it `Clone + Send + 'static` with all methods taking `&self`. This enables safe sharing across tasks.

Each call to `send()` automatically:
1. Adds the user message to history
2. Sends the full history to the LLM
3. Adds the assistant's response to history
4. Returns the response

Create a `Conversation` using [`ActonAI::conversation()`](/docs/api-acton-ai) and `ConversationBuilder::build().await`.

{% callout type="note" title="Actor-backed concurrency" %}
`Conversation` uses zero mutexes. All state is owned by an internal actor whose mailbox serializes access. The public handle uses atomics and watch channels for lock-free reads of history length and exit state.
{% /callout %}

### Sending messages

#### `send()`

```rust
pub async fn send(&self, content: impl Into<String>) -> Result<CollectedResponse, ActonAIError>
```

Sends a message and receives a response, automatically managing history. This is the primary method for interacting with a conversation. If builtins were configured with `with_builtins()`, they are automatically available.

```rust
let response = conv.send("What is the capital of France?").await?;
println!("{}", response.text);

// Conversation remembers context
let response = conv.send("What about Germany?").await?;
println!("{}", response.text);
```

#### `send_streaming()`

```rust
pub async fn send_streaming(
    &self,
    content: impl Into<String>,
    token_handle: &ActorHandle,
) -> Result<CollectedResponse, ActonAIError>
```

Sends a message with streaming tokens delivered to a user-provided actor. The `token_handle` actor must have a handler registered for [`StreamToken`](#stream-token) messages. Tokens are delivered in order as they arrive.

```rust
// Create a token-handling actor
let mut printer = runtime.runtime().clone().new_actor::<MyPrinter>();
printer.mutate_on::<StreamToken>(|_actor, ctx| {
    print!("{}", ctx.message().text);
    Reply::ready()
});
let printer_handle = printer.start().await;

let response = conv.send_streaming("Tell me a story", &printer_handle).await?;
```

#### `start()`

```rust
pub async fn start(
    &self,
    content: impl Into<Content>,
    options: TurnOptions,
) -> Result<TurnId, ActonAIError>
```

Sends a message and returns its turn's id at once. The actor named with `TurnOptions::report_to` is sent a `StreamToken` for each token, a `ToolStarted` and a `ToolEnded` around each tool call, and one `TurnEnded { turn_id, result }` when the turn is over, all in the order they happened. A `RoundStarted` marks each request to the model, and one `TurnSettled` follows when nothing of the turn runs any more. Stop the turn with `CancelTurn` or `ActonAI::cancel_turn`. Returns an error, with nothing sent, when the options name no actor. See [Report a turn to an actor](/docs/conversation-management#report-a-turn-to-an-actor) for what is guaranteed.

```rust
let turn_id = conv
    .start("Tell me a story", TurnOptions::new().report_to(&session))
    .await?;
```

### History management

#### `history()`

```rust
pub fn history(&self) -> Vec<Message>
```

Returns a snapshot of the conversation history. Useful for serializing, debugging, or building custom UIs.

```rust
for message in conv.history() {
    println!("{}: {}", message.role, message.content);
}
```

#### `note()`

```rust
pub async fn note(&self, text: impl Into<String>)
```

Adds a user message to the history without sending it. Use it for something the model should know and is not asked about, such as a command the user ran themselves. No request is made. The model reads the note with the next message that is sent, ahead of it in the same user turn.

A note is not a request. The history holds it between two marked lines that share an identifier made for that note, so trimming and compaction can tell it from what the user asked even after it is sent in one turn with the next message: a note is never kept as an earlier request, never chosen as the request of a turn, and reaches the summarizer labelled as a record. It is cut when it is added, to an eighth of the conversation's context window and 16,000 bytes at most, because nothing shortens a user message later. A note is text and cannot carry an image.

Awaiting the call enqueues the note. Like `clear()`, it is applied after a send already in flight and before anything sent afterwards.

```rust
conv.note("I ran `cargo test` myself: 3 tests failed.").await;
let response = conv.send("Why would they fail?").await?;
```

#### `clear()`

```rust
pub async fn clear(&self)
```

Clears the conversation history while keeping the system prompt.

Awaiting the call enqueues the clear. Mailboxes are FIFO per sender, so the clear is guaranteed to be applied before anything you send afterwards, and after any send already in flight. Use [`sync()`](#sync) if you need to *observe* the cleared history rather than just order against it.

```rust
conv.send("Topic A discussion...").await?;
conv.clear().await;  // Start fresh
conv.send("Topic B discussion...").await?;
```

#### `len()`

```rust
pub fn len(&self) -> usize
```

Returns the number of messages in the conversation history. This is a lock-free atomic read.

#### `is_empty()`

```rust
pub fn is_empty(&self) -> bool
```

Returns `true` if the conversation history is empty.

### System prompt

#### `system_prompt()`

```rust
pub fn system_prompt(&self) -> Option<String>
```

Returns the current system prompt, if set.

#### `set_system_prompt()`

```rust
pub async fn set_system_prompt(&self, prompt: impl Into<String>)
```

Sets or updates the system prompt. Awaiting the call enqueues the change, which then takes effect on every subsequently enqueued `send()`.

#### `clear_system_prompt()`

```rust
pub async fn clear_system_prompt(&self)
```

Clears the system prompt. Ordering behaves as for `set_system_prompt()`.

#### `sync()`

```rust
pub async fn sync(&self) -> Result<(), ActonAIError>
```

Waits until every operation issued before this call has been applied.

`clear()` and `set_system_prompt()` return once their message is enqueued, which orders them correctly against later calls but does not mean the actor has processed them yet. Call `sync()` when you need to observe the result — for example before reading `history()` or `system_prompt()`.

```rust
conv.clear().await;
conv.sync().await?;
assert!(conv.is_empty());
```

Returns an error if the conversation actor is gone, or if the acknowledgement does not arrive in time. A turn in flight is awaited, so calling `sync()` during a long generation can time out.

### Exit detection

#### `should_exit()`

```rust
pub fn should_exit(&self) -> bool
```

Returns `true` if the `exit_conversation` tool has been called by the LLM. Only meaningful when the conversation was built with `with_exit_tool()` or is running via `run_chat()`.

```rust
loop {
    let response = conv.send(&input).await?;

    if conv.should_exit() {
        println!("Goodbye!");
        break;
    }
}
```

#### `clear_exit()`

```rust
pub fn clear_exit(&self)
```

Clears the exit flag. Use this if you want to continue the conversation after the exit tool was called (for example, after asking for confirmation).

```rust
if conv.should_exit() {
    println!("Are you sure you want to leave?");
    let confirmation = read_input();
    if confirmation != "yes" {
        conv.clear_exit();
        continue;
    }
}
```

#### `exit_requested()`

```rust
pub fn exit_requested(&self) -> Arc<AtomicBool>
```

Returns a clone of the exit flag `Arc<AtomicBool>`. Useful for sharing the exit state with other components.

#### `is_exit_tool_enabled()`

```rust
pub fn is_exit_tool_enabled(&self) -> bool
```

Returns whether the exit tool is enabled for this conversation.

### Chat loops

#### `run_chat()`

```rust
pub async fn run_chat(&self) -> Result<(), ActonAIError>
```

Runs a complete terminal chat loop. Handles reading from stdin, streaming responses to stdout, and checking for exit. The exit tool is automatically enabled. If no system prompt is set, `DEFAULT_SYSTEM_PROMPT` is used.

The loop:
- Prints "You: " and reads a line from stdin
- Prints "Assistant: " and streams the response
- Checks `should_exit()` after each exchange
- Exits on EOF (Ctrl+D) or when the exit tool fires

```rust
runtime.conversation()
    .system("You are a helpful coding assistant.")
    .build()
    .await
    .run_chat()
    .await?;
```

#### `run_chat_with()`

```rust
pub async fn run_chat_with(&self, config: ChatConfig) -> Result<(), ActonAIError>
```

Runs a complete terminal chat loop with custom configuration. Like `run_chat()`, but allows customization of prompts and input transformation via `ChatConfig`.

```rust
conv.run_chat_with(
    ChatConfig::new()
        .user_prompt(">>> ")
        .assistant_prompt("AI: ")
        .map_input(|s| format!("[context] {}", s))
).await?;
```

---

## ConversationBuilder

```rust
pub struct ConversationBuilder { /* fields omitted */ }
```

Builder for creating a `Conversation`. Created via [`ActonAI::conversation()`](/docs/api-acton-ai).

### Configuration

#### `system()`

```rust
pub fn system(self, prompt: impl Into<String>) -> Self
```

Sets the system prompt for the conversation. Applied to every message exchange.

```rust
runtime.conversation()
    .system("You are a concise assistant. Answer in one sentence.")
    .build()
    .await;
```

#### `sampling()`

```rust
pub fn sampling(self, params: SamplingParams) -> Self
```

Apply [sampling parameters](/docs/providers-and-configuration#available-parameters) to every turn of this conversation. Unset fields inherit the provider defaults. The conversation actor keeps the settings separate from persisted message history.

```rust
let conv = runtime.conversation()
    .sampling(SamplingParams::default().with_seed(43).with_temperature(1.0))
    .build()
    .await;
```

`sampling` replaces the whole set, including any extra request fields. Call `.extra_body(fields)` afterward to replace just those fields.

#### `with_id()`

```rust
pub fn with_id(self, id: ConversationId) -> Self
```

Gives the conversation this ID, for one that goes on where it was left. Records, events and the audit trail then name the same conversation as before. A new conversation gets a new ID without it. Have one conversation with an ID at a time.

#### `restore()`

```rust
pub fn restore(self, messages: impl IntoIterator<Item = Message>) -> Self
```

Restores conversation history from a previous session. Use this to continue a conversation that was previously saved or to inject context from an external source.

```rust
let saved: Vec<Message> = load_from_database();

let conv = runtime.conversation()
    .system("Be helpful.")
    .restore(saved)
    .build()
    .await;
```

#### `restore_added()`

```rust
pub fn restore_added(self, messages: impl IntoIterator<Item = Message>) -> Self
```

Says which messages of the restored history were added to its last question while the model worked on it, when that question got no answer. The conversation then knows the question when it is sent again. A chat opened with `OpenChat` has them in `added`.

#### `with_exit_tool()`

```rust
pub fn with_exit_tool(self) -> Self
```

Enables the built-in `exit_conversation` tool for this conversation. When the LLM calls this tool (typically when the user says goodbye), the conversation's exit flag is set. Check the flag with `Conversation::should_exit()`.

```rust
let conv = runtime.conversation()
    .system("Be helpful. Use exit_conversation when the user says goodbye.")
    .with_exit_tool()
    .build()
    .await;

loop {
    let response = conv.send(&input).await?;
    if conv.should_exit() {
        break;
    }
}
```

#### `without_exit_tool()`

```rust
pub fn without_exit_tool(self) -> Self
```

Explicitly disables the exit tool. This is the default unless `with_exit_tool()` is called.

{% callout type="note" title="run_chat auto-enables exit tool" %}
If you later call `run_chat()` or `run_chat_with()`, the exit tool is automatically enabled regardless of this setting, because the chat loop depends on it for graceful termination.
{% /callout %}

#### `keep_tool_rounds()`

```rust
pub fn keep_tool_rounds(self, keep: bool) -> Self
```

Whether the conversation keeps each turn's tool work in its history: the model's requests for tool calls and what each call returned, between the message and its answer. On unless the runtime says otherwise, with `ActonAIBuilder::keep_tool_rounds(false)` or `keep_tool_rounds = false` under `[context]`. Off, a turn leaves its message and its final answer, as before 0.44.

```rust
let conv = runtime.conversation()
    .keep_tool_rounds(false)
    .build()
    .await;
```

With it on:

- A later turn is sent what an earlier one read or ran, so the model can use it without doing the work again. Every later request carries those results, so requests grow by what the tools returned.
- A turn that fails or is cancelled leaves the tool work it had done after its message. A call that was running when the turn was stopped is kept with the result `stopped before it finished; it may have partly run`. One that waited for an approval says `stopped before it began; it did not run`. A call whose turn had not come yet is left out.
- Each kept call is named with a `ToolCallId` (`call_` and 26 characters) in place of the provider's own id, from the moment the call arrives. Tool events and results of that turn carry the same id. The history can then be sent to another provider as it stands.
- An application that stores `history()` stores what the tools returned, including the contents of files that were read. `acton-ai chat` replaces the keys and sign-in tokens it knows with `[redacted]` in what it stores.
- A turn that summarizes older messages to fit its window leaves the rounds from before the summary to the summary.

See [What a turn's tools returned](/docs/conversation-management#what-a-turns-tools-returned) for what it costs and what gives way when the window fills.

#### `tool_history_tokens()`

```rust
pub fn tool_history_tokens(self, tokens: usize) -> Self
```

The most tokens that the results of tool calls may take in the conversation's history. Unset, the runtime's number (`ActonAIBuilder::tool_history_tokens` or `tool_history_tokens` under `[context]`), or else a quarter of the context window. A conversation with no context window and no number has no cap.

When a turn ends with the results over the cap, the oldest are replaced by a line saying the output was dropped, until half of the cap is left. The calls stay, and so does what the newest turn read.

#### `wait_for_room()`

```rust
pub const fn wait_for_room(self) -> Self
```

Lets the requests of this conversation wait when others that are still on their way could, together with them, cross a spending cap. Without it such a request is refused and its turn fails with `OthersOnTheirWay`, though the cap is not reached. Turn it on where several conversations work at once, or one with several agents.

```rust
let conv = runtime.conversation()
    .wait_for_room()
    .build()
    .await;
```

The agents its turns delegate to wait as well. A request is still refused once the cap is reached, and with a ledger file also when it does not fit under the cap on its own.

### Building and running

#### `build()`

```rust
pub async fn build(self) -> Conversation
```

Builds the conversation by spawning a `ConversationActor`. The returned `Conversation` is `Clone + Send + 'static`.

```rust
let conv = runtime.conversation()
    .system("You are a helpful assistant.")
    .build()
    .await;
```

#### `run_chat()`

```rust
pub async fn run_chat(self) -> Result<(), ActonAIError>
```

Convenience method that combines `build()` and `Conversation::run_chat()` into a single call.

```rust
// Minimal chat -- build and run in one step
runtime.conversation()
    .system("You are a coding assistant.")
    .run_chat()
    .await?;
```

#### `run_chat_with()`

```rust
pub async fn run_chat_with(self, config: ChatConfig) -> Result<(), ActonAIError>
```

Convenience method that combines `build()` and `Conversation::run_chat_with()`.

```rust
runtime.conversation()
    .system("You are helpful.")
    .run_chat_with(
        ChatConfig::new()
            .user_prompt(">>> ")
            .assistant_prompt("AI: ")
    )
    .await?;
```

---

## ChatConfig

```rust
pub struct ChatConfig { /* fields omitted */ }
```

Configuration for the terminal chat loop. Created via `ChatConfig::new()` and passed to `Conversation::run_chat_with()`.

### Constructor

#### `new()`

```rust
pub fn new() -> Self
```

Creates a new `ChatConfig` with default settings:

| Setting | Default |
|---|---|
| User prompt | `"You: "` |
| Assistant prompt | `"Assistant: "` |
| Input mapper | None |

### Methods

#### `user_prompt()`

```rust
pub fn user_prompt(self, prompt: impl Into<String>) -> Self
```

Sets the prompt shown before user input.

#### `assistant_prompt()`

```rust
pub fn assistant_prompt(self, prompt: impl Into<String>) -> Self
```

Sets the prefix shown before assistant responses.

#### `map_input()`

```rust
pub fn map_input<F>(self, f: F) -> Self
where
    F: FnMut(&str) -> String + Send + 'static,
```

Sets a function to transform user input before sending to the LLM. Use this to add context, preprocess input, or inject system information.

```rust
ChatConfig::new()
    .user_prompt(">>> ")
    .assistant_prompt("AI: ")
    .map_input(|s| format!("[User context: admin] {}", s))
```

---

## StreamToken

```rust
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct StreamToken {
    pub turn_id: TurnId,
    pub text: String,
}
```

A streamed token message sent from the conversation to a user-provided actor. Register a handler for this message type on your actor to receive individual tokens during `send_streaming()` or a turn begun with `start()`. Build one with `StreamToken::new(turn_id, text)`.

| Field | Type | Description |
|---|---|---|
| `turn_id` | `TurnId` | The turn the token is part of |
| `text` | `String` | The token text |

```rust
actor.mutate_on::<StreamToken>(|_actor, ctx| {
    print!("{}", ctx.message().text);
    std::io::stdout().flush().ok();
    Reply::ready()
});
```

---

## Common patterns

### Basic multi-turn conversation

```rust
let conv = runtime.conversation()
    .system("You are a helpful Rust tutor.")
    .build()
    .await;

let r1 = conv.send("What is ownership in Rust?").await?;
println!("{}", r1.text);

let r2 = conv.send("How does borrowing relate to that?").await?;
println!("{}", r2.text);

// Inspect full history
println!("Messages so far: {}", conv.len());
```

### Restoring a saved conversation

```rust
let saved_history = vec![
    Message::user("What is Rust?"),
    Message::assistant("Rust is a systems programming language..."),
];

let conv = runtime.conversation()
    .system("You are a Rust tutor.")
    .restore(saved_history)
    .build()
    .await;

// Continues from saved context
let response = conv.send("Tell me more about lifetimes.").await?;
```

### Five-line terminal chat

```rust
ActonAI::builder()
    .app_name("chat")
    .ollama("qwen2.5:7b")
    .with_builtins()
    .launch()
    .await?
    .conversation()
    .run_chat()
    .await?;
```

### Custom chat loop with streaming

```rust
let conv = runtime.conversation()
    .system("You are a helpful assistant.")
    .with_exit_tool()
    .build()
    .await;

loop {
    let input = read_user_input();

    // Stream tokens to a custom actor
    let response = conv.send_streaming(&input, &my_token_actor).await?;

    if conv.should_exit() {
        println!("Goodbye!");
        break;
    }
}
```

### Sharing a conversation across tasks

```rust
let conv = runtime.conversation()
    .system("You are helpful.")
    .build()
    .await;

// Conversation is Clone + Send -- safe to share
let conv2 = conv.clone();
tokio::spawn(async move {
    // Messages are serialized by the actor mailbox
    conv2.send("Background task question").await.ok();
});

conv.send("Main task question").await?;
```
