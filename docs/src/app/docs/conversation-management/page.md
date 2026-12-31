---
title: Conversation Management
---

The `Conversation` API provides automatic multi-turn history management backed by an actor. Every `Conversation` is `Clone + Send + 'static`, uses zero mutexes, and can be safely shared across async tasks.

---

## Architecture overview

`Conversation` is a thin handle to a `ConversationActor` that owns the conversation history. All mutations are serialized through the actor's mailbox, which means:

- **No mutexes** -- state is protected by the actor mailbox, not locks
- **Atomic reads** -- `len()`, `is_empty()`, and `should_exit()` use atomics for lock-free access
- **Watch channels** -- `history()` and `system_prompt()` use `tokio::sync::watch` for efficient snapshots
- **Clone + Send + 'static** -- the handle can be cloned and shared freely across tasks

```text
                  +-------------------+
  conv.send() -> | ConversationActor |  (owns Vec<Message>)
                  |  - push user msg  |
                  |  - start a turn   | --> turn runs in its own actor
                  |  - push assistant | <-- and reports back as a message
                  +-------------------+
                          |
                    watch channel
                          |
                  conv.history()  (snapshot)
```

---

## Creating a conversation

Use the `ConversationBuilder` returned by `ActonAI::conversation()`:

```rust
use acton_ai::prelude::*;

let runtime = ActonAI::builder()
    .app_name("my-app")
    .from_config()?
    .with_builtins()
    .launch()
    .await?;

let conv = runtime.conversation()
    .system("You are a helpful Rust tutor.")
    .build()
    .await;
```

### Builder methods

| Method | Description |
|---|---|
| `.system("prompt")` | Set the system prompt for all messages |
| `.with_id(id)` | Go on under the ID of a conversation from before |
| `.restore(messages)` | Restore history from a previous session |
| `.restore_added(messages)` | Say what of that history was added to its last question while the model worked on it |
| `.with_exit_tool()` | Enable the built-in exit detection tool |
| `.without_exit_tool()` | Explicitly disable the exit tool |
| `.build().await` | Spawn the actor and return a `Conversation` |
| `.run_chat().await` | Build and immediately start an interactive chat loop |
| `.run_chat_with(config).await` | Build and start a chat loop with custom config |

---

## Sending messages and getting responses

The `send()` method is the primary way to interact with a conversation. It automatically:

1. Adds the user message to the history
2. Sends the full history to the LLM
3. Adds the assistant's response to the history
4. Returns the collected response

```rust
let response = conv.send("What is ownership in Rust?").await?;
println!("Assistant: {}", response.text);

// The conversation remembers context
let response = conv.send("How does borrowing relate to that?").await?;
println!("Assistant: {}", response.text);
// The LLM sees both the ownership question and its answer as context
```

The returned `CollectedResponse` includes:

- `text` -- the full response text
- `token_count` counts streamed answer events
- `usage` contains provider-reported token counts for billing
- `stop_reason` -- why the LLM stopped generating
- `tool_calls` -- any tools the LLM invoked

---

## Streaming within conversations

To cancel a turn, drop the future `send()` returned, for example by wrapping it in `tokio::time::timeout`. The request to the provider and any running tool are stopped. Your message stays in the history without an answer. A send you drop while it is still waiting in line is never sent.

For real-time token delivery, use `send_streaming()` with a token-handling actor:

```rust
use acton_ai::prelude::*;
use acton_ai::conversation::StreamToken;
use std::io::Write;

// Create a token-handling actor
let mut actor_runtime = runtime.runtime().clone();
let mut token_actor = actor_runtime.new_actor::<MyTokenPrinter>();
token_actor.mutate_on::<StreamToken>(|_actor, ctx| {
    print!("{}", ctx.message().text);
    std::io::stdout().flush().ok();
    Reply::ready()
});
let token_handle = token_actor.start().await;

// Stream tokens to the actor
let response = conv.send_streaming("Tell me about Rust's type system", &token_handle).await?;
println!(); // Newline after streaming
```

{% callout type="note" title="StreamToken message type" %}
The `StreamToken` message carries the token in `text` and the turn it belongs to in `turn_id`. Register a handler for this message type on any actor to receive streaming tokens from conversations.
{% /callout %}

### Report a turn to an actor

An actor cannot wait for an answer inside a handler: it would hear nothing else until the turn was over. `start` returns the turn's id at once and the turn reports to the actor you name.

```rust
// In a handler of the `session` actor:
let turn_id = conv
    .start("Why does the build fail?", TurnOptions::new().report_to(&session))
    .await?;
```

The actor is sent a `StreamToken` for each token, then one `TurnEnded`:

```rust
session.mutate_on_sync::<TurnEnded>(|actor, ctx| {
    let ended = ctx.message();
    match &ended.result {
        Ok(response) => actor.model.show_answer(&ended.turn_id, response),
        Err(error) if error.is_turn_cancelled() => actor.model.show_stopped(&ended.turn_id),
        Err(error) => actor.model.show_failure(&ended.turn_id, error),
    }
});
```

When the model calls a tool, the actor is also sent a `ToolStarted` and, when the call is over, a `ToolEnded` with the same `tool_call_id`:

```rust
session.mutate_on_sync::<ToolStarted>(|actor, ctx| {
    let call = ctx.message();
    actor.model.open_tool_row(&call.turn_id, &call.tool_call_id, &call.tool_name, &call.arguments);
});
session.mutate_on_sync::<ToolEnded>(|actor, ctx| {
    let call = ctx.message();
    actor.model.close_tool_row(&call.tool_call_id, call.success, &call.summary);
});
```

A call the approval gate refuses gets both too, with `success` false. A call that is still running when its turn is cancelled may get no `ToolEnded`, so close whatever is still open for a turn when its `TurnEnded` arrives. The arguments are the ones the model proposed, with the audit trail's redaction applied when a trail is configured.

`ToolEnded::output` is what the tool returned, whole, or the full error of a call that failed. It is `None` for a call that never ran. Unlike the arguments, **it is not redacted**: a tool that read a file with a password in it returns the password. Pass it through a `Redactor`, such as `AuditConfig::redactor()`, before you store it or show it to anyone else. A redactor goes by the names of keys, so it does not find a secret inside a text.

A turn that calls tools asks the model more than once. The actor is sent a `RoundStarted` when each request begins, before its first token and after the last `ToolEnded` of the round before. Its `correlation_id` is the one on the provider's broadcasts about that request, such as `LLMStreamEnd`.

Its `starts_over` is true when the request is in the place of one that broke off or failed, with the same provider or with the next one of its chain. The tokens since the `RoundStarted` before are not part of the answer then. Take them off the screen, or say that the answer starts over. The callback given to `on_start` finds the same field in its `StreamContext`.

### Know when nothing of a turn runs any more

`TurnEnded` is sent at once when a turn is cancelled, so that a screen can show it. A tool may still be running down then: a shell command that is being killed, or a delegated agent. When all of it has stopped, the actor is sent one `TurnSettled`:

```rust
session.mutate_on_sync::<TurnSettled>(|actor, ctx| {
    // Nothing of the turn touches the workspace any more.
    actor.model.may_start_next(&ctx.message().turn_id);
});
```

Wait for it before you start work that must not run beside the turn's tools, or before you close the turn's record. It comes exactly once for every turn that was sent a `TurnEnded`, always after it, also when the turn failed or was cancelled while it waited in line.

{% callout type="warning" title="A tool can leave work behind" %}
A cancelled tool is stopped by dropping its future. What the tool started and does not tie to that future is out of reach: a blocking closure, a task or thread of its own, a program it does not kill when dropped, or the work an MCP server goes on with. `TurnSettled` does not wait for any of these. The built-in `bash` tool kills its command.
{% /callout %}

To stop a turn, broadcast `CancelTurn::new(turn_id)` from any actor, or call `runtime.cancel_turn(&turn_id).await`.

What you can rely on:

- **History.** The answer is in `conv.history()` before `TurnEnded` is sent, so a message started on hearing it carries the answer.
- **One turn at a time.** A message started while another turn of the conversation runs waits in line, as with `send`. Cancelling it there takes it out of the line, and it never joins the history.
- **No lost cancel.** A cancel sent any time after `start` returns reaches the turn.
- **Order.** `TurnEnded` follows the turn's last `StreamToken`, and no token of that turn follows it, also after a cancel. Tokens of the next turn in line can arrive before the `TurnEnded` of the one before, so tell them apart by `turn_id`.
- **After a cancel.** The history keeps your message without an answer, as it does when a caller of `send` stops waiting, and the next message is sent as if it had not been asked. The turn's spend is settled and it is recorded as interrupted.
- **What a stopped turn had said.** When a turn ends in an error after text was streamed, `TurnEnded::partial` holds that text, the same as the `StreamToken`s put together. The history does not get it. It is `None` for a turn that answered and for one that ended before its first token.
- **Tool calls in their place.** Tokens, `RoundStarted`, `ToolStarted`, `ToolEnded` and `TurnEnded` reach the actor on one line, in the order they happened. The words the model said before a call arrive before its `ToolStarted`, and its `ToolEnded` arrives before the words after it. The `TurnLifecycle` broadcasts still go out, but they travel another way and keep no order with the tokens, so draw a turn from the messages sent to the actor.
- **The end before the settling.** `TurnSettled` follows `TurnEnded`. The next turn in line may start before it.
- **A conversation that stops.** When the conversation's own actor stops in the middle of a turn, as it does when the runtime shuts down, the turn ends without a `TurnEnded` or a `TurnSettled`.
- **An actor that stops.** If the actor has stopped when a token or a tool event is due, the turn is cancelled. A tool that is already running finishes first.

Outside a conversation, `runtime.prompt("...").report_to(&session).start().await?` does the same for a single prompt.

### Add to a turn while it runs

A person who sees the model go the wrong way can say so without stopping it. Name the actor that has their messages with `TurnOptions::add_from`, which takes a handle or a `SupervisedChild`. Each time the turn's tool calls have returned, and before it sends the next request, it asks that actor whether there is `AnythingToAdd`:

```rust
session.mutate_on::<AnythingToAdd>(|actor, ctx| {
    let waiting = actor.model.waiting.iter();
    let messages = waiting.map(|one| Addition::new(one.id.clone(), one.text.clone()));
    let answer = ctx.message().answer(messages);
    let reply = ctx.reply_envelope();
    Reply::pending(async move { reply.send(answer).await })
});
session.mutate_on_sync::<Added>(|actor, ctx| {
    let taken = &ctx.message().messages;
    actor.model.waiting.retain(|one| !taken.iter().any(|added| added.id == one.id));
});

conv.start("Fix the build", TurnOptions::new().report_to(&session).add_from(&session)).await?;
```

- **Nothing is lost and nothing is read twice.** Keep a message until the `Added` that names it, or the `TurnEnded::added` that does. From then on it is in the conversation's history, also when the turn fails or is stopped. One that neither named was not taken: send it as the next message.
- **Answer also when there is nothing.** The turn waits a second for an answer and then goes on without. It drops an answer that comes later, and asks again at its next pause.
- **It asks only when the model will hear it.** After the last round the turn may take, or with the budget spent, no request follows and nobody is asked. A model that answers without calling a tool gives no pause: the message goes as the next one.
- **In the history** each is a user message of its own, after the results it followed. That holds without [`keep_tool_rounds`](#what-a-turn-s-tools-returned) too.
- **The turn goes on.** Its count of repeated rounds starts again, and a call the person had declined may be asked about again. Its limit of rounds stays what it was.
- **Models with a strict chat template**, such as some of Mistral's, take no message from the user right after tool results. When one refuses the request for it, the turn sends it again with a line from the assistant in between: "I have the results." The history does not get that line. Each turn finds it out again, which costs one refused request.
- **Records.** `RoundRecord::said_meanwhile` has what went in before that request. No [case](#making-a-test-case-of-a-turn) can be made of such a turn.

A single prompt has the same, as `runtime.prompt("...").add_from(&session)`. A turn that is delegated to another agent asks nobody.

### Go on without images a model refuses

A provider that does not take an image refuses the whole request. The image stays in the history, so every later message would be refused as well. In a chat with a person in it, let the turn go on:

```rust
let look = Content::from("What is wrong here?")
    .image(Image::from_file("docs/shot.png")?.with_name("docs/shot.png"));
let answer = conv
    .send_with(look, TurnOptions::new().leave_out_refused_images())
    .await?;
if let Some(left_out) = &answer.images_left_out {
    // Tell the person which images the model was not shown.
}
```

The turn sends the request once more with a short text in the place of each image, which names it. If that is answered, the images were the reason. The conversation remembers it for that model: it leaves out those images from then on, or all of them when the provider said that its model takes none. If the second request is refused too, the turn fails with the reason of the first.

The history keeps the images, so another model gets them after `set_provider`. Images that tools return are treated the same way. Nothing is left out after a rate limit, an outage, a refused key or a cap.

Without the option the turn fails, which is what a test of a model needs: an answer about an image the model never got is no result.

### Let the person run a command

A chat often lets the person run a command of their own from where they type, as `!git status` does in the CLI. `acton_ai::shell` runs it for any front end. Start one shell for each chat, and hand it what the person entered:

```rust
use acton_ai::shell::*;

let shell = Shell::start(&mut runtime, ShellOptions::new().dir(workspace)).await;

if let Some(command) = command_in(&entered) {
    let run = RunCommand::new(command, &window).secrets(ai.secret_source());
    shell.send(run).await;
}
```

The actor you name, here `window`, is sent a `CommandStarted`, a `CommandPrinted` for each batch of output, and one `CommandEnded`:

```rust
window.mutate_on::<CommandPrinted>(|actor, ctx| {
    let printed = ctx.message();
    actor.model.draw(&printed.lines, printed.partial.as_ref());
    let shown = OutputShown { id: printed.id.clone() };
    let shell = ctx.reply_envelope();
    Reply::pending(async move { shell.send(shown).await })
});
window.mutate_on::<CommandEnded>(|actor, ctx| {
    let conv = actor.model.conv.clone();
    let note = ctx.message().note.clone();
    Reply::pending(async move {
        if let Some(note) = note {
            conv.note(note).await;
        }
    })
});
```

What you can rely on:

- **One end for each command.** Every `RunCommand` gets exactly one `CommandEnded`, last. A command that could not start gets only that. One sent while another runs ends as `Ending::Busy`, under its own id, and the first runs on.
- **Output is data.** Lines are text with colours. No other instruction the command wrote for a terminal is passed on.
- **You set the pace.** The next batch is sent when you answer `OutputShown`. A command that prints without end is slowed to that.
- **It never outlives its front end.** `StopCommand`, the end of the actor you named and the end of the shell each stop the command and everything it started.
- **The model is asked nothing.** `CommandEnded::note` holds the command, the start and end of its output and how it ended, for `conv.note`. Pass the window's size with `RunCommand::window` to keep the note small for a small model. Pass `ai.secret_source()` with `RunCommand::secrets` to keep the keys and sign-in tokens your runtime knows out of the note. `CommandEnded::printed` is the same output with them, for the person. A chat session does all of this itself.

In a saved chat the command is a user message, like a question. `memory::note::read` tells the two apart, so a front end can draw each as what it is:

```rust
use acton_ai::memory::note::{self, Noted};

for message in conv.history() {
    let Some(said) = note::read(&message) else { continue }; // not a user message
    for noted in &said.notes {
        if let Noted::Command(ran) = noted {
            window.command(&ran.command, &ran.printed, ran.ending.as_ref());
        }
    }
    if said.asks {
        window.question(&said.words);
    }
}
```

`asks` is false for a message that holds only notes: there is nothing in it to answer or to try again. `Noted` has other kinds too, such as `MemoryChanged`, which the person did not say. `printed` is what the model was given: the start and the end of a long output, without colours.

The command runs as the person, outside the sandbox and without approval. Send `RunCommand` only for what they entered, never for text a model or a tool wrote. It gets your application's environment: an app started from the Dock on macOS can have a shorter `PATH` than a terminal does.

---

## History management

### Getting the history

`history()` returns a snapshot of the current conversation:

```rust
let messages = conv.history();
for msg in &messages {
    println!("{:?}: {}", msg.role, msg.content);
}
```

### Checking history size

Use the lock-free atomic accessors:

```rust
println!("Messages: {}", conv.len());
println!("Empty: {}", conv.is_empty());
```

### Clearing history

Reset the conversation to start fresh while keeping the system prompt:

```rust
conv.send("Topic A discussion...").await?;
conv.clear().await;  // Enqueued before anything you send next
conv.send("Topic B discussion...").await?;
// The LLM only sees Topic B, not Topic A
```

Awaiting the clear is what makes the ordering above a guarantee: mailboxes are
FIFO per sender, so the clear is in the actor's mailbox before the call returns
and cannot be overtaken by the `send()` that follows it.

If you need to *read* the cleared history rather than just order against it,
follow up with `sync()`:

```rust
conv.clear().await;
conv.sync().await?;
assert!(conv.is_empty());
```

### Restoring history

Load a previously saved conversation when building:

```rust
use acton_ai::messages::Message;

let saved_history = vec![
    Message::user("What is Rust?"),
    Message::assistant("Rust is a systems programming language..."),
];

let conv = runtime.conversation()
    .system("You are a Rust tutor.")
    .restore(saved_history)
    .build()
    .await;

// The conversation continues from where it left off
let response = conv.send("Tell me more about its memory model.").await?;
```

### Open a saved chat

A chat in the session store has one writer at a time, and the `acton-ai` command or another application can use the same store. `OpenChat` finds the chat or makes a new one, claims it, and reads it:

```rust
use acton_ai::session::open::{OpenChat, OpenErrorKind};

// The chat of the folder the person works in: the one used last that is not
// open anywhere else, or a new one called "api".
let chat = OpenChat::of_project(project.key(), "api")
    .with_system_prompt("Be brief.")
    .ask(&store)
    .await?;

// Or a chat by its name. Without `or_create` it has to be there.
let opened = OpenChat::named("work").ask(&store).await;
if let Err(error) = &opened {
    if let OpenErrorKind::Open { name, .. } = error.kind.as_ref() {
        println!("'{name}' is open already.");
    }
}

let mut saved = chat.saved();
let conv = chat.conversation(&runtime).build().await;
```

- `chat.conversation(&runtime)` gives a builder for a conversation that goes on where the chat was left, with the chat's history and its ID. Records, events and kept files then name the same conversation each time the chat is opened. Add the system prompt and tools to it.
- `chat.added` is what the person added to the last question while the model worked on it, when that question got no answer. The builder has it too, so the conversation knows the question when you send it again. It is read from the notes you [save with each turn](#save-what-a-turn-added), and is empty without them.
- `chat.settings` holds what was chosen for this chat, `chat.passed_over` the project's chats that are open somewhere else, and `chat.unprotected` why nothing keeps a second program out, when nothing does.
- `saved` goes on to [Save what a turn added](#save-what-a-turn-added). It knows how many messages the store holds, so a turn that is sent twice is saved once.
- `unsaved` is how many messages at the end of `history` the store does not hold yet: the calls of a turn that was cut off. They are saved with the next question.
- A chat you started without a session gets one later with `CreateSession::named(name, agent).for_conversation(conversation.id().clone())`. Then a chat in which nothing was said leaves nothing in the store, and turn records kept under the conversation's ID belong to the session. The store refuses an ID it already has.
- The chat stays claimed until the store stops or is sent `ReleaseSession`. After an error nothing stays claimed.

#### Let the person choose a chat

`ListChats` answers with a project's chats and those of no project, or with all of them, and says of each who has it open. A front end draws the list, and opens the one that is chosen:

```rust
use acton_ai::memory::{ListChats, OpenIn};

let project = Some(project.key().to_string());
for chat in store.ask(ListChats { project }).await?.result? {
    let what = chat.session.latest.or(chat.session.opening);
    let can_be_chosen = matches!(chat.open, OpenIn::Nowhere | OpenIn::Unknown);
    list.row(&chat.session.name, what, chat.under, can_be_chosen);
}

// Or one in which nothing was said.
let new = OpenChat::new_of_project(project.key(), "api").ask(&store).await?;
```

- Listing claims nothing. Somebody else can open a chat before it is chosen, and `OpenChat` then says that it is open.
- `chat.under` names the chat that this one is an earlier version of, after the person went back to an earlier message.
- `new_of_project` takes a chat that was made before and left empty, when there is one. Otherwise it makes one with the next free name.

A saved chat can be opened under another configuration than the one it was left with, and its next message then sends all of it to another provider. Ask first:

```rust
let settings = chat.settings.clone();
let providers = runtime.providers();
if let Some(new) = chat.new_place(&store, &settings, &Finds::new(&providers)).await? {
    // `new.answering` is the provider, the model and the place. `new.last`
    // is where the last question went, when the chat says. `new.instead_of`
    // names the chat's own model when that is gone.
    if !screen.may_be_sent_to(&new).await {
        store.ask(ReleaseSession { name: chat.session.name.clone() }).await?;
        return Ok(());
    }
}
```

- There is nothing to ask when the model is on this machine, when the last question went to the same place, or when the person moved the chat to that service themselves. A model on the person's own network is asked about unless the last question went to the same machine. A provider you were told to use, and gave the settings with `asked_for`, counts as a yes too.
- Where a question went is read from the notes [saved with each turn](#save-what-a-turn-added). A chat without them may have been anywhere, so `new.last` is `None` and the person is asked.
- A yes counts for the place it named. If what answers can change while the person decides, ask for the place again and compare with `is_settled_by`.

Before the person leaves a chat that a [session](#let-a-session-run-the-chat) runs, `view.leaving()` says what closing it would cut short or leave undone: the turn and the calls that run in it, the person's own command, open questions, and messages that wait. It is `None` when nothing would be lost.

#### Draw what was said

`chat.rows(&store)` reads everything the store holds of an opened chat as a list to draw, with one row for each question, each answer and each command the person ran:

```rust
use acton_ai::session::row::What;

for row in chat.rows(&store).await?.iter() {
    match &row.what {
        What::Question(asked) => screen.question(&asked.text),
        What::Answer(answer) => screen.answer(&answer.text, &answer.tools, answer.ending),
        What::Command(ran) => screen.command(&ran.command, &ran.printed),
        _ => {}
    }
}
```

- `chat.history` is for the model and `chat.rows` is for the person: it has the messages that a summary stands for in the history.
- An answer says what the person saw when a note was saved with its turn: the tool calls, how it ended, and what it had written before it was stopped. Without a note it says what the messages hold. `answer.note(..)` makes the note for an answer you show.
- What the person added while the turn ran is in `answer.added`, with its place in the text and how many of the calls came before it. While the chat stays open, `row` is the name the message had in the queue.
- A tool call that was refused says why in `tool.refused`, with the words the person gave.
- The rows are data. How a stopped answer or a missing one is worded is up to you.
- After an answer that was stopped, that failed partway, that was cut off when the program ended, or that was still being written when the person left the chat, the next message brings along what the answer had said and a note of why it broke off. The model then answers the new message and goes on with the old one only when asked. `TryAgain` starts from the question as before. Nothing has to be drawn for this: the answer's row has the text, and `Noted::BrokeOff` in a saved message is that note.
- A front end that does not draw the whole chat again can show where it stopped: `session::row::last_exchange(&rows)` gives the last question with all that came after it, and how many questions and answers come before.

### Let a session run the chat

`session::sessions` and `session::chat` put the pieces above together. A session is an actor that owns one open chat: it asks the model, keeps a queue of what the person sends meanwhile, runs their `!` commands, saves each turn, and publishes the chat as a `View` each time it changes. Your front end sends it what the person does and draws the view.

```rust
use acton_ai::session::chat::{Submit, CLOSE_LIMIT};
use acton_ai::session::row::Question;
use acton_ai::session::sessions::{OpenSession, Sessions};

// Once for each runtime.
let sessions = Sessions::start(&runtime).await;

let opened = OpenChat::named("work").or_create().ask(&store).await?;
let conv = opened.conversation(&runtime).build().await;
let session = OpenSession::new(&runtime, &conv)
    .saved_as(&opened, &store)
    .with_rows(opened.rows(&store).await?)
    .with_commands(ShellOptions::new().dir(&workspace))
    .ask(&sessions)
    .await?;

// What the person does goes to the session's actor.
if let Some(chat) = session.running().await {
    chat.ask(Submit::new(Question::new("What is in here?"))).await?;
}

// Draw the newest view, whenever there is one.
let mut view = session.watch();
while view.changed().await.is_ok() {
    window.draw(&view.borrow_and_update());
}

let left = session.close(CLOSE_LIMIT).await;
```

- **What is sent while a turn runs** goes into that turn at its next pause, as described under [adding to a turn](#add-to-a-turn-while-it-runs), or after it. `Submit::going(Goes::AfterTheTurn)` always waits. `TakeBack` returns a message that waits.
- **Commands** run only when you allow them with `with_commands`. Then what begins with `!` runs as the person, outside the sandbox. Use it only where a person types. The model reads what a command printed without the keys and sign-in tokens your runtime knows. `Submit::printing_to` names the actor that shows the output.
- **What your front end does itself**, such as showing a receipt or clearing the chat, can wait in the same queue. Send an `Errand::new("/receipt", &front_end)`. When its turn comes, that actor is sent `YourTurn`, and the session goes on at `ErrandOver`, or when the actor stops. `view.errand` shows it meanwhile, and `TakeBack` returns one that waits.
- **When the person picks another model that has to start first**, send `Pause`, and `Resume` once it has taken over. If it did not, send `Hold` before `Resume`: what waits was meant for that model, so it stays until the person sends it with `SendNext`. An errand among it waits too. What the person sends after that goes at once.
- **A save that fails** does not end the chat. `view.unsaved` names what is not saved and why, and it goes with the next save.
- **Several front ends** can show one chat. `FindSession::named("work")` gives the session that runs, and every copy of a `Session` sees the same view.
- **Several chats at work** in one runtime share its workspace, and can change the same files. Nothing is locked. `view.others_at_work` has the conversations of the other open chats in which a turn or a command runs. Say so where the person answers a call: `FindSession::of(conversation)` gives the session, and its `name()`.
- **Closing** stops what runs, saves, and lets go of the store's claim. `close` gives the last view, whose `unsaved` names what the store does not have. A runtime that shuts down does not close its sessions for you.
- **When the person leaves a chat that works**, `session.close_when_done()` lets it go on. Nothing is stopped: the turn ends, what waits behind it goes, and then the session closes by itself. `view.still_open` says what keeps it open for now. A question for the person does (`StillOpen::Asks`), and so do messages that don't go by themselves (`Waits`) and anything the store did not take (`NotSaved`). Tell it again to have it try that save once more. Go on holding what `attend` gave you if the person can still be asked, because without it a call that needs a yes is refused. When they come back, `session.stay_open()` takes it back. If it returns `false` the chat had begun to close, and by then nothing is left of the session: open the chat again. For work on the chat that the session does not know of, and in a second front end that shows it, keep what `session.hold_open()` gives you while it lasts.
- **When a signal ends the program**, because the terminal was closed or the system shuts down, `acton_ai::ending::EndSignals` tells you. Call `listen` once as the program starts and wait for `next()`. Then `session.cut_off(limit)` saves the answer as far as it got, and `signal.exit_code()` is what to exit with. A signal the program was started to ignore, as `nohup` does with a hangup, stays ignored.
- **When the program is killed**, or the machine loses power, the chat comes back with the message. The session has the store keep a question as soon as its turn begins, and the turn's calls as each begins and ends. The next one to open the chat finds the answer with `Ending::CutOff` and its calls in `answer.tools`: one without a `result` had begun, and may have partly run. `TryAgain` works, and the model is told of those calls. Nothing is tried again by itself. The answer's words since its last call are lost, and so are messages that waited, messages added to the turn, and a command that ran. While a turn runs its note says `CutOff` too, so a program that only reads the store has to ask whether the chat is open somewhere. Where a folder can't be locked, that can't be told.
- **When the actor stops by a fault**, its supervisor starts it again. It takes the chat up from the last view: a turn that ran is stopped and kept with what it had written, what waited goes on, and what was not saved is saved. Ask `session.running()` for the actor each time you send, because it is another one then. It waits while the actor starts.
- **Files the tools change** are kept as they were with `keeping_files(&kept)`, where `kept` is a `kept_files::KeptFiles` actor. Its list names each turn as `answer.turn` does. Where files cannot be kept, the chat goes on without.
- **Project memory** comes in with `with_memory(&memory, told)`, where `memory` is the chat's `ProjectMemory` and `told` its answer to `WhatWasTold`. The facts follow your system prompt. What others change while the chat is open is told before the next question, and is a `What::MemoryChanged` row: the text the model read, with how many facts were saved, corrected and forgotten, and how many changes did not fit. Another try at a question brings no news. It waits for the next question.
- **Skills** need no call here. In a runtime with `skill_folders`, the session looks at the folders before each question. When a skill came, changed or went since the model last heard, the model is told before the question, and there is a `What::SkillsChanged` row with the text and the names. A skill whose new text the person has yet to agree to is gone for the model, and `SkillsTold::to_agree_again` names it for the person. A chat that is opened again compares the skills with what its history says of them: what the model listed, read and was told. No other skill that waits for the person's word is in it. If nobody could look in time, the question goes with the skills known so far, and `went_without` has `Without::Skills`.
- **What the next question is sent with:** ask the session `session::next::NextIsSentWith`. The `SentWith` has the provider, the sampling settings, the limit on tool rounds and the whole system message in its parts, read from where the question itself gets them. Nobody is asked anything for it: an instruction file that waits for the person is left out, and `waiting` names it. A chat in which something runs or waits answers `NotSaid::Busy`. During an errand of yours it answers, whatever waits.
- **Instruction files** such as `AGENTS.md` come in with `with_instructions(&files)`, where `files` is an `InstructionFiles` actor. Those in force are looked up for each question. Your front end still shows the files and sends that actor the person's answers. While somebody attends the chat, a question waits until the person has answered about each new or changed file, put it off, or stopped the question. `view.asked_files` names the files that wait. With nobody there the question goes without them. With memory or instruction files the session writes the system prompt, so build the conversation with your own text alone.
- **What does not come in time** is left out, and the question goes without it. `view.went_without` names it and says why. Show it: without the instruction files, the model did not read the project's rules.
- **What an answer took** is in `answer.receipt`: how long, the tokens, the cost at the setup's prices, and where the caps stand that hold for its provider. `Cost::NoPrice` and `Cost::NotReported` are not zero. When `receipt.incomplete` is true, the token counts are a least, because a request broke off or its provider counted nothing: say so beside them. It is saved with the turn. `receipt.agents` says how far the figures are whole. With turn records they include what agents used for the turn, and `Agents::Counted` has the agents' share. `Agents::LeftOut` means that agents worked and the figures are without them, and `Agents::NotSaid` that an older version saved the chat and nobody knows. Show both: the answer may have cost more.
- **How full the chat is** is in `view.room`: the tokens its history took when the model was last asked, and the room the model has for it. `room.percent()` is the share, and `None` when it is full: older messages are then summarized or left out. After a move to another model nothing is known until that one has been asked.
- **Turn records** come in with `with_records(&records)`, where `records` is a `TurnRecords` actor that you have asked to `KeepConversation`. The session begins and ends each record, and lets go of the conversation when it closes. The last record is then written before anybody else can open the chat. `answer.turn` names the record.
- **How the last turn ended** is in `view.last_turn`, in the same view in which its answer becomes a row. It has the engine's own `CollectedResponse` or `ActonAIError`, what the record says, and whether the model said goodbye with the exit tool. It is not saved.
- **When an answer breaks off**, another request goes out in its place, and what the first one wrote is taken out of `view.turn`'s `text`. It is what stands after `round_at`. A front end that draws the text anew has nothing to do. One that can't take back what it printed compares what follows `round_at` with what it printed, and says that the answer starts over.
- **When another provider answered**, because the chat's own could not and has a [failover chain](/docs/providers-and-configuration), `view.last_turn` has it in `news_of_stand_ins`: who did not serve, why in our own words, and who answered instead. Each is there once, however many rounds and turns it goes on, and again when the reason or who answers changes, or when the provider had answered in between. So show what is there, and nothing else. `answer.stand_in` names who gave an answer in the place of `answer.answered_by`, and is saved with the chat. `view.stand_in` names who answers now, until the chat's own provider has answered again or another one is chosen.
- **A tool that lets go slowly** keeps a turn from ending, for ten seconds at most. The turn stays in `view.turn`, and the tool without a result is the one it waits for.
- **Images a provider refuses** are left out, and the turn goes on without them. `images_left_out` of the `Answer` names them. Show it. It is not saved with the chat.
- **A stopped question** stays in the chat, also when it was stopped before it was sent. `TryAgain` puts it to the model where it stands. A question with an image that no model takes is refused as `Refusal::Image`, so that the person can change it.
- `SessionOpened`, `TurnSaved` and `SessionClosed` are broadcast for other actors, and `NoteSaved` for a saved command.

From the moment a session has a conversation, only the session sends to it.

**What the chat asks.** While a front end holds the `Presence` that `session.attend()` returns, the chat's questions come to the session. `view.asked_calls` holds the tool calls that wait for a yes, and `AnswerCall` answers one. Draw every question in that list. Where `each_time` is true the person is asked about every such call, and `Answer::Always` is a yes to that one alone: don't offer it. One for a call of the turn that runs can stand beside that call. One an agent asked has its name in `agent`, and `begun_by` names the chat's turn it works for, however many agents are between them. An agent can also ask when no turn runs, or for a turn that is over, so give a question that fits no turn a place of its own. The first answer counts, whichever front end gives it. When the last `Presence` is dropped, open questions are refused. A chat nobody attends asks whoever staffs the approval desk for the whole runtime.

`answer.for_agents`, and `turn.for_agents` while the turn runs, keep the calls the person was asked about for an agent that worked for the turn, with who called and what was decided. They are not in `answer.tools`, which holds the chat's own calls. A question nobody answered, because the turn was stopped for example, stays `Consent::Unanswered`. The list is saved with the chat. What an agent did without asking is not in it.

**Model, effort and temperature.** Send `ChooseForConversation` to change one for this chat, from the next question on. It is saved with the chat. `view.settings` has what the chat uses, with where each value came from.

```rust
use acton_ai::config::conversation::ConversationChoice;
use acton_ai::session::choices::{ChoiceMade, ChooseForConversation};

let large = runtime.provider_info("large").expect("it is configured");
let choice = ChooseForConversation::new(ConversationChoice::provider(&large));
if let ChoiceMade::Refused(why) = chat.ask(choice).await? {
    window.say(&why.to_string());
}
```

A provider or an agent can take the chat somewhere else, and with the next message everything said so far goes there. The session refuses that with `NotChosen::SentElsewhere { to }` until the choice names the place. Ask the person, then choose again:

```rust
if let ChoiceMade::Refused(NotChosen::SentElsewhere { to }) = &made {
    if window.ask(&format!("Send this chat to {}?", to.host().unwrap_or("another place"))).await {
        chat.ask(choose.agreed_to(to.clone())).await?;
    }
}
```

`view.sent_elsewhere_as(agent, &providers)` says it beforehand for an agent, and `ProviderInfo::location` for a provider. Pass on the place the person was shown. A chat with nothing in it, and a move to this machine, need no yes.

Nothing overtakes a choice. While `view.settings.choosing` is true, nothing goes to a model, and what the person sends waits in the queue. If a move to another provider is refused, the messages that waited stay in the queue. `view.settings.not_made` says why, and `SendNext` sends the first one to the provider the chat is still on. A turn that is running when the chat moves finishes on the provider it started with, and messages sent after the move go to the new one.

A chat keeps the provider that answers its first question. When the default changes later, new chats start on the new one, and chats that are already going stay with their model. In a chat with no provider of its own the default answers, or the one your front end names with `OpenSession::standing_in`.

The provider a chat keeps can be gone when it is opened again. `view.settings.provider` says what comes of that:

- `OpensOn::ToAdd`: a further model that nobody saved. The session adds it again, and what the person says waits meanwhile. If it is refused, `view.settings.not_added` says why, and the model counts as gone. A front end that lists every model it uses passes `OpenSession::with_every_model_listed`, and then nothing is added.
- `OpensOn::Instead`: the provider that stands in is on this machine, or nothing was said in the chat yet. The chat goes on, so tell the person.
- `OpensOn::AskFirst`: what stands in is not on this machine. Nothing is sent until the person has chosen a provider, with `ChooseForConversation` and the place they agreed to. The choice is kept with the chat.

**Settings the model proposes.** Start a `SettingsTool` with `Asker::of_the_chat()`, install it in the conversation, and pass it to `OpenSession::with_settings_tool`. What the model proposes is then in `view.asked_settings`, and `AnswerSetting` answers it: no, for this chat, or saved as the default. The session makes the change. Add `.saying(words)` to a no when the person wrote something with it: the session adds the words to the running turn as their next message, so the model acts on them, and they are shown and saved as theirs.

### What a turn's tools returned

A conversation keeps each turn's tool work in its history: the model's requests for tool calls and what each call returned, between the message and its answer. A later turn can then use what an earlier one read or ran without doing it again. Ask a chat to read three files and then which is longest, and it answers from what it read.

**What it costs.** Every later request carries those results. Measured with a turn that read this repository's `README.md`, `Cargo.toml` and `src/lib.rs` (27 KB, about 7,200 tokens): the next turn's request held 6,907 tokens of history, where it held 46 with tool work not kept. That is paid on each later request until the results give way. A provider that caches prompts charges its cached rate for them after the first request, since the history is the same bytes each time; a provider without a cache charges the full input price.

**The cap.** The results may take a quarter of the context window, or `tool_history_tokens`. When a turn ends with them over that, the oldest are replaced by a line saying the output was dropped, until half of the cap is left. The calls stay, so the model sees what it did and can run one again, and the newest turn's results are never among them. Trimming to half, and only when the cap is passed, leaves the history unchanged for many turns in a row, which a prompt cache needs.

**When the window fills.** What is given up, in order: what earlier turns' calls returned, oldest first; then whole earlier rounds, a request for calls together with its results; and only then what was said, as described under [Context window management](#context-window-management). The work of the turn in hand outlasts all of it.

**A turn that did not finish.** A turn that fails or is cancelled leaves the tool work it had done after its message. A call that was running is kept with the result `stopped before it finished; it may have partly run`, since it may have changed something. When the person stopped it, the result says so: `the person stopped this before it finished; it may have partly run`. A call that something or somebody was still deciding about never ran, and its result says that: `stopped before it began; it did not run`, or `the person stopped this before it began; it did not run`. A chat session does that by itself, and `Conversation::stop_for_the_person` does it for a conversation you run. A call whose turn had not come yet is left out.

**What is stored.** An application that saves `history()` now saves what the tools returned, the contents of files included. `acton-ai chat` saves it in the session database with the keys and sign-in tokens it knows replaced by `[redacted]`. Any other secret a command printed or a file held is stored as the tool returned it.

To keep only messages and answers:

```toml
[context]
keep_tool_rounds = false      # every conversation of the runtime
# tool_history_tokens = 32000 # or keep it, with a cap of your own
```

```rust
let conv = runtime.conversation()
    .keep_tool_rounds(false)
    .build()
    .await;
```

`acton-ai chat --no-tool-history` does it for one chat. Agents are not conversations and keep prompts and final answers as before.

### Save what a turn added

`history()` is the whole conversation. To save only what is new, keep a `Saved` beside it: how far the conversation is in the store. When a turn is over, `Saved::added` gives the messages it added, also when a summary left the history shorter than before.

```rust
use acton_ai::memory::SaveSessionTurn;
use acton_ai::session::turn::{Attempt, Saved};

// Everything in a chat you just opened, or just created, is saved.
let mut saved = Saved::all_of(&conv.history());

let response = conv.send("Tell me more about its memory model.").await?;

let added = saved
    .added(
        &conv.history(),
        &conv.added_while_it_worked(),
        Attempt::First,
        &response.compactions,
    )
    .cleaned(&runtime.secrets().await);
if !added.is_empty() {
    let after = added.once_saved();
    let turn = added.into_session_turn("main", conversation_id.clone());
    store.ask(SaveSessionTurn { turn }).await?.result?;
    saved = after;
}
```

- After a turn that failed or was stopped, call `conv.sync()` first. The conversation may still be adding the tool work it did.
- `added_while_it_worked()` is what the person [said while the model worked](#add-to-a-turn-while-it-runs). It is saved with what came back.
- When you send a message again with `TurnOptions::again()`, ask `saved.awaits_answer(..)` first. If it says yes, pass `Attempt::Again`, and the message isn't saved a second time.
- `Saved::at(rows)` also makes the store refuse a second copy of the same turn. Start with the session's `message_count`. A chat from [`OpenChat`](#open-a-saved-chat) does this with `saved()`.

**Keys.** `ActonAI::secrets` gives the provider keys and sign-in tokens the runtime knows, and `cleaned` replaces them with `[redacted]` in what the person sent, the summaries, the tool work and the answer. Another secret that a command printed or a file held is stored as it is. A key that is only a word made up for a server on this machine isn't a secret and stays. For a server on a private network only a well-known placeholder such as `lm-studio` stays, because a server there can check its key.

A `FactStore` cleans project facts itself. Start it with `runtime.secret_source()`, which it asks before each write. A program without a runtime uses `SecretSource::from_config(&config)`.

To write a project's facts to a file, as `acton-ai memory export` does, ask the store with `ExportFacts`. The answer is a `FactExport`: the facts and every line of their history, read at one moment. `export.to_json()` gives the file's text, and `serde_json::from_str::<FactExport>` reads such a file again.

`acton-ai chat` saves this way. The file behind the Up key is cleaned the same way as you type, and only you can read it. While the chat is open, Up still brings back exactly what you typed. A line that an earlier version wrote stays as it is.

A message you had begun is kept too, with the pictures beside it. Close the window halfway, and it is in the box when you open that chat again. Known keys are taken out of it, and the chat says so. At the line prompt (`ACTON_AI_CHAT_UI=classic`) only pictures you copied are kept: the chat sees a line once you enter it.

### Keep what a turn showed

The messages of a saved turn don't hold everything a person saw of it: how it ended, who allowed a tool call, what it took, and the text of an answer they stopped. The session store keeps one text of your application's own with each turn, and `acton_ai::session::note` is a ready format for it. An application that writes it can show the chats of another one that does.

```rust
use acton_ai::memory::SessionTurn;
use acton_ai::session::note::{self, AnsweredBy, Ending, Note, Sent};

// When you save the turn. `question` is its place among the questions, from 0.
let mut kept = Note::ended(Ending::Stopped);
kept.shown = Some(text_so_far);
kept.answered_by = Some(AnsweredBy::new("local", "gemma3:27b", Sent::Here));
let secrets = runtime.secrets().await;
let kept = kept.cleaned(&|text| secrets.taken_out_of(text)).clipped();
let mut turn = SessionTurn::new(name, conversation_id, asked, answered);
if let Some(kept) = kept.for_turn(turn_id, question) {
    turn = turn.with_note(kept);
}

// When you open the chat, with what `LoadConversation` and `LoadTurnNotes` gave.
let notes = stored.iter().filter_map(note::read);
let tries = note::by_question(notes, note::questions(&said));
```

- `cleaned` takes a function that gives a text back without your keys and tokens, or `None` to leave it. `Secrets` has one. Call it before `clipped`: a text that is cut first can end in half a key.
- `clipped` keeps the start of what is too long, says how long it was, and stays within what the store takes.
- `read` gives `None` for a note it can't read, such as one in a newer format. Draw that turn from its messages.
- A question that was tried again has one note for each try.

### Let a saved chat go on from an earlier message

A person who wants to ask something differently goes back to a message of theirs. Send `BranchSession` to the `MemoryStore`: the session goes on with the messages before that one, and what it had is kept as a chat of its own, with every message.

```rust
use acton_ai::memory::{BranchSession, SessionBranch};
use acton_ai::types::ConversationId;

// `keep` messages stay. The one after them is the user message gone back to.
let conversation = ConversationId::new();
let branch = SessionBranch::new("main", conversation.clone(), keep, holding, "main-before-1431")
    .with_title("main, before 14:31")
    .with_notes(turns_before)
    .before_message(&asked);
let branched = store.ask(BranchSession { branch }).await?.result?;

// The next turn is saved here.
let position = branched.session.message_count;
```

- Save every turn first. `holding` is how many messages you believe the store has. If it has another number, nothing is changed and the error's kind is `TurnOutOfPlace`.
- The session keeps its name, settings, system prompt, title, project and scheduled entries. The old chat gets a copy of the settings, prompt and project, and the name you gave, or the first free one of `name-2`, `name-3` and so on.
- Messages keep their times. A summary goes along with the messages it stands before. A position after which no user message stands is refused with `NoMessageToGoBackTo`.
- The old chat is claimed for your store. Copy what else belongs to it, then let it go with `ReleaseSession`.
- You can send the same request again when you got no answer. The store goes back once.

`SessionInfo::set_aside` and `SessionSummary::set_aside` say that a chat was set aside: for which conversation, when, and before which message. While its `folded` is true, `OpenProjectSession` doesn't choose that chat, and a list can show it under the one that took its place. It counts like any other again when it gets a new turn, or when the chat that took its place is deleted. `session_entries` works out from a list of summaries which chat each earlier version belongs under, however many times the person went back.

Deleting a chat doesn't delete the same words in the others. Ask with `AlsoIn` which other sessions hold some of the same messages, and tell the person before they confirm.

Files the tools changed are not changed back. [`PutBack`](#keep-the-files-a-turn-changes) does that.

---

## Keep the files a turn changes

`KeptFiles` is an actor that copies each file before `write_file` or `edit_file` changes it. Afterwards it says what each turn changed, and whether each file is still as the model left it.

```rust
use acton_ai::kept_files::{KeepFilesOf, KeepTurnFiles, KeptFiles, KeptFilesConfig, ListChanges};

let config = KeptFilesConfig::new("/home/me/app/kept")
    .with_sessions_in(&store, "/home/me/app/sessions.db");
let kept = KeptFiles::start(ai.runtime(), config).await;
kept.ask(KeepFilesOf::new(conversation.clone())).await?.result?;

// Before each turn
let turn = TurnId::new();
let files = kept.ask(KeepTurnFiles::new(conversation.clone(), turn.clone())).await?;
let options = TurnOptions::new().turn_id(turn).keep_files(&files.result?);
conv.send_with("Split the parser into two files.", options).await?;

// When the person wants to go back
let changes = kept.ask(ListChanges::new(conversation)).await?.result?;
```

Each `FileChange` has the path, whether the file was there before the turn, and how it is now:

| `FileNow` | What it means |
| --- | --- |
| `AsLeft` | It is as the model left it. |
| `CommandToo` | A command ran after the model wrote it, and it was changed or removed while that ran. The person may have saved it in that time too. |
| `ChangedSince` | Somebody else changed it. |
| `Gone` | Somebody else removed it. |
| `NotKept(why)` | There is no copy: it was too large, say, or the disk was full. |

- **Turns that are missing.** A turn that is not on the list was not kept, or the size limit removed it. Say so instead of saying that it changed nothing.
- **Commands.** `TurnChanges::others` counts the calls that may have changed files nobody can name. A tool of your own counts as one unless its executor says otherwise in `may_change`.
- **When keeping fails.** The turn goes on. A tool waits at most two seconds for a copy.
- **Going back.** After `BranchSession`, send `CopyKept` so that the new conversation has the changes of the turns it took over.
- **Deleting.** Copies go with their session when the `MemoryStore` is in the same runtime. Where it is in another, start a `RecordsRemover` there with `RecordsConfig::with_kept_files`. With `with_sessions_in`, copies of sessions that are gone from that database are removed at the start, once nothing was kept there for a day. A chat that is not saved yet keeps its copies that way.

The copies hold whatever was in the files. Close the folder to the model's file tools with `ActonAIBuilder::shield_from_tools`.

To let a person choose where to go back to, join the list with the chat's [rows](#draw-what-was-said):

```rust
use acton_ai::session::back;

let rows = chat.rows(&store).await?;
for point in back::points(&rows, &changes) {
    // What the model did for this message, for a list of messages.
    screen.point(&point.message.text, point.asked, &point.by_it);
    // What going back to before it would undo, for the question after it.
    let undone = &point.since;
}
```

- **`since.before`** is the turn to go back to before. It is `None` when nothing is known of what was changed. Then only the conversation can go back.
- **`since.files`** has each file once, as it was before the first change that is known.
- **`since.others`** counts the commands and other calls that are not undone, and **`since.unknown`** the turns that are not on the list. Say both before the person chooses.
- **`since.facts`** counts what those turns changed in project memory. That stays.
- **`back::undoable(&changes)`** is the going back that can still be undone. There is none once another turn has run, or once every file is as it was before the going back, because the other of the two chats undid it.

To go back, name the turn whose changes go, with everything that came after it. Files that somebody else changed or removed stay, unless the person picks them from the list:

```rust
let mut back = PutBack::new(conversation.clone(), turn);
for file in picked_by_the_person {
    back = back.and(file);
}
let restored = kept.ask(back).await?.result?;
```

- `restored.put_back` names each file that went back, and how it was found. For one that was `CommandToo`, tell the person how to undo this: they may have saved work in it while the command ran.
- `restored.left` names each file that stayed, and why.
- `restored.undo` is the turn to name in another `PutBack` to undo this one, in the same conversation, or in one that took it over with `CopyKept`. What was there is always kept first, and a file for which that fails stays. The list shows it with `going_back` set.
- Files the model made are removed. Folders stay.
- Nothing goes back while a turn runs. A turn counts as running for as long as something holds its `TurnFiles`, so don't keep one yourself.
- With `BranchSession`, put the files back in the old conversation first. You can undo it there, and in the new conversation too once that has taken over `restored.undo` with `CopyKept`.
- Each file is looked at again right before it is replaced. A program that writes it in the instant after that loses what it wrote.
- A new file takes the place of the old one, with the same permission bits and nothing beyond them. Another owner, access lists and extended attributes are not carried over, and a hard link to the old file keeps the old content.
- A crash in the middle can leave a file named `.acton-ai-turn_…` beside the original. It may be deleted.

### Go back in an open chat

A [session](#let-a-session-run-the-chat) does all of this itself, in the right order. Ask it where it can go, show the person the points, and send what they picked:

```rust
use acton_ai::session::back::{ConversationBack, GoBack, WhereTo};

let chat = session.running().await.expect("the chat is open");
let places = chat.ask(WhereTo).await?.places;

// After the person picked a point, and both the files and the conversation.
let mut back = GoBack::both(point.at.clone(), "main-before-1431").titled("main, before 14:31");
for file in picked_by_the_person {
    back = back.naming(file);
}
let went = chat.ask_with_timeout(back, Duration::from_secs(300)).await?.result;
```

- **`GoBack::files`**, **`GoBack::conversation`** and **`GoBack::both`** say what goes back, and **`GoBack::undoing(turn)`** undoes the last going back on files, which `places.undo` names.
- **`Work::goes_back`** gives the files that go back by themselves, **`asks_for`** those that stay unless the person names them, and **`stays`** those that stay in any case.
- An `Err` says why nothing was changed: a turn runs, a message waits, or something could not be saved, say. Going back never stops a turn.
- While the chat goes back, `View::going_back` is true and `Submit` is refused with `Refusal::GoingBack`.
- After `ConversationBack::GoesOn` the session is over. Open the chat again by its name, and put `went.message` in the input box. Everybody else hears of it from `SessionClosed::goes_on`. The new conversation has the "always" answers of the old one and the copies of its files.
- `FilesBack::Unknown` means that nobody knows which files went back, as when a disk doesn't answer. Say so. The conversation stays then.
- The model is told which files changed, or which changes still stand that it no longer sees. The note is saved with the chat and is a row, `What::Noted`.

## Context window management

Every turn of a `Conversation` sends the **entire accumulated history** to the LLM. Without bounds, a long-lived session eventually exceeds the provider's context window and fails at the model boundary, and token cost per turn grows linearly with session length.

By default, acton-ai truncates the history to fit a configurable token budget using the `KeepSystemAndRecent` strategy: the system prompt and the newest user message are kept, and older exchanges are dropped until everything fits. It checks at the start of a turn and before every round inside one, so a long run of tool calls loses its oldest rounds and never the request it is answering. `KeepRecent` keeps the newest user message too, but drops the system prompt once the history outgrows the budget.

In a session the newest user message is often a short one such as "continue", and the request it refers to is much older. So what you said earlier is kept ahead of the model's own turns and tool output: your first message, then your others from the newest back, in up to a quarter of the budget. When the turns around them are dropped, they are sent under a line that begins `[earlier messages dropped]` (`memory::EARLIER_REQUESTS_NOTICE`), which tells the model that the replies between them are gone. This costs no extra request. A history is only trimmed this way when [auto-compaction](#auto-compaction) is off or could not keep it within the window; compaction keeps a summary of what was dropped.

The estimate counts text, images, and the name and arguments of each tool call. The tool definitions sent with every request are counted too, and come out of the budget before any message does.

### Default budget

Each provider gets its own budget, sized to its model. The runtime works it out at `launch()` time, and the first of these that applies wins:

1. A window passed to `ActonAIBuilder::context_window`.
2. `context_window_tokens` on the provider.
3. `[context] max_tokens` in `acton-ai.toml`.
4. The model's real window, which the runtime finds for you:
   - For a model served by its own vendor (Anthropic, OpenAI, Google, DeepSeek, xAI, Mistral, Groq, Cerebras), a table built into the crate. No request is made.
   - An [Ollama provider](/docs/providers-and-configuration#ollama) has the model loaded with 16,384 tokens, or keeps a size of 8192 or more that the server already gives it.
   - For any other model, the provider's server is asked once at launch. A llama.cpp server, LM Studio, vLLM and OpenRouter all say how much the loaded model takes, and so does Anthropic's Models API for a model newer than the table.
5. 8192 tokens, when nothing above is known. The runtime logs a warning that names the provider, because this is almost certainly smaller than the model's real window.

A setting of yours always wins over what the runtime finds. Set `context_window_tokens` when you want less than the model can hold, for example to cap cost per request, or when your server does not report a size.

Out of the window, room is held back for the reply: the provider's `max_tokens` where a quarter of the window covers it, which is every window from 16,384 tokens up at the default of 4096. A smaller window holds back a quarter, and no less than 2048 tokens or half of itself. `[context] reserved_for_response` overrides it. Some models take less input than their window less the reply, and for those the smaller figure is the budget.

That reserve is the least a reply gets, when the history has filled the rest. Each request asks for a reply as long as its own prompt leaves room for, up to the provider's `max_tokens`. Early in a session, a model with an 8192-token window can still write a 4096-token reply, such as a whole file in one `write_file` call. A reply that does reach its limit in the middle of a tool call is not run: the model is told it was cut off and to do the work in smaller steps.

A local server reports the context it loaded the model with, which is often smaller than the model's trained size. That is the number that matters: a server cuts a longer prompt short without an error. An [Ollama provider](/docs/providers-and-configuration#ollama) is different, because Ollama takes the window on each request: the runtime has the model loaded with 16,384 tokens where the server would give fewer than 8192, or with `context_window_tokens` when you set it. For llama.cpp, start the server with a larger `--ctx-size` and the runtime picks it up at the next launch.

To see what was chosen, read the `context window resolved` log line at launch, or call `ActonAI::context_window_for(provider)` and `ActonAI::context_window_source(provider)`.

### A window too small to work in

The built-in tools and the default system prompt take about 2,400 tokens of every request. A window that leaves under 8,000 tokens for the prompt (`memory::WORKABLE_PROMPT_TOKENS`) still runs, on a history a few steps long. The runtime logs a warning at launch that gives the size, says where it came from and names what to raise. `ActonAI::small_window_notice(provider)` returns the same text, for an application that keeps its log off the screen.

Ollama used to be where most people met this: it loads a model with 4096 tokens on a machine with less than 24 GiB of video memory, whatever the model was trained for. A provider of `type = "ollama"` now asks for 16,384 itself. You still see the warning when the machine has no memory for more than the server's default, when the model was trained for a small window, or when you reach Ollama through its OpenAI-compatible endpoint, where the window is the server's to set:

```sh
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

A larger window takes more memory. Measured with `qwen3:4b` (Q4_K_M) on Ollama 0.40: 3.3 GiB at 4096 tokens, 4.0 at 8192, 5.1 at 16,384, 7.4 at 32,768 and 12.2 at 65,536. On a server that only reports its size, setting `context_window_tokens` higher than the model is loaded with does not help: acton-ai then sends prompts that the server cuts short without saying so.

When the newest tool result is larger than the room left, the model gets its start and its end, with a line in between that says how many characters were left out and how to ask for a smaller piece. Older results that no longer fit are replaced whole by a line that says they were dropped.

The default token estimator is `tiktoken-rs`: `o200k_base` for GPT-4o / o-series models, `cl100k_base` for GPT-4 / GPT-3.5, and `cl100k_base` as a fallback for Anthropic and Ollama models (accurate ±10% — sufficient for budgeting).

### What a larger window costs

Every request carries as much history as fits in the window. With a model that holds a million tokens, a long run of tool calls keeps all of its tool output and sends it again on every round, so each request is far larger than it was when the window was 8192 for every model, and it is billed that way. Providers that cache a repeated prompt charge less for the part they have seen, and not every provider does.

Two settings bound it:

```toml
[providers.claude]
type = "anthropic"
model = "claude-opus-5-6"
context_window_tokens = 200000   # send at most this much, whatever the model holds

[budget]
total_usd = 5.00                 # stop the run when it has spent this
```

A smaller window drops the oldest tool output sooner. A budget lets the run use the whole window and stops it at a figure you chose; it needs a price for each provider under `[providers.<name>.pricing]`.

### Configuring via TOML

```toml
[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"
# No size here: the runtime has Ollama load the model with 16,384 tokens,
# or keeps a larger size the server already gives it.

[providers.claude]
type = "anthropic"
model = "claude-sonnet-4-20250514"
context_window_tokens = 100000   # optional: use less than the model's 200,000

[context]
# max_tokens = 8192              # one size for every provider that sets none
reserved_for_response = 1024
strategy = "keep-system-and-recent"   # "keep-recent" | "keep-system-and-recent" | "keep-ends"
```

### Overriding or opting out in code

```rust
use acton_ai::prelude::*;
use acton_ai::memory::{ContextWindow, ContextWindowConfig, TruncationStrategy};

// Custom window for the whole runtime
let cw = ContextWindow::new(
    ContextWindowConfig {
        max_tokens: 16_384,
        truncation_strategy: TruncationStrategy::KeepEnds,
        reserved_for_response: 2048,
        tokens_per_char: 0.25,
    }
);

let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen2.5:7b")
    .context_window(cw)
    .launch()
    .await?;

// Or opt out entirely (unbounded history per turn — the pre-wiring behavior)
let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen2.5:7b")
    .without_context_window()
    .launch()
    .await?;
```

Per-`Conversation` overrides work the same way:

```rust
let conv = runtime.conversation()
    .system("You are brief.")
    .without_context_window()    // this conversation ships full history
    .build()
    .await;
```

### Changing the window while a runtime runs

The windows, the summaries policy and the round limits follow the configuration. When a change to it is made through the runtime, with `ActonAI::change_settings` or `/settings` in the chat, the runtime sizes them again by the same precedence as at launch and broadcasts `LimitsChanged`:

| Setting | What follows |
|---|---|
| `context_window_tokens` on a provider | That provider's window |
| `[context]` `max_tokens`, `reserved_for_response`, `strategy` | Every provider's window |
| `[context]` `auto_compact`, `compact_threshold`, `keep_recent_turns` | The summaries policy |
| `[defaults]` `max_tool_rounds`, `max_repeated_rounds` | The round limits a new prompt starts with |
| `[providers.NAME.pricing]` | What the runtime's spending is counted with, unless the program set the price or the caps |

A turn reads its limits once, when it starts, and keeps them until it ends. The next turn takes the new ones, and a conversation cuts its history to the window in force when its turn starts.

What your code fixed does not follow: a window given to `ActonAIBuilder::context_window` or a runtime launched `without_context_window`, a policy given to `compaction` or `without_compaction`, a round limit set on the builder, and a window a `ConversationBuilder` gave its conversation. `windows_follow_configuration()`, `summaries_follow_configuration()` and `round_limits_follow_configuration()` say which it is, and the settings list marks an entry `AtOnce` only where it follows. `keep_tool_rounds` and `tool_history_tokens` are read at launch.

A provider's server is asked about the new size only when nothing known answers the question: a setting that fixed the size was taken away and the server was never asked, or the server loads the model with the window, as Ollama does. It is asked from a task, one question a provider at a time, and the old window stays in use until the answer is there. A size set while the server is still answering for another is asked for next, so the provider and the runtime end on the size set last. When the server says the model cannot have the size, the window stays as it was and `WindowKept` is broadcast with the server's reason. The setting stays as it was saved, and the next launch refuses it.

A provider whose server takes the window on each request, as Ollama does, goes on naming the size a turn started with until that turn ends. The server can then load the model a second time, once for the rest of the turn and once for the next one. A request that a rate limit sends to the provider's `fallback_model` names that model's current size.

```rust
#[acton_actor]
struct Status;

status.mutate_on_sync::<LimitsChanged>(|_actor, envelope| {
    for provider in &envelope.message().windows {
        // Read the new size with `ActonAI::context_window_for(provider)`.
    }
});
status.handle().subscribe::<LimitsChanged>().await;
```

A change made by editing the file by hand is not seen by a running runtime.

### Observing truncation

When history is actually clipped, a `tracing::warn!` fires once per turn with the drop counts. With `-v` on the CLI:

```text
WARN acton_ai::conversation: truncated conversation history to fit context window
    dropped_messages=12 dropped_tokens=4231 kept_messages=8 kept_tokens=7801 max_tokens=8192
```

---

## Auto-compaction

A history most easily runs away **inside** a turn: a turn that works through tools appends an assistant turn and every tool result on each round. Truncation keeps such a turn within the budget by dropping its oldest rounds, and the model loses what it learned in them.

Auto-compaction summarizes them instead. When the running history crosses a fraction of the available budget, the prompt loop — between rounds, never while a tool exchange is in flight — sends the older history back to the **same provider** with a fixed summarization prompt, and splices the model's own summary in where the elided messages were, keeping the last few exchanges verbatim:

```text
[system]   kept as-is, never elided
[user]     "[conversation compacted] Earlier messages were summarized…"
           followed by the provider-written summary of everything removed,
           then "[the user's own words] …" and what the user asked, word for word
[ ... ]    the last N exchanges, verbatim
```

A summary is a paraphrase, and the exact paths, figures and output formats of a request are what a paraphrase loses. So the request the turn is working on is never left to the summary: it rides along in the same message exactly as it was written, through one summary after another. The user's earlier messages in a session ride along too, the first one and then the newest back, in up to a quarter of the budget. That is the same rule [truncation](#default-budget) follows, and a later trim still recognizes the request inside the summary message.

### A summary after a summary

A long run is summarized more than once, and the second summary is where findings used to be lost. A model that is handed a transcript opening with a summary tends to write up what is new and let the old summary go. A small local model did exactly that in a trial: a job that read 45 logs kept 5 of them. Asking the model to carry everything over is not enough, since that is the instruction a small model drops.

So the model is not asked to. A summary from an earlier pass **stays in the conversation word for word**, and the new one is added after it under a line that begins `[later in the conversation]` (`memory::BRIEFING_CONTINUES`). The summarization request shows the model the earlier summary whole, in a marked part of its own ahead of the transcript, and tells it that the earlier summary stays and that it should write up only what the transcript adds (`memory::COMPACTION_CONTINUES_PROMPT`). What an earlier pass wrote down cannot be lost to a later one, whatever the model writes.

Summaries kept this way add up. Once they take more than a third of the budget, the model is asked for one summary in place of all of them (`memory::COMPACTION_REPLACES_PROMPT`), and its answer is checked before it is trusted: at least half of the earlier summaries' names and figures (words with a digit, a capital letter, or a `_`, `/` or `.` in them, such as a path, an identifier or a measurement) have to be in it. `memory::carries` is that check. An answer that passes takes their place. One that fails is added after them instead, with a warning in the log, and nothing is lost. Only when the summaries have grown past half the budget does a new one replace them without passing the check, since a window full of summaries has no room left to work in. That is logged as a warning that names the loss.

The check counts words, so it can be wrong both ways. A faithful rewrite that says "stations 1 to 40" where the earlier summary listed each one fails it, and costs only the room the earlier summary keeps taking. A rewrite that keeps the names and garbles what was said about them passes it.

This is deliberately different from truncation. Dropping the oldest exchanges silently erases what the model already found out, and it has no way to know. The summary tells the model what it forgot — and because the model that will continue the conversation is the one that wrote it, the summary keeps what *it* considers load-bearing.

The summarization is a paid request like any other round: it goes to the same provider, under the same budget caps, and its usage folds into the turn's totals. If it fails — provider error, empty reply, budget refusal — the turn proceeds with its full history and takes its chances, which is strictly better than proceeding with a hole where its history used to be; a failed attempt also stops compaction for the rest of that turn rather than paying for a doomed retry every round.

### When it runs

With nothing set, compaction is on for every provider whose window size is known and is at least 32,000 tokens. Known means from a setting of yours, the built-in table, or the provider's server. It measures against the budget described under [Default budget](#default-budget), so on a model's real window it runs only when a session has nearly filled it.

It is off for a smaller window, whoever stated it, and for a provider left on the 8192-token fallback for an unknown model. After a pass the history is the summaries so far, the request and the last three exchanges, about 5,000 tokens in a coding session after the first pass and a summary's length more after each later one. At 32,000 tokens some 15,000 tokens of new work separate two summaries. At 16,000 a summary would come due every two or three rounds, and each one is a paid request, so such a window is trimmed instead. Write `auto_compact = true` to compact it anyway.

Each summary is a paid request and replaces history the model would otherwise see word for word. To refuse it, or to ask for it everywhere:

```toml
[context]
auto_compact = false       # never compact; trim instead
# auto_compact = true      # compact for every provider, small and unknown windows too
compact_threshold = 0.8    # compact at 80% of the available budget
keep_recent_turns = 3      # trailing exchanges kept verbatim
```

`compact_threshold` and `keep_recent_turns` apply whether or not `auto_compact` is written. `ActonAI::compaction_for(provider)` reports the policy a provider's turns run under.

Or in code:

```rust
use acton_ai::memory::{CompactionConfig, KeepRecentTurns};

let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen2.5:7b")
    .compaction(
        CompactionConfig::default()
            .with_keep_recent_turns(KeepRecentTurns::new(5)?)
    )
    .launch()
    .await?;

// Or refuse it: the default, and an `auto_compact = true` in TOML.
let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen2.5:7b")
    .without_compaction()
    .launch()
    .await?;
```

Compaction needs a context window to measure against. With `without_context_window()` there is no budget, so a policy is inert rather than an error.

### What it will not do

- **Split an exchange.** `keep_recent_turns` counts whole exchanges: an assistant turn carrying tool calls travels with the tool results answering it. A `tool_use` block with no matching `tool_result` is rejected by every provider for the rest of the conversation, not just for the request that introduced it.
- **Elide the system message.** It is held aside and re-emitted first.
- **Compact when it would not help.** If the summary would be no smaller than the text it replaces — short histories summarize to more than themselves — the pass declines and nothing changes. This is also what stops an already-compacted history from being rewritten, and paid for, on every round.
- **Summarize for a few rounds' worth of room.** A pass runs only when what it can fold is at least a quarter of the budget. When a very long request and the kept exchanges fill most of the window, there is little left to fold, a summary would come due again straight away, and the history is trimmed instead.
- **Compact a history that fits.** A policy in force is not a licence to rewrite a history that was never in danger, or to spend money summarizing it.
- **Interrupt the caller's stream.** The summarization round fires none of the turn's streaming callbacks; it is framework traffic, not the model's answer.

### Observing it

Compaction rewrites what the model sees, so it is loud about every pass — a framework that silently deletes context is indistinguishable, from the outside, from a model that ignores it.

Every pass logs at `info` and broadcasts `TurnLifecycle::ContextCompacted`:

```text
INFO acton_ai::prompt: compacted conversation history to stay within the context window
    messages_before=23 messages_after=4 messages_elided=20
    tokens_before=7904 tokens_after=1220 max_tokens=8192 earlier_summary=none
```

`earlier_summary` says what the pass did with the summaries before it: `none` on a first pass, `kept` when they stayed word for word, `rewritten` when one summary took their place and passed the check, `kept_beside_lossy_rewrite` and `lost_to_lossy_rewrite` when it did not. The last two also log a warning. See [a summary after a summary](#a-summary-after-a-summary).

The `CollectedResponse` a turn returns carries one `CompactionRecord` per pass, with the summary text and the measured effect; `record.as_message()` is the exact marked message the model saw, ready to store. The CLI's `chat` and `run-job` sessions persist those rows automatically, so a stored session records that — and what — the model was told it forgot.

### Across turns

A `Conversation` takes each summary in place of the messages it covers, so the next turn starts from the summary and the exchanges kept after it. A long session pays for a summary each time it fills the budget again, not on every turn. `Conversation::history()` then opens with the summary message, and the message you sent and its answer are always the last two. A summary that a failed or cancelled turn paid for is not kept: the history stays as it was, and the next turn asks again.

The records a `Conversation` hands back count what each summary replaced in the conversation's own history (`elided_prefix_len`). To store a session and resume it as it was left, save each turn in the order it happened, and load it back with the summaries applied:

```rust
use acton_ai::memory::persistence::{load_conversation_history, save_compaction, save_message};

save_message(&conn, &id, &Message::user(question)).await?;
for record in &response.compactions {
    save_compaction(&conn, &id, record).await?;
}
save_message(&conn, &id, &Message::assistant(&response.text)).await?;

// Later: what the conversation held, with each summary standing in for
// what it covers.
let history = load_conversation_history(&conn, &id).await?;
let conversation = runtime.conversation().restore(history).build().await;
```

Nothing is removed from the store. `load_conversation_messages` still returns every message ever saved, and `acton-ai session` shows them. `acton-ai chat` saves and resumes its sessions this way.

If you keep the history yourself and call `prompt` with it each turn, apply `record.adopt(&history)` for each record before you add the answer. A history that is sent whole every turn crosses the threshold on every turn, and each one pays for a summary of all of it.

`acton-ai status` reports the running total once it is nonzero:

```text
Compaction: 7 histor(ies) compacted mid-turn
```

---

## System prompt management

### Setting the system prompt at build time

```rust
let conv = runtime.conversation()
    .system("You are a concise assistant. Answer in one sentence.")
    .build()
    .await;
```

### Changing the system prompt mid-conversation

```rust
// Read the current prompt
if let Some(prompt) = conv.system_prompt() {
    println!("Current: {}", prompt);
}

// Change it (takes effect on every subsequently enqueued send)
conv.set_system_prompt("You are now a creative writing assistant.").await;

// Clear it entirely
conv.clear_system_prompt().await;
```

{% callout type="note" title="Enqueued, not yet applied" %}
`set_system_prompt()` and `clear_system_prompt()` return once the change is in the actor's mailbox. That is enough to guarantee it applies to every `send()` you issue afterwards, but the actor may not have processed it yet — so `system_prompt()` can still report the old value immediately after. Call `sync()` first if you need to read it back.
{% /callout %}

---

## Exit tool and interactive chat loops

### The exit tool

The `Conversation` includes a built-in `exit_conversation` tool that the LLM can call when it detects the user wants to leave. When called, it sets an atomic flag you can check with `should_exit()`.

```rust
let conv = runtime.conversation()
    .system("Help the user. Use exit_conversation when they say goodbye.")
    .with_exit_tool()
    .build()
    .await;

loop {
    let input = read_user_input();
    let response = conv.send(&input).await?;
    println!("{}", response.text);

    if conv.should_exit() {
        println!("Goodbye!");
        break;
    }
}
```

You can also clear the exit flag for confirmation flows:

```rust
if conv.should_exit() {
    println!("Are you sure you want to leave? (yes/no)");
    let answer = read_user_input();
    if answer != "yes" {
        conv.clear_exit();  // Reset and continue
        continue;
    }
}
```

### `run_chat()` -- the minimal chat loop

`run_chat()` handles stdin reading, streaming, exit detection, and EOF in a single call:

```rust
use acton_ai::prelude::*;

ActonAI::builder()
    .app_name("chat")
    .from_config()?
    .with_builtins()
    .launch()
    .await?
    .conversation()
    .run_chat()
    .await?;
```

This is equivalent to building a conversation and calling `run_chat()` on it. The exit tool is automatically enabled, and a default system prompt is used if none was set.

### `run_chat_with()` -- customized chat loops

Use `ChatConfig` to customize prompts and input processing:

```rust
use acton_ai::prelude::*;
use acton_ai::conversation::ChatConfig;

let conv = runtime.conversation()
    .system("You are a coding assistant.")
    .build()
    .await;

conv.run_chat_with(
    ChatConfig::new()
        .user_prompt(">>> ")           // Custom input prompt
        .assistant_prompt("AI: ")      // Custom response prefix
        .map_input(|s| {               // Transform input before sending
            format!("[user:admin] {}", s)
        })
).await?;
```

### `ChatConfig` options

| Method | Default | Description |
|---|---|---|
| `.user_prompt(">>> ")` | `"You: "` | Prompt shown before user input |
| `.assistant_prompt("AI: ")` | `"Assistant: "` | Prefix before assistant responses |
| `.map_input(fn)` | None | Transform user input before sending to LLM |

The `map_input` callback is useful for injecting context, adding metadata, or preprocessing user input:

```rust
ChatConfig::new()
    .map_input(|input| {
        let timestamp = chrono::Local::now().format("%H:%M:%S");
        format!("[{}] {}", timestamp, input)
    })
```

### Default system prompt

When `run_chat()` or `run_chat_with()` is called without a system prompt, this default is used:

```text
You are a helpful assistant with access to various tools.
Use tools when appropriate to help the user.
When the user wants to end the conversation (says goodbye, bye, quit, exit, etc.),
use the exit_conversation tool.
```

---

## Zero-mutex design

The `Conversation` handle achieves thread safety without any `Mutex` or `RwLock`:

| Data | Synchronization | Access pattern |
|---|---|---|
| Conversation history | Actor mailbox + `watch::channel` | Writes serialized by mailbox; reads via `watch` snapshot |
| History length | `AtomicUsize` | Lock-free read with `Ordering::SeqCst` |
| Exit flag | `AtomicBool` | Lock-free read/write |
| Exit tool enabled | `AtomicBool` | Lock-free read/write |
| System prompt | `watch::channel` | Reads via `watch` snapshot |

This design means:
- Operations apply one at a time in the order they were called. While a turn runs, whatever arrives waits in line behind it
- The answer is in `history()` by the time `send()` returns it
- `history()` returns an instant snapshot without waiting for in-flight sends
- `len()`, `is_empty()`, and `should_exit()` are always non-blocking

---

## Sharing conversations across tasks

Because `Conversation` is `Clone + Send + 'static`, you can share it across tokio tasks:

```rust
let conv = runtime.conversation()
    .system("You are helpful.")
    .build()
    .await;

// Clone for use in another task
let conv_clone = conv.clone();

let handle = tokio::spawn(async move {
    let response = conv_clone.send("Background question").await?;
    Ok::<_, ActonAIError>(response.text)
});

// Meanwhile, use the original
let response = conv.send("Foreground question").await?;
```

{% callout type="warning" title="Serialized sends" %}
While `Conversation` is safe to share across tasks, sends are serialized by the conversation's actor. Two concurrent `send()` calls will execute one after the other, not in parallel. This is by design -- it guarantees history consistency.
{% /callout %}

---

## Recording every turn

`TurnRecords` is an actor that writes a record of each turn: every request, every tool result, who decided each call, the settings the turn ran under and what it cost. It works for any front end, and for several conversations at once.

```rust
use acton_ai::prelude::*;
use acton_ai::record::{
    KeepConversation, RecordsConfig, TurnBegan, TurnEnding, TurnOver, TurnRecords,
};

let config = RecordsConfig::new("/home/me/app/turns").with_limit_mb(500);
let records = TurnRecords::start(&runtime, config).await;

let conv = runtime.conversation().build().await;
let id = conv.id().clone();
records
    .ask(KeepConversation::new(id.clone(), "/work/project").report_to(&screen))
    .await?;

let turn = TurnId::new();
let ready = records.ask(TurnBegan::new(id.clone(), turn.clone(), "hello")).await?;
let options = TurnOptions::new().turn_id(turn.clone()).record(&ready.recorder?);
let ending = match conv.send_with("hello", options).await {
    Ok(response) => TurnEnding::answered(&response),
    Err(error) => TurnEnding::Failed { why: error.to_string() },
};
let recorded = records.ask(TurnOver::new(id, turn, ending)).await?;
```

- **Nothing is recorded** for a conversation you did not name with `KeepConversation`. A record holds every tool result in full, so tell the person where the files are.
- **The settings in a record** are those in force when its turn began, read with `TurnBegan`: the configuration with every change a running program follows, and the approval mode. A change made while the turn runs is in the next record. `RoundRecord::limits` has the window and the round limits each request was held to, and where the window came from. When the program gave the conversation a window of its own, or none, `limits.history` says so, because that decides which earlier messages are sent. A price changed in the middle of a turn counts for the whole run at once, while the turn keeps the price it began with, so the turn's cost and the run's total can differ.
- **The provider** in `meta.provider` is the one the conversation was on. `RoundRecord::provider` is the one that served the request, and `instead_of` names the conversation's when another stood in for it. `location` says where the request went.
- **`TurnRecorded`** has the record and its `TurnReceipt`. `TurnReceipt::decisions` groups the turn's tools by whether they ran and on whose word, as a `Verdict` to put into your own words. `TurnRecorded` does not wait for the disk. **`RecordKept`** follows when the file is written, and says how many older records were removed to stay within the limit. Both also go to the actor named in `report_to`.
- **Files** are `<folder>/<conversation>/<turn>.json`, readable by their owner only. The keys of your providers and of the search service are replaced with `[redacted]`. Any other secret that a tool returned is stored as it came.
- **Records in memory:** `KeepConversation::in_memory()` writes nothing to disk, for a person who wants no records. `TurnRecorded` still has the record of each turn, and in a chat session `view.last_turn` has the last one, so a front end can show what the model was sent. `Recorded::file` is `None` then. `ContextAt::of(&turn, &record)` says what it sent. `ReadRecord` and `ReadContext` answer with `None` for such a turn, and it can be neither made a case nor run again: both answer `NotOnRecord`, or `StillRuns` while the turn runs.
- **A turn that is killed** leaves its record as far as it got, with the status `running`. The next `TurnRecords` that keeps the conversation makes that `cut_off`. `finished_at` stays at the last thing the record has.
- **The limit** counts all records in the folder. The oldest go first, and never those of a conversation that this program or another one has open.
- **`LetGo`** ends the recording of a conversation and is answered once its last record is written. Send it before you shut the runtime down.
- **Deleting a session** with a `MemoryStore` of the same runtime removes the records of its conversation too, and those of the [runs](#running-a-turn-again) made of its turns when `RecordsConfig::with_runs` names their folder. `RecordsRemoved` is broadcast. When something could not be removed, `left` has each path with the reason. Show them all, because the session is gone and nothing leads there later. Keep a saved conversation under the ID of its session for this to work.
- **Sessions kept in another runtime,** such as a desktop app's that outlives each engine, need a `RecordsRemover` there. `RecordsRemover::start(&store_runtime, ChatFiles::beside(database).to_remove())` needs no `ActonAI`: it hears each deleted session, removes its records, runs, kept files and typed messages, sent or not, and tells as `TurnRecords` does. Let go of the conversation before you delete its session, and send `StopRuns` for each batch of runs of it that is still out: `RunsAgain` hears of the deletion only in its own runtime, and runs that go on for ten seconds after it are left behind.
- **`ListRecords`** and **`ReadRecord`** read the records of any conversation in the folder, open or not. A turn that still runs is among them, marked `running`, with what it did so far. One that was cut off when its program ended is not marked, also while its record still says `running`. Reading the record of a turn that just ended waits until it is written.
- **What the model was sent, turn by turn:** `ReadContext::last` asks what the last turn's last request carried. The answer names the turn, what the person wrote in it and the turns before and after it, to ask for next with `ReadContext::of`. `sent` holds the `ContextFigures`, or says that the turn asked no model, still runs, or has no record that can be read. A turn that runs is no neighbour of another. An application that keeps the last turn's record in memory only gets the same from `ContextAt::of`. The record says by itself whether the conversation keeps tool work, in `RoundLimits::keeps_tool_work`.
- **What changed since the turn before:** `Setup::change_from` gives a `SetupChange` with each part that differs, and for the model, the provider and the version what they were and are. `Recorded::earlier_setup` is the setup to hold a turn's first one against.

## Making a test case of a turn

A turn that went wrong is worth a test. `acton_ai::case` makes one from its record: a line of the dataset that [`acton-ai eval`](/docs/running-jobs#evaluate-a-job) runs, with what the turn was asked, what was said before it and the checks a right answer has to pass.

```rust
use acton_ai::case::{Case, CaseOptions, Dataset, Expect, Observed, TakenId};

let expect = Expect::from_json(&json!({ "contains": "5 days" }))?;
let missed = expect.failures(&Observed::of(&record));

let options = CaseOptions::new().checking(expect).without_secrets(runtime.secrets().await);
let made = Case::from_record(&record, options)?;
let kept = tokio::task::spawn_blocking(move || {
    Dataset::keep(Path::new("cases.jsonl"), &made, TakenId::Number)
})
.await??;
```

- **The checks** are held against the turn's own answer first. A turn that went wrong should miss one, and a check it passes would not have caught the mistake. Each `CheckFailure` is data to show in your own words.
- **What stays behind:** the answer, the turn's own tool results, the system prompt and the configuration. People who never saw the record will read the dataset.
- **Tool calls before the turn** are part of what it was sent, and they can hold whole files. Such a turn makes no case until you say what becomes of them: `Case::from_record` answers `CaseErrorKind::EarlierCalls` with their number and size. `CaseOptions::earlier_calls(EarlierCalls::Keep)` takes them along with what they returned. `EarlierCalls::WithoutResults` puts a line in the place of each result, and what the calls were given stays, such as the text of a file that was written.
- **A case holds at most 256 KiB** of what those calls were given and returned (`MOST_IN_CALLS`). Above it the oldest results are replaced by the line a conversation uses when it drops one, the newest stays, and `MadeCase::results_replaced` counts them. When what the calls were given is more than that alone, there is no case.
- **Credentials** are replaced with `[redacted]` as the case is made. A check or a name that holds one of the `secrets` you pass is refused (`CaseErrorKind::SecretInTheCheck`, `SecretInTheName`), and the error doesn't repeat it. `MadeCase` counts them in `removed`, and in `generated` the values that could be an ID, a hash or a key and were kept. Private data is not recognised, so show the person the case before they share it.
- **What a test cannot repeat** is in `MadeCase` too: `images` the turn was sent, tools in `asks_first` that wait for a yes, and `origin.live_tools` whose answers change from day to day.
- **`TakenId`** says what happens when the dataset has a case of that name: the new one gets a number after it, or nothing is kept.

### Asking the model for the check

Which fact makes an answer right takes judgment, so a model can propose the check. `Suggestions` is an actor that asks for it in a request of its own: it carries no tools, joins no history, and counts toward your spend and cap like any other turn.

```rust
use acton_ai::case::suggest::{SkipSuggestion, Suggest, SuggestionOutcome, Suggestions};

let suggestions = Suggestions::start(&runtime).await;

let suggest = Suggest::of(conversation, &record)?;
let turn = suggest.turn.clone();
let suggested = suggestions.ask(suggest).await?;
if let SuggestionOutcome::Check(check) = suggested.outcome {
    // Show the person `check.expect`, and keep the case when they agree.
}
```

- **One actor serves every conversation** of the runtime. Several can wait at once, and each `Suggested` names the conversation it is for.
- **`Suggest::of`** asks the provider that answered the turn. When the runtime no longer has it, the default provider is asked, and is sent the text of the turn. Clear or set `suggest.provider` to choose.
- **To stop one,** send `SkipSuggestion::new(turn)`. Its asker is answered with `Skipped`.
- **A proposal is only that.** Hold it against the turn's own answer with `Expect::failures`, and let the person decide.

### Letting an actor keep the steps

A front end usually wants all of it: propose a check for the last turn, show it, keep it or take the person's own. `Cases` is the actor that does the steps, for every conversation of the runtime. It reads the turns from [`TurnRecords`](#recording-every-turn).

```rust
use acton_ai::case::{Cases, CasesConfig, KeepCheck, KeepWritten, ProposeCheck};

let cases = Cases::start(&runtime, &records, CasesConfig::new("cases.jsonl")).await;

let proposal = cases.ask(ProposeCheck::for_last(conversation)).await?.result?;
// Show `proposal.name`, `proposal.expect`, `proposal.failures` and what it
// takes along, `proposal.carries`.

let kept = cases.ask(KeepCheck::new(proposal.check)).await?.result?;
// Or with the person's own check:
let expect = json!({ "contains": "5 days" });
let kept = cases.ask(KeepWritten::for_last(conversation, expect)).await?.result?;
```

- **A proposal has an ID,** `proposal.check`, and names its turn. It stays open while the conversation goes on, until it is kept, a newer one is asked for in the same conversation, or the session is deleted. When the dataset cannot be written it stays open too.
- **Tool calls before the turn** would go into the case, so show `proposal.carries`: each has the tool, what the call did and its size. Then say what the person chose with `KeepCheck::earlier_calls`. Without that nothing is kept, and the answer is `CasesErrorKind::CarriesCalls` with the proposal. `KeepWritten` answers the same way and leaves a proposal open for `KeepCheck`. A program that has its own rule gives it at once with `KeepWritten::earlier_calls`.
- **`SkipCheck`** stops asking the model. Whoever waits is answered with `CasesErrorKind::Skipped`. A skip can arrive when its proposal has already come and the next one is asked for. To stop one request and no other, keep the `request` of the `ProposeCheck` and send `SkipCheck::new(conversation).only(request)`. `CheckProposed::request` says which one an answer is for.
- **A turn that makes no case,** or that still runs, is refused before a model is asked. `CasesConfig::without_suggestions` asks none at all.
- **One dataset or several:** `KeepCheck::in_dataset` and `KeepWritten::in_dataset` name another file than the one it was started with. Cases are added one after the other, so two at once don't take the same name.
- **Keys** the runtime knows are looked for just before the case is written, and never reach the file.
- **`ReadCheck`** gives the check proposed or kept last for a turn, to hold more runs of it to.

## Running a turn again

One answer is an anecdote. `RunsAgain` is an actor that runs a recorded turn several more times beside its conversation and says how often it went the same way. It decides what may run and what needs a yes. Your front end shows the plan, asks its person and starts it.

```rust
use acton_ai::again::{PlanTurn, RunsAgain, RunsConfig, StartRuns, StopRuns};

// `records` and `cases` are the handles of `TurnRecords` and `Cases`.
let how = RunsConfig::new(data.join("again"), config).reading(&records, &cases);
let again = RunsAgain::start(&runtime, how).await;

let plan = again
    .ask(PlanTurn::last(conversation).times(5))
    .await?
    .result?;

// Show the plan, and ask the person about each of `plan.needs_yes`.
again
    .ask(StartRuns::new(plan.batch.clone(), &screen).agreeing_to(agreed))
    .await?
    .result?;
```

`screen` is an actor of yours. It hears a `RunFinished` for each run, in the order they end, then one `RunsFinished` with all of them and, when there is a check, the pass rate and how far it can be trusted. `RunsFinished::tally` adds them up: how many answered, broke or were stopped, how many answers began alike, and the tokens and the cost of all of them. While `unreported` is not zero, a provider did not say what a request took, and both are the least it can have been.

- **`again::follow::Followed` keeps this for a screen** that stays open while runs are out. Give it every answer, and send `PlanTurn`, `StartRuns` or `StopRuns` when its `plan`, `start` or `stop` says so. It makes one batch at a time, drops answers nobody waits for any more, and has the runs in the order to look at them, with those that went wrong first in each set once the last has ended.
- **`PlanTurn` names a turn,** with `last` or `of`, and the rest is read: its record, the folder its tools worked in, and the check proposed or kept for it last. When the check is another one by the time you start the plan, `StartRuns` answers `AgainErrorKind::CheckChanged` and the plan is dropped. Plan again and show that, so that what runs is what the person saw.
- **`PlanRuns`** takes a record, a workspace and a check of your own instead. Such a plan is not compared with anything.
- **Nothing starts without its yes.** `needs_yes` holds `Cost` when the model has a price, and `UnaskedCommands` when commands would run that the conversation asks about. Two more say that the runs don't ask what the turn asked: `GoesElsewhere` when they would send the conversation to a service that it was not sent to, and `AnotherModel`. `StartRuns` is refused until `agreed` holds every one of them. Agree only to reasons that your person was shown: `NeedsYes` can gain more, and each has a text of its own in `Display`. A plan starts once, and a newer plan for the same conversation takes the place of one that was not started.
- **Whom the runs ask** is in `plan.provider`, `plan.model` and `plan.location`, and what the turn asked in `plan.turn_asked`. It is the provider that serves the turn's model where the turn was sent, whatever its entry is called now, or else the one of the same name, or else the default. No other provider or model stands in for it during a run.
- **Each run works on its own copy of the files,** a clone of the workspace's git repository without a remote. Outside a repository the runs work in place, and every call that could change something is refused.
- **Commands run unasked only where that was tried.** Planning has a command in a copy try to write in the real workspace. `ToolsRun::Unasked` means the sandbox refused it. `web_fetch` is never run unasked.
- **A run has no MCP server, no skill, no session and no memory.** `plan.left_out` and `plan.live_tools` name the tools the turn called that the runs do not have, and `plan.skills` the skills the model read for it.
- **What is sent comes from the record:** what was said before the turn with its tool calls and results, the system prompt, the sampling settings and the limit on tool rounds. `plan.not_on_record` names what the record lacks. Give a prompt for that case with `system_if_missing`.
- **To see whether a change made the answer better,** run the turn as the chat is set now as well. Ask the session `NextIsSentWith` and give its answer to `PlanTurn::compared_with`. There are then as many runs of each set, at most 10, one of the one after one of the other. `plan.compared` names whom the second set asks and lists in `differs` what is not as it was: provider, model, each part of the prompt with both texts, sampling settings, tool rounds and the date. One yes covers both sets. While `SentWith::waiting` names a file no plan is made (`AgainErrorKind::FilesWait`): ask the person about it first. `Compared::raises_effort` says when the second set may take much longer. Give what the session says at that moment to `StartRuns::set_as`: when it isn't what the plan was made with, the answer is `AgainErrorKind::SetupChanged` and the plan is dropped. `RunsFinished` then has `rate` and `rate_now`, and `change` with a 95% interval. `RateChange::is_shown` says whether the interval leaves out zero. After five runs of each it usually doesn't, so say that no change was shown rather than which rate is higher. `Run::cut_off` and `Tally::cut_off` tell answers that the token limit ended.
- **There is no such plan** when nothing differs, when the turn's model is not set up any more, or when its record lacks the prompt, the settings or the limit on tool rounds. The error says which.
- **The runs' spend is on your runtime's books,** so one cap holds for the conversation and every run.
- **To stop them,** send `StopRuns::new(plan.batch)`. The runs end as `RunEnding::Stopped`, and `RunsFinished` still comes.
- **Records of runs** are kept until you say otherwise. `RunsConfig::with_limit_mb` removes the oldest once all of them take more, and `RunsFinished` says how many went. Deleting the session stops its runs, and `RecordsConfig::with_runs` has their records removed with it. `record::DEFAULT_RECORDS_LIMIT_MB` is the limit the CLI uses for both kinds.
- **A client of your own** is not in a configuration. Add it to each run's runtime with `RunsConfig::building`.
- **`main` begins with the sandbox's entry point,** as for `with_safe_defaults`: a run uses the process sandbox where your runtime does.

---

## Next steps

- [Multi-Agent Collaboration](/docs/multi-agent-collaboration) -- coordinate multiple conversations across agents
- [Error Handling](/docs/error-handling) -- handle `ActonAIError` from conversation operations
- [Testing Your Agents](/docs/testing) -- test conversation flows with mock providers
