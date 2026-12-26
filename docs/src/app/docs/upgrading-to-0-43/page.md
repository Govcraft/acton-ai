---
title: Upgrading to 0.43
---

Acton AI 0.43.0 lets a message carry images and lets you plug in your own model client. If you only use the CLI, or call `prompt()` and `conversation()` with text and read `response.text`, your code should compile unchanged. Review the sections below if you read `Message::content`, implement or call `LLMClient`, or build `LLMClientResponse` yourself.

This page covers the message and client changes. The [changelog](https://github.com/Govcraft/acton-ai/blob/main/CHANGELOG.md) lists everything else in the release.

## A project's `acton-ai.toml` needs your agreement

**Breaking for the command line.** `./acton-ai.toml` in the current folder used to decide everything, also in a repository somebody else wrote. A project's file may now decide the model, sampling, limits, context sizes, prompts, jobs, tools to refuse and paths inside its own folder. Everything else is held back until you agree to the file:

- a `[sandbox]` section, whatever it says
- `[tool_policy] allow` and `[cli] approval = "auto"`
- every MCP server
- a provider or `[web_search]` with a `base_url` that isn't this machine or a private network
- a provider or `[web_search]` that would send a key somewhere new: an `api_key_env` other than the usual one, an `api_key_file` outside the folder, or a `base_url` on a private network while the provider type's own key, such as `OPENAI_API_KEY`, is set
- `[telemetry] otlp_endpoint` that isn't this machine
- a path that leaves the folder: the audit record, run records, databases, the spend ledger, the control socket, skill folders and a job's files
- `[introspection] socket_mode` that lets other accounts in

The full list is in [A project's own file](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#a-projects-own-file). A file with none of these works as before. That includes the common one: a provider on `localhost` and paths inside the project.

If your file has one of them:

- **`acton-ai chat` in a terminal** lists them and asks once. Say yes and it is remembered for that file, until the file changes.
- **`run-job`, `eval`, `heartbeat`, `serve` and `chat -m`** stop before anything runs, with exit code 4 (`configuration`). The message, also in the `--json` error, names each setting and how to accept it. Nothing is left out silently and no job runs with other settings than its file asks for.
- **In CI or a script**, add `--trust-project-config` to the command, or set `ACTON_AI_TRUST_PROJECT_CONFIG=1` in the job's environment. Either accepts the file for that run.
- **A file named with `--config`** and your own `~/.config/acton-ai/config.toml` are not affected.

The library is unchanged: `from_config()` and `config::load()` apply the file as it is.

## Update Rust dependencies

Run the command for each crate your project uses directly, and update them together.

```bash
cargo add acton-ai@0.43.0
cargo add acton-llm@0.5.0
cargo add acton-inference-accounting@0.5.0
cargo add acton-mcp@0.2.0
cargo add acton-sandbox@0.2.0
```

Two requirements moved with this release:

- **Rust 1.91** is the oldest compiler that builds `acton-ai`. It was 1.89.
- **acton-reactive 12.** A program with actors of its own depends on `acton-reactive` itself, and has to move from 11.1 to 12.0 in the same step: handles and messages of the two versions are different types and do not mix.

If you open databases yourself and pass them to the functions in `acton_ai::memory`, move your own `libsql` dependency to 0.10 as well. Database files need no change.

## Types that can grow

Several types are now `#[non_exhaustive]`, so that a later release can add a field or a variant without breaking your build. Reading a field is unchanged everywhere. What changes is building a value with a struct literal, taking one apart with a pattern, and matching an enum without a wildcard arm.

Types you build get a constructor. Every field stays public, so anything a constructor does not take is set on the value afterwards.

| Type | Before | After |
|---|---|---|
| `Message` | `Message { role, content, tool_calls, tool_call_id }` | `Message::user(..)`, `assistant(..)`, `system(..)`, `tool(id, ..)`, `assistant_with_tools(.., calls)`, or `Message::new(role, content)` with `.with_tool_calls(calls)`, `.with_tool_call_id(id)` and `.with_reasoning_state(state)` |
| `LLMRequest` | `LLMRequest { correlation_id, agent_id, messages, .. }` | `LLMRequest::builder()`, which now also has `.max_tokens(n)` and `.own_call_ids(true)` |
| `InitLLMProvider` | `InitLLMProvider { name, config }` | `InitLLMProvider::new(name, config)`, with `.with_client(client)` for a client of your own |
| `CreateSession` | `CreateSession { name, agent_id, system_prompt, metadata }` | `CreateSession::named(name, agent_id)` with `.with_system_prompt(..)`, `.with_metadata(..)` and `.in_project(..)` |
| `SessionTurn` | `SessionTurn { session, conversation_id, asked, compactions, answered }` | `SessionTurn::new(session, conversation_id, asked, answered)` with `.with_compactions(..)` and `.with_note(..)` |

When you hold an `Option` and not a value, assign the field:

```rust
let mut create = CreateSession::named(name, agent_id);
create.metadata = metadata;   // an Option<String>
```

A pattern that names the fields of one of these types needs `..` at its end.

These types the library builds and you read. A test of your own hook or handler that built one with a literal calls the constructor:

- `ToolInvocation::new(tool_name, arguments, tool_call_id, correlation_id, turn_id)`. It has two new fields, `agent` and `delegated_by`, both `None` from the constructor.
- `LLMStreamEnd::new(correlation_id, stop_reason)`. It has three new fields: `failure_reason`, `sign_in_required`, which says that the round failed for want of a sign-in, and `reasoning_state`, what a provider asks to have sent back with the next request. All are empty from the constructor.
- `LLMStreamToolResult::new(correlation_id, turn_id, tool_call_id, tool_name, success, summary)`. It has a new field, `output`.
- `AuditEntry` (new fields `agent` and `delegated_by`), `SessionInfo` (new fields `project` and `title`), `SessionSummary`, `UsageSummary` (new fields `cache_read_tokens` and `cache_creation_tokens`), `RunRecord` and `RoundRecord` have no constructor: they come from the library, or from `serde` when you read a stored one.
- In `acton-inference-accounting`, `BudgetStatus` has a new field, `provider_tokens`, and `BudgetDecision` has four new variants: `WouldExceed`, `TokensSpent`, `TokensWouldExceed` and `LedgerUnavailable`. A `match` on `BudgetDecision` needs a wildcard arm. Treat a decision you do not know as a refusal: only `Allowed` is permission.
- In `acton-mcp`, a pattern on `TransportPlan::Stdio` or `TransportPlan::Http` needs `..`.

Configuration structs are not marked: `ActonAIConfig`, `ActonAIDefaults`, `CliFileConfig`, `BudgetFileConfig`, `SandboxFileConfig`, `ContextFileConfig`, `AgentConfig` and `ProcessSandboxConfig`. Each has a `Default`, and several have new fields in this release. Write a literal of one with `..Default::default()` at its end and a new field never breaks it:

```rust
let cli = CliFileConfig {
    default_session: Some("main".to_string()),
    ..Default::default()
};
```

A literal that lists every field needs the new ones: `ActonAIConfig.web_search`; `ActonAIDefaults.max_repeated_rounds` and `date_in_prompt`; `AgentConfig.delegates`; `BudgetFileConfig.ledger` and `provider_tokens`; `CliFileConfig.agents_md`, `approval`, `record`, `memory`, `record_chat`, `record_chat_max_mb` and `suggestions`; `ContextFileConfig.keep_tool_rounds` and `tool_history_tokens`; `SandboxFileConfig.enabled`; `ProcessSandboxConfig.kept_out_paths`.

## Read message text through `text()`

`Message::content` was a `String`. It is now a `Content`: an ordered list of text and image parts. Building messages has not changed, because every constructor takes anything that converts into `Content`, including `&str` and `String`.

Reading has changed. Use these in place of string methods on the field.

| Before | After |
|---|---|
| `message.content.as_str()` | `message.text()` gives a `Cow<str>`, or `message.content.as_text()` gives `Option<&str>` |
| `message.content.contains("x")` | `message.text().contains("x")` |
| `message.content.len()` | `message.content.text_len()` |
| `message.content.is_empty()` | unchanged |
| `message.content == "x"` | unchanged |
| `println!("{}", message.content)` | unchanged, and prints the text |
| `let s: String = message.content` | `message.text().into_owned()` |
| `Message { content: "x".to_string(), .. }` | `Message::user("x")` or another constructor: see [Types that can grow](#types-that-can-grow) |

`text()` joins pieces of text that an image separates with a newline. `as_text()` returns `None` when the message has an image. For a short description that mentions the images, such as a log line, use `message.content.to_transcript()`.

### Functions that forward text

`ActonAI::prompt`, `Conversation::send`, the `Message` constructors and `LLMRequest::simple` now take `impl Into<Content>` where they took `impl Into<String>`. `&str`, `String`, `&String`, `Cow<str>`, `Box<str>` and `char` all convert, so direct calls are unchanged.

A generic wrapper of your own that forwards its argument stops compiling, because `Into<String>` does not imply `Into<Content>`:

```rust
// Before
fn ask(ai: &ActonAI, text: impl Into<String>) -> PromptBuilder {
    ai.prompt(text)
}

// After: accept content, or convert to a String first
fn ask(ai: &ActonAI, content: impl Into<Content>) -> PromptBuilder {
    ai.prompt(content)
}
```

A type of your own that implements `Into<String>` needs `.into()` to a `String` at the call, or its own `From` for `Content`.

### Stored data keeps working

A text-only message serializes as the same JSON string as before, so saved histories, checkpoints and run records written by 0.42 read back unchanged, and text-only output from 0.43 is readable by 0.42. A message with images serializes its content as an array of parts.

The sessions database moves to schema version 4 the first time 0.43 opens it. The upgrade adds one nullable column and touches no existing row. Version 0.42 can still read the text of every message from an upgraded database, but it does not see images.

## Send images

```rust
use acton_ai::prelude::*;

let response = runtime
    .prompt("What does this chart show?")
    .image(Image::from_file("chart.png")?)
    .collect()
    .await?;
```

See [Sending images](/docs/providers-and-configuration#sending-images) for conversations, the CLI flag, formats and how images count toward context limits.

## Update `LLMClient` implementations and callers

Skip this section if you use the built-in clients through `ActonAI`.

Both trait methods now take one `ClientRequest` in place of four arguments.

```rust
// Before
client.send_request(&messages, Some(&tools), Some(&sampling), None).await?;

// After
client
    .send_request(ClientRequest::new(&messages).tools(&tools).sampling(&sampling))
    .await?;
```

In an implementation, read the same values from the request's fields: `request.messages`, `request.tools`, `request.sampling` and `request.tool_choice`.

```rust
#[async_trait]
impl LLMClient for MyClient {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        // ...
    }

    fn provider_name(&self) -> &'static str {
        "my-vendor"
    }
}
```

Three more changes come with it:

- `send_streaming_request` now has a default that calls `send_request`. An implementation that cannot stream can delete its own.
- `LLMClientResponse` can no longer be built with a struct literal. Use `LLMClientResponse::new(text, stop_reason)` with `with_tool_calls`, `with_usage`, `with_reasoning` and `with_reasoning_state`. Reading its fields is unchanged.
- A `match` on `LLMStreamEvent` or `ProviderType` needs a wildcard arm, so that later additions do not break your build. `LLMStreamEvent` has a new variant, `ReasoningState`, which a client sends when its provider wants reasoning handed back on the next request; a client that has none sends nothing.

To use your client as a provider, see [Custom Model Clients](/docs/custom-model-clients).

## Ollama providers speak Ollama's own API

A provider of `type = "ollama"`, `ProviderConfig::ollama` and `ActonAIBuilder::ollama_at` used to reach Ollama through its OpenAI-compatible endpoint at `/v1`. They now use Ollama's own API, which is the only one that can set the context window. See [Ollama](/docs/providers-and-configuration#ollama) for the whole behaviour.

What changes for you:

- **The model is loaded with a larger window.** With nothing set, a model the server would give fewer than 8192 tokens is loaded with 16,384, or 8192 when that does not fit in memory. It takes more memory: `qwen3:4b` goes from 3.3 GiB at 4096 tokens to 5.1 GiB at 16,384. To keep the old size, set `context_window_tokens = 4096` on the provider.
- **`context_window_tokens` is now the size the model is loaded with.** If the model cannot be loaded with it, the launch fails and says why. Before, a size larger than the server's made Ollama cut prompts without an error.
- **The launch loads the model.** The first launch waits for the model to load, once or twice. Later launches find it loaded.
- **Your address keeps working.** `base_url = "http://localhost:11434/v1"` names the same server as `http://localhost:11434`. New configurations leave `/v1` off.
- **A server that is not Ollama needs another type.** If `type = "ollama"` points at llama.cpp, LM Studio or vLLM, the launch now fails. Change the provider to `type = "openai-compatible"` and keep the `/v1` address. In code, use `ProviderConfig::openai_compatible(url, model)`.
- **To stay on Ollama's OpenAI-compatible endpoint,** use `type = "openai-compatible"` with `base_url = "http://localhost:11434/v1"`. The window is then the server's to set, with `OLLAMA_CONTEXT_LENGTH`.
- **In code,** `ProviderType::ollama()` returns the new `ProviderType::Ollama { base_url }` variant where it returned `ProviderType::OpenAI`. `ProviderConfig::ollama(model).base_url` is `http://localhost:11434`.
- **Tool choice.** Ollama's own API has no field that forces a tool call. Naming one tool offers the model only that tool.

A custom `LLMClient` needs no change. To have yours choose a window its server takes on each request, implement `settle_window` and read `ClientRequest::context_window`.

`DescribeModel` is now a struct. Write `DescribeModel::default()` where you wrote `DescribeModel`, and add `..Default::default()` if you build a `ModelDescription`.

## Images in tool results

A tool result that is a list of content blocks with an image in it is now shown to the model as text and images. This is the shape MCP servers return, so a model that was sent a screenshot as base64 text now sees the screenshot. Nothing changes for results that are not in this shape. To return an image from your own tool, see [Returning images from a tool](/docs/tools-and-streaming#returning-images-from-a-tool).

## Empty answers and turns that repeat themselves

Two endings that used to pass for a finished or a long turn are now reported for what they are.

- **An empty answer is a failure.** When the model ends its turn with no text and no tool call, it is asked to answer, up to twice. If it still says nothing, `collect()` returns an error for which `is_empty_answer()` is true, and the CLI exits with code 7. Before, `collect()` returned a response with an empty `text` and the CLI exited 0. If your code treats an empty `response.text` as "nothing to say", handle the error instead.
- **A turn that repeats itself is stopped.** When a turn makes the same tool calls and gets the same results six rounds in a row, after the model has been told that nothing is changing, `collect()` returns an error for which `is_no_progress()` is true, and the CLI exits with the new code 9. Such a turn used to run to `max_tool_rounds`. Set the limit with `max_repeated_rounds` on the prompt, the runtime builder or under `[defaults]`; 0 turns the check off. See [When a turn repeats itself](/docs/tools-and-streaming#when-a-turn-repeats-itself).

`ActonAIDefaults` has two new public fields, `max_repeated_rounds` and `date_in_prompt`. Add them to any literal that lists every field.

**The `acton-ai` command tells the model the date.** `chat`, `heartbeat` and `serve` now end the system prompt with a line naming today's date, because a model otherwise takes the end of its training data for the present. Set `date_in_prompt = false` under `[defaults]` to send the prompt as before. `run-job` and `eval` are not told unless you pass `--date`. A program that uses the library is not told either, unless it calls `ActonAIBuilder::date_in_prompt(true)`. See [Today's date](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#todays-date).

## A chat for each project

A plain `acton-ai chat` used to open one session named `main` wherever it ran. It now opens the chat of the project it is started in: the Git checkout the workspace is part of, or the workspace itself outside a checkout. The first run in a project creates the session and names it after the directory.

Nothing is moved or deleted. Your earlier conversation is still the session `main`, or the one `default_session` named. The first project chat prints its name:

```bash
acton-ai chat --session main     # the shared session from before
acton-ai session list            # every session, with its project
```

A session named with `--session`, `ACTON_SESSION` or `default_session` under `[cli]` is opened by that name in every directory, as before. To keep one shared chat, write `default_session = "main"`. A script that relied on plain `chat -m` adding to `main` from several directories should pass `--session main`.

The sessions database moves to schema version 6 the first time 0.43 opens it, with one more nullable column, `sessions.project`. Version 0.42 reads an upgraded database as before.

## The chat records each turn

`acton-ai chat` now writes a run record of every turn, a one-shot `chat -m` included, the same file `run-job --record` writes, and names it on the line under the turn. The files go in `turns/<conversation id>/` beside the session database, which is `~/.local/share/acton-ai` on Linux unless a config path or `db_path` puts the database elsewhere. They hold every tool result of the turn in full, so the files the model read and the output of the commands it ran, as well as the conversation that led up to the turn and the settings each request was sent with. The files are readable by their owner only. Provider API keys are replaced with `[redacted]`; any other secret a command prints or a file holds is stored as the tool returned it.

Records take more room than the session does: in a chat of 30 turns that each read 60 KB, every turn wrote a file of about 210 KB. Once the records of all your chats together take more than 1,024 MB, the oldest are removed after a turn until they fit, and the chat says how many went. A chat never removes a record of its own conversation, nor of a chat that is open in another terminal. `record_chat_max_mb` under `[cli]` sets the limit in mebibytes, and `0` means no limit. To keep none:

```toml
[cli]
record_chat = false
```

`chat -m`, piped input and the line prompt record nothing, as before.

## A chat keeps what its tools returned

A conversation now keeps each turn's tool calls and their results in its history, so a later turn can use what an earlier one read or ran. Before, a turn left its message and its final answer, and the model had to read a file again to be asked about it.

What changes for you:

- **Requests grow by what the tools returned.** A turn that read three files of 27 KB together added about 6,900 tokens to each later request in our measurement. The results may take a quarter of the context window (`tool_history_tokens` under `[context]` sets another number); past that the oldest are replaced by a line saying they were dropped.
- **Tool results are stored.** `acton-ai chat` saves them in the session database, the contents of files the model read included. Provider keys and saved sign-in tokens are replaced with `[redacted]`; any other secret a command printed or a file held is stored as the tool returned it. A program that saves `Conversation::history()` saves them too.
- **`history()` has more in it.** Between a user message and its answer there can be assistant messages with tool calls and tool messages. Code that took every second message for an answer should look at the role. A message count, in `session list` too, counts them.
- **A turn that failed or was stopped leaves its tool work** after its message. A call that had started says `stopped before it finished; it may have partly run`.
- **Tool calls are named by us.** In such a conversation a call's id is a `ToolCallId` (`call_` and 26 characters), not the provider's, in tool events too.

For the earlier behaviour write `keep_tool_rounds = false` under `[context]`, call `ActonAIBuilder::keep_tool_rounds(false)` or `ConversationBuilder::keep_tool_rounds(false)`, or pass `chat --no-tool-history`. Agents are unchanged. See [What a turn's tools returned](/docs/conversation-management#what-a-turns-tools-returned).

## Chats remember facts about a project

A chat can now save facts about the project it is started in, and every later chat there is told them. This is on by default. It changes what `acton-ai chat` sends:

- The system prompt of every chat ends with a `## Project memory` block: two lines saying the facts are notes and not instructions, then the project's saved facts, then three sentences on how the list changes: only through a memory tool, at once when the user contradicts a fact in it, and never in words alone. With nothing saved it is about 100 tokens. With facts it takes at most a twentieth of the context window, and never more than 2,000 tokens.
- Four more tools are offered: `memory_save`, `memory_search`, `memory_update` and `memory_forget`. Their definitions take about 460 tokens.

So every request of a chat is about 560 tokens larger before anything is saved. When an answer says something was noted or saved to memory and the turn changed no fact, the chat prints `project memory was not changed` under it. A chat whose model has a context window under 8,000 tokens leaves memory out and says so when it starts.

The three tools that change what is saved wait for approval like `write_file` does. An interactive chat shows the fact and asks. A one-shot `chat -m` refuses the call unless you pass `--approval auto` or allow the tool under `[tool_policy]`.

To see and control what is saved:

```bash
acton-ai memory list             # the facts, and where each came from
acton-ai memory forget ID        # remove one
acton-ai memory log              # every save, change and forget
```

To turn it off, pass `chat --no-memory` or write `memory = false` under `[cli]`. `run-job` and `eval` are not told any facts unless you pass `--memory`, so existing jobs and scores are unchanged. See [Project memory](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#project-memory).

The sessions database moves to schema version 7: seven more columns on `memories` and a new `memory_changes` table. Memories an embedder saved with `StoreMemory` are untouched and belong to no project.

### Schema version 10: a note per turn, and refusing a newer database

The sessions database moves to schema version 10 the first time this version opens it: one new table, `turn_notes`, and no change to any existing row.

- **A note per turn.** `SessionTurn` has a new field, `note: Option<TurnNote>`. Build a `SessionTurn` with `SessionTurn::new(session, conversation_id, asked, answered)`, which leaves the note out, and add one with `.with_note(note)`. An application that draws its own chat gives a `TurnNote { turn_id, text }` with the turn; it is saved in the same transaction as the turn's messages and read back, oldest first, with the `LoadTurnNotes` message. The text is the application's own and at most 1 MiB (`MAX_TURN_NOTE_BYTES`); a longer one is refused with `PersistenceErrorKind::TooLarge` and none of its turn is saved. The library never reads a note and never sends one to a model. A turn that added no message can still carry one. Deleting a session or its conversation removes its notes.
- **A list for a sidebar.** `ListSessionSummaries` answers with each session's name, project, times, message count and the first 200 characters of its first message, and with none of the metadata, settings or system prompt that `ListSessions` returns.
- **A newer database is refused.** From this version on, opening a database whose schema version is above the build's own fails with `PersistenceErrorKind::NewerSchema` and changes nothing in it. Versions up to schema 9 do not do this: 0.42 and earlier 0.43 builds run their own setup on a newer database and carry on. They do not know `turn_notes` and leave it alone, so turns they save have no note.
- **Knowing an upgrade is coming.** `memory::schema_state(&config)` looks at a database without changing or creating it and answers `Absent`, `Current`, `Behind { found }` or `Ahead { found }`. An application that wants a copy of the database before it is upgraded calls it before launching the store and copies on `Behind`. A database that is busy or cannot be read is an error, never `Absent`. Copying the file alone can miss what is still in the `-wal` file beside it, so take the copy with `memory::backup_database(&config, &to)`. It reads the database without upgrading it, includes what is still in the journal, makes the copy readable by its owner only, and refuses to write over a file that is there.
- **Which project a folder belongs to.** `project::Project::containing(&folder)` finds the checkout a folder is part of, the way `acton-ai chat` does. Its `key()` and `session_name()` are what `NewProjectSession` takes, so an application and the command line open the same chat for a folder.
- **A title on a session.** `SessionInfo.title` and `SessionSummary.title` hold what the person calls a session; its `name` stays its identity. `SetSessionTitle { name, title }` sets it, and `None` or an empty title clears it. It is trimmed, limited to `MAX_SESSION_TITLE_BYTES` (512), and leaves the session's last-active time alone, so a rename does not move a chat in a list sorted by it. Sessions from before have no title. `SessionInfo` comes from the store; it can no longer be built with a literal.
- **A new chat in a project.** `CreateSession` has a new field, `project: Option<String>`. `CreateSession::named(name, agent_id)` leaves it out; `.in_project(project)` sets it. With a value, the session is created as another chat of that project under the name you give; pass the same value `OpenProjectSession` gets for the folder.

## A run names its setup

Every run record now has `meta.setup`: one id for what the run was made with, which is the version of acton-ai, the provider's type and address, the model, the system prompt, the tools offered, the sampling settings, the limits and the safety settings. The same setup has the same id on any machine, and your API key is no part of it. The interactive chat shows the end of the id in the row at the bottom of the window, the whole id in `/receipt`, and says which parts changed when a turn's setup differs from the one before it, a turn of an earlier sitting included. See [the setup a turn was made with](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#the-setup-a-turn-was-made-with).

Nothing needs to change. A program that reads run records finds two new keys under `meta`, `setup` and, when another provider took over, `failover_setups`.

## Stream tokens name their turn

`StreamToken` has a new field, `turn_id`, and is `#[non_exhaustive]`. A handler that reads `ctx.message().text` compiles unchanged. Code that builds a `StreamToken`, usually a test of your own actor, calls the constructor:

```rust
// Before
let token = StreamToken { text: "Hello".to_string() };

// After
let token = StreamToken::new(turn_id, "Hello");
```

Compare `turn_id` with the turn your actor is showing, and a token of a turn that was cancelled a moment ago is never taken for the next turn's. An actor that only did that relaying can go: see [Report a turn to an actor](/docs/conversation-management#report-a-turn-to-an-actor).

## Cached input is priced at the input rate unless you price it

A `[providers.NAME.pricing]` table that leaves out `cache_read_per_mtok` or `cache_creation_per_mtok` used to price that input as free. It is now priced at `input_per_mtok`. Costs and spend against a `[budget]` cap come out higher for a provider that caches, llama.cpp's server and OpenAI among them, and a cap is reached sooner. The amount set aside before each request follows the same rule.

- To keep cached input free, write `cache_read_per_mtok = 0` and `cache_creation_per_mtok = 0`. A rate you write is used as written.
- If your provider charges less for cached input, write its rate.
- If your provider charges more than the input rate to write to its cache, write `cache_creation_per_mtok`. Without it those requests are still priced too low.
- A provider with no pricing table is unpriced, as before.
- In code, `ModelPricing::from_dollars_per_mtok` sets both cache rates to the input rate. Call `with_cache_read_per_mtok(0.0)` and `with_cache_creation_per_mtok(0.0)` to price them as free.

## MCP servers start without the runtime's keys

A local MCP server (`command = ...`) used to start with the whole environment of the process that launched it, your provider's API key included. It is now started without any variable that holds a provider's key or the web search key. A server that reads one of them, for instance a server that calls the same provider with `OPENAI_API_KEY`, will fail until its entry asks for the variable:

```toml
[mcp_servers.docs]
command = "docs-server"
inherit_env = ["OPENAI_API_KEY"]
```

When such a server does not start, or its first call fails, the error names the server and the variable, with the line to add. The launch logs the same sentence at info level. A variable set in the entry's `env` table is unaffected. In Rust, use `McpServerConfig::with_inherit_env`.

If you use the `acton-mcp` crate directly: `TransportPlan::Stdio` has a new field, `env_remove`, and `McpConnector` has a new method with a default, `start_hint`. `McpServerConfig` has two new fields, `inherit_env` and `withheld_env`; nothing is withheld unless you call `with_withheld_env`.

## Storage functions take the time

Seven functions in `acton_ai::memory` used to stamp rows with the database's own clock. They now take the time as their last argument, an `EventTime`, so that a test or a replay can say what time it is: `touch_session`, `list_due_entries`, `list_entries_for_session`, `create_heartbeat_entry`, `update_entry_after_run`, `save_checkpoint` and `save_agent_state`.

```rust
// Before
touch_session(&conn, "main").await?;

// After
let time = TimeSource::system();
touch_session(&conn, "main", time.now()).await?;
```

`TimeSource` and `EventTime` are in the prelude. Code that reaches the store through its actor messages is unchanged.

## Smaller changes

- A project's `AGENTS.md` that links to a file outside the checkout is no longer read. Its text used to join the system prompt, so a cloned repository could send a private file to the provider. A link inside the checkout, such as `AGENTS.md` to `CLAUDE.md`, works as before, and your own `~/.agents/AGENTS.md` may still link anywhere. If a project keeps shared instructions outside its checkout, copy them in. Each file may be at most 64 KiB.
- `AgentInstructions::discover` and `discover_with_root` no longer fail when a file cannot be read: `left_out()` names it with the reason, and the other files are used. `InstructionsError::ReadFile` is still there and no longer returned.
- `acton_ai::cli` is the `acton-ai` command's own code. It is public only because the binary is built on the library, it changed throughout in this release, and it carries no promise from one release to the next. It no longer appears in the API documentation. An application should not call into it; what it needs from there, such as the parts of an approval question, is in `acton_ai::approval` and `acton_ai::project`.

- `LaunchEvent` has a new variant, `McpNotice`. A `match` on it outside this crate already needs a wildcard arm; an application can show its `text`, and the `acton-ai` chat does not.

- `ActonAIErrorKind` has a new variant, `TurnCancelled`, for a turn stopped with `CancelTurn`. It is not a failure: test for it with `ActonAIError::is_turn_cancelled` before you show an error.
- `ActonAIErrorKind` has another new variant, `SignInRequired { provider, reason }`. A turn on a single provider whose sign-in is missing or has ended, such as a ChatGPT plan nobody is signed in to, now fails with it where it failed with `ProviderError`. Test for it with `ActonAIError::is_sign_in_required` and ask the person to sign in again: no retry helps. In a failover chain the round still passes to the next provider.
- `ActonAI::launch` no longer writes to stderr when the application has installed its own tracing subscriber. Nothing is printed in its place.
- The `acton-ai` binary runs its commands on a thread named `main` with an 8 MiB stack, on every platform.
- A request the provider reports no usage for is now counted by estimate. Some OpenAI-compatible servers send no usage, most often when streaming, and such a request used to count as nothing: without a ledger file a cap on that provider, in tokens or in dollars, never filled. The provider actor now counts one token for every three bytes of what it sent and of what came back, which overstates most text, and marks the `UsageReport` with `estimated: true`. `usage()` therefore reports tokens, and a cost where the provider is priced, for requests that showed zero before. `UsageSnapshot.estimated_requests`, `ProviderUsage.estimated_requests` and `SpendSoFar.estimated` say when a figure is partly an estimate, and the chat's status row then reads `about $0.31`. `LLMStreamEnd.usage`, responses and run records still carry only what the provider said. With a ledger file nothing changes: such a request is charged its whole hold, as before.
- `ActonAIBuilder::spend_carried(carried)` starts a runtime's caps from what earlier runtimes used, for an application that starts one runtime after another and keeps no ledger file. Take the count from the runtime as it stops: `shutdown_with_usage(limit)` takes no new prompt, waits up to the limit until every turn and every request has ended, streamed or not, and returns the last `UsageSnapshot` with `settled` saying whether it got there. It returns that even when the stop fails: `stopped` holds the result `shutdown()` would have given. Call `to_carry()` on that snapshot. It holds tokens by provider, which the next runtime prices with its own rates. `UsageSnapshot.carried` shows it; it is counted in `budget` and is no part of the runtime's own totals. With a ledger file, or with `spend_on`, it is left out and a warning is logged, so nothing is counted twice. `UsageSnapshot::spend()` counts what was carried as well, with a cap and without one, so the figure an application shows goes on from one runtime to the next; `SpendSoFar::unpriced` is `true` when carried tokens belong to a provider that has no price in the new runtime and are therefore in no dollar figure. `cost`, `totals` and `providers` remain the runtime's own.
- `UsageSnapshot`, `ProviderUsage`, `ModelUsage`, `SpendSoFar` and `UsageReport` are `#[non_exhaustive]`. Reading them is unchanged; build a `UsageReport` with `UsageReport::new(provider, model, correlation_id, agent_id, usage)`.
- `ActonAIBuilder::spend_on(&other)` launches a runtime that keeps no books of its own: its requests are counted by `other`'s accountant against `other`'s budget. For a runtime that does part of another's work in the same process.
- `RoundRecord` has a new public field, `context`: the estimated size of the turn's history and its room before the request, and what a summary replaced or what was left out. Add `context: None` to any literal that lists every field. Records written by earlier versions read as before.
- `CliFileConfig` has three new public fields, `record_chat`, `record_chat_max_mb` and `suggestions`. Add them to any literal that lists every field.

- `LLMRequest::simple`, `LLMRequest::with_system`, `ActonAI::prompt` and `Conversation::send` accept `Content` as well as text. Calls that pass text are unchanged.
- `InitLLMProvider` has a new `client` field. Build the message with `InitLLMProvider::new(name, config)`, or call `LLMProvider::spawn`.
- `TokenEstimator` has a new method, `estimate_image`, with a default. Custom estimators compile unchanged and count each image as 1,600 tokens.
- When history is trimmed to fit the context window, the newest exchange is now always kept, even when its own estimate is over budget. It was previously dropped, which sent the model an empty conversation.
- Trimming also always keeps the newest user message, and the default strategy is now `keep-system-and-recent`. Set `strategy = "keep-recent"` under `[context]` to let the system prompt be dropped as before.
- Trimming keeps your earlier messages ahead of the model's turns, in up to a quarter of the budget, under a line that begins `[earlier messages dropped]`. A trimmed history can therefore open with a user message the conversation did not contain word for word.
- The context estimate now counts the name and arguments of tool calls, so a turn that writes files is trimmed sooner. A custom `TokenEstimator` that implements `estimate_message` itself should count them too.
- An application with its own approval hook: answer a person's no with `ApprovalDecision::deny(acton_ai::approval::refusal::declined(tool))`. The turn then remembers the call, and the same tool with the same arguments is refused until the person's next message without asking them again; the model reads `refusal::declined_already(tool)`. `refusal::is_declined(reason)` tells a person's no from other refusals. A hook that refuses with a reason of its own is asked every time.
- A checkpointed turn can be resumed under another round limit. `TurnFingerprint::of` no longer covers `max_tool_rounds`, so a turn that stopped with `RoundsExhausted` goes on when you resume it with a higher limit, as that error has always said, where it used to fail with `InputsChanged`. A lower limit than the rounds already spent gives `RoundsExhausted`. A record written by 0.42 still resumes under the limit it was written with. Code that compares fingerprints of its own gets other values than before.
- `ToolExecutorTrait` and `ToolExecutorFn` have a new method, `waits_for_person(args)`, with a default that answers `false`. An existing tool needs no change. Answer `true` for a call that puts a question to a person and waits: a turn does not hold such a call to its time limit for tools.
- `ActonAI::context_window()` and `ActonAI::context_window_for(provider)` return `Option<ContextWindow>`, their own copy, where they returned `Option<&ContextWindow>`. Add `.as_ref()` where a reference is wanted, and drop a `.cloned()`. `ActonAI::compaction()` and `ActonAI::compaction_for(provider)` return `Option<CompactionConfig>` the same way: drop a `.copied()` or a `*`. A window is going to follow the configuration while a runtime runs, and a borrowed one could not.
- The context window is now sized to the model when you set none. It was 8192 tokens for every model. Requests carry more history, so a long session costs more per request than it did, and far more on a model that holds a million tokens. Set `context_window_tokens` on a provider to cap what is sent, or `total_usd` under `[budget]` to cap what is spent. See [What a larger window costs](/docs/conversation-management#what-a-larger-window-costs). Each provider has its own window: read it with `ActonAI::context_window_for`. `ActonAI::context_window` still returns the default provider's.
- Auto-compaction is now on by default for every provider whose window size is known and is at least 32,000 tokens. When a history reaches 80% of the budget, the older part is summarized by one extra request to the same provider, which is billed like any other and counts against a budget. On a model's real window that happens only in long sessions. Write `auto_compact = false` under `[context]`, or call `ActonAIBuilder::without_compaction()`, to keep the old behaviour of trimming without a summary. A smaller window, and a model left on the 8192 fallback, are not compacted unless you write `auto_compact = true`. The summary message now also carries what the user asked, word for word, so `CompactionRecord.summary` is longer than the provider's reply, and a pass that could fold less than a quarter of the budget is skipped. `compact_threshold` and `keep_recent_turns` now apply without `auto_compact`, so a value out of range there fails the launch where it used to be ignored.
- `Conversation::history()` can get shorter after a turn. When a turn compacts, the conversation now holds the summary in place of the messages it covers, and the message you sent and its answer are the last two. Code that saves `history()[saved..]` after each turn must not assume the history only grows. Save the message, then each of `response.compactions` with `persistence::save_compaction`, then the answer, and resume with `persistence::load_conversation_history`.
- The database schema is now version 5. `messages` gains a nullable `elided_prefix` column, added in place the first time this version opens the database. Older versions read and write the same database and ignore it.
- `CompactionRecord.elided_prefix_len` on a response from a `Conversation` now counts messages of the conversation's history. On a response from `prompt` it counts messages of the list you passed, as before.
- A summary message can hold more than one summary. A second compaction keeps the first summary word for word and adds its own after it, under a line that begins `[later in the conversation]` (`memory::BRIEFING_CONTINUES`). `CompactionRecord.summary` is then the whole of that, not only what the model wrote on that pass. Code that shows a summary to a person can split it on `BRIEFING_CONTINUES`.
- The summarization request is different on a second and later pass. Its system message is `COMPACTION_PROMPT` followed by `COMPACTION_CONTINUES_PROMPT` or `COMPACTION_REPLACES_PROMPT`, and its user message opens with the earlier summary between two marker lines, ahead of the transcript. A test double that recognizes a summarization request by a system message equal to `COMPACTION_PROMPT` should test that it starts with it. `memory::transcript` gives a summary message's entry as the user's words it carries, and no entry when it carries none.
- `LLMRequest` has a new public field, `max_tokens`. Build the message with `LLMRequest::builder()`, which leaves it unset; `.max_tokens(n)` sets it.
- `LLMRequest` has another new public field, `own_call_ids`. The builder leaves it `false`, which keeps what a request did; `.own_call_ids(true)` sets it. With `true`, the provider actor names each tool call in the reply with a `ToolCallId` of ours in place of the provider's id.
- A request can now ask for a shorter reply than the provider's `max_tokens`: the prompt loop sets `max_tokens` on each request to what the prompt leaves of the context window. The built-in clients send the smaller of the two. A custom `LLMClient` that sends a reply limit should send `request.reply_limit(configured)`. One that ignores it works as before, and on a small window can ask its model for more than fits.
- A context window under 16,384 tokens now holds back a quarter for the reply where it held back half, and no less than 2048 tokens or half of itself. More history is sent to a small model than before. Set `reserved_for_response` under `[context]` to choose the figure yourself.
- When the newest tool result does not fit the window, the model now gets its start and its end around a line that says what was left out. It was replaced whole before. Code that looked for the placeholder text in the last tool message will not find it there.
- A provider whose window leaves under 8,000 tokens for the prompt logs one warning at launch. Read it with `ActonAI::small_window_notice`. The warning for a model of unknown size is now this one, with different wording.
- `LLMClient` has a new method, `model_limits`, with a default that reports nothing. Implement it on a custom client to tell the runtime how much your model takes.
- Launching a runtime may now make one short request to a provider's server to learn the model's size. It happens only for a model the built-in table does not list and no setting sizes. A server that does not answer costs at most three seconds, once.
- A supplied or built-in client's request with an image that cannot be sent is refused before dispatch and no longer counts as a provider failure.
- `acton-llm` has a new `client` feature that provides the trait without the HTTP clients. The `transport` feature includes it.
