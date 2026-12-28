---
title: Upgrading to 0.44
---

Acton AI 0.44 follows 0.42. There is no 0.43: what was written for it is in this release. The page has four parts, and most readers need one or two of them.

- If you use the `acton-ai` command, read from [A project's `acton-ai.toml` needs your agreement](#project-config) to [Exit codes](#exit-codes).
- If your configuration names Ollama, OpenAI or Anthropic, or has prices or MCP servers in it, read from [Ollama providers speak Ollama's own API](#ollama-providers-speak-ollamas-own-api) to [MCP servers start without the runtime's keys](#mcp-servers-start-without-the-runtimes-keys).
- If you use the library, read from [Update Rust dependencies](#update-rust-dependencies) to [Smaller changes](#smaller-changes). Code that calls `prompt()` and `conversation()` with text and reads `response.text` should compile unchanged.
- What is new for an application of your own comes last, from [The approval desk](#the-approval-desk) on. Nothing there has to change.

The [changelog](https://github.com/Govcraft/acton-ai/blob/main/CHANGELOG.md) lists everything in the release.

## A project's `acton-ai.toml` needs your agreement {% #project-config %}

**Breaking for the command line.** `./acton-ai.toml` in the current folder used to decide everything, also in a repository somebody else wrote. A project's file may now decide the model, sampling, limits, context sizes, prompts, jobs, tools to refuse and paths inside its own folder. Everything else is held back until you agree to the file:

- a `[sandbox]` section, whatever it says
- `[tool_policy] allow` and `[cli] approval = "auto"`
- every MCP server
- a provider or `[web_search]` with a `base_url` that isn't this machine or a private network
- a provider or `[web_search]` that would send a key somewhere new: an `api_key_env` other than the usual one, an `api_key_file` outside the folder, or a `base_url` on a private network while the provider type's own key, such as `OPENAI_API_KEY`, is set
- `[telemetry] otlp_endpoint` that isn't this machine
- a path that leaves the folder: the audit record, run records, databases, the spend ledger, the control socket, skill folders and a job's files
- `[introspection] socket_mode` that lets other accounts in
- `[cli] record_chat_max_mb`, `keep_changes = false` and `keep_changes_max_mb`, which count for the chats of all your projects

The full list is in [A project's own file](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#a-projects-own-file). A file with none of these works as before. That includes the common one: a provider on `localhost` and paths inside the project.

If your file has one of them:

- **`acton-ai chat` in a terminal** lists them and asks once. Say yes and it is remembered for that file, until the file changes.
- **`run-job`, `eval`, `heartbeat`, `serve` and `chat -m`** stop before anything runs, with exit code 4 (`configuration`). The message, also in the `--json` error, names each setting and how to accept it. Nothing is left out silently and no job runs with other settings than its file asks for.
- **In CI or a script**, add `--trust-project-config` to the command, or set `ACTON_AI_TRUST_PROJECT_CONFIG=1` in the job's environment. Either accepts the file for that run.
- **A file named with `--config`** and your own `~/.config/acton-ai/config.toml` are not affected.

The library is unchanged: `from_config()` and `config::load()` apply the file as it is.

## Tools ask first, in a workspace and a sandbox

**Breaking for the command line.** Three things used to run freely and no longer do.

- **Approval.** An interactive chat asks before it runs `bash`, `write_file`, `edit_file`, `web_fetch` and any MCP or custom tool. `run-job`, `heartbeat` and one-shot `chat` have nobody to ask and refuse those tools. To run them, list them in the job's `tools`, add an `allow` list under `[tool_policy]`, or pass `--approval auto`.
- **A workspace.** The file and shell tools work in the current directory, or in the one that `--workspace` names. They could also reach the system's temporary directory.
- **A sandbox.** On Linux and macOS, shell commands and file writes run in the process sandbox and start in the workspace. On Linux the kernel refuses writes outside it. A command sees a short list of environment variables, so your provider's keys are not among them. A `[sandbox]` section sets your own limits. On Windows the sandbox stays off unless that section turns it on.

A `deny` that you write, as `--approval deny` or `approval = "deny"` under `[cli]`, also refuses the tools that an `allow` list or a job names. Leave it out where a run with nobody to ask should use the listed tools.

## Instruction files in a chat

An interactive `acton-ai chat` shows a project's `AGENTS.md` and asks before the model gets it, and asks again when the file changes. `chat -m`, piped input, `run-job` and `eval` use it without a question, as before. See [Project instructions](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#project-instructions).

- An `AGENTS.md` that links to a file outside the checkout is no longer read. Its text used to join the system prompt, so a cloned repository could send a private file to the provider. A link inside the checkout, such as `AGENTS.md` to `CLAUDE.md`, works as before, and your own `~/.agents/AGENTS.md` may still link anywhere. If a project keeps shared instructions outside its checkout, copy them in.
- Each file may be at most 64 KiB. A larger one is left out whole.

## A chat for each project

A plain `acton-ai chat` used to open one session named `main` wherever it ran. It now opens the chat of the project it is started in: the Git checkout the workspace is part of, or the workspace itself outside a checkout. The first run in a project creates the session and names it after the directory.

Nothing is moved or deleted. Your earlier conversation is still the session `main`, or the one `default_session` named. The first project chat prints its name:

```bash
acton-ai chat --session main     # the shared session from before
acton-ai session list            # every session, with its project
```

A session named with `--session`, `ACTON_SESSION` or `default_session` under `[cli]` is opened by that name in every directory, as before. To keep one shared chat, write `default_session = "main"`. A script that relied on plain `chat -m` adding to `main` from several directories should pass `--session main`.

## The chat records each turn

`acton-ai chat` now writes a run record of every turn, a one-shot `chat -m` included, the same file `run-job --record` writes, and names it on the line under the turn. The files go in `turns/<conversation id>/` beside the session database, which is `~/.local/share/acton-ai` on Linux unless a config path or `db_path` puts the database elsewhere. They hold every tool result of the turn in full, so the files the model read and the output of the commands it ran, as well as the conversation that led up to the turn and the settings each request was sent with. The files are readable by their owner only. Provider API keys are replaced with `[redacted]`; any other secret a command prints or a file holds is stored as the tool returned it.

Records take more room than the session does: in a chat of 30 turns that each read 60 KB, every turn wrote a file of about 210 KB. Once the records of all your chats together take more than 1,024 MB, the oldest are removed after a turn until they fit, and the chat says how many went. A chat never removes a record of its own conversation, nor of a chat that is open in another terminal. `record_chat_max_mb` under `[cli]` sets the limit in mebibytes, and `0` means no limit. To keep none:

```toml
[cli]
record_chat = false
```

The runs that `/again` makes are kept under the same limit, counted apart. `acton-ai session delete` removes the records of a session's turns and of those runs. Copy a record elsewhere to keep it longer.

## A chat keeps what its tools returned

A conversation now keeps each turn's tool calls and their results in its history, so a later turn can use what an earlier one read or ran. Before, a turn left its message and its final answer, and the model had to read a file again to be asked about it.

What changes for you:

- **Requests grow by what the tools returned.** A turn that read three files of 27 KB together added about 6,900 tokens to each later request in our measurement. The results may take a quarter of the context window (`tool_history_tokens` under `[context]` sets another number); past that the oldest are replaced by a line saying they were dropped.
- **Tool results are stored.** `acton-ai chat` saves them in the session database, the contents of files the model read included. Provider keys and saved sign-in tokens are replaced with `[redacted]`; any other secret a command printed or a file held is stored as the tool returned it. A program that saves `Conversation::history()` saves them too.
- **`history()` has more in it.** Between a user message and its answer there can be assistant messages with tool calls and tool messages. Code that took every second message for an answer should look at the role. A message count, in `session list` too, counts them.
- **A turn that failed or was stopped leaves its tool work** after its message. A call that had started says `stopped before it finished; it may have partly run`.
- **Tool calls are named by us.** In such a conversation a call's id is a `ToolCallId` (`call_` and 26 characters), not the provider's, in tool events too.

For the earlier behaviour write `keep_tool_rounds = false` under `[context]`, call `ActonAIBuilder::keep_tool_rounds(false)` or `ConversationBuilder::keep_tool_rounds(false)`, or pass `chat --no-tool-history`. Agents are unchanged. See [What a turn's tools returned](/docs/conversation-management#what-a-turns-tools-returned).

## One message at a time

`acton-ai chat -m` and a piped `chat` save what the interactive chat saves. Three things change for a script that uses the same `--session` more than once:

- **The next message sees the tool work of the last one.** Requests get larger by what the tools returned. `--no-tool-history` keeps only questions and answers.
- **A turn that fails stays in the session**, with the tool work it had done. To try again, send the same message: the model takes it up where it stopped, and the session holds the message once. If your script sends another message instead, the model reads both. It left no trace before, so a script that relied on that should use a new session.
- **A chat goes to nobody new unasked.** When the chat was last answered on this machine or by another service than your default provider, `chat -m` is refused with exit code 4 and nothing is sent. `--provider NAME` counts as your yes. A script whose chat moves between providers has to name the provider the first time. `heartbeat` leaves such an entry out and says why.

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

Facts are in a file of their own, `project-memory.db`, which every application of one person can share. See [Where facts are kept](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#where-facts-are-kept).

## Chats keep the files their tools change

**Behavior.** `acton-ai chat` copies a file before `write_file` or `edit_file` changes it, so that going back can undo the change. The copies are in `kept/` beside the session database and hold whatever was in the files, keys included. Only you can read them on Linux and macOS. They take at most 200 MB together. Set `keep_changes = false` under `[cli]` to keep none.

A tool of your own counts as one that may change any file. If it changes none, or one that its arguments name, say so in `ToolExecutorTrait::may_change`.

An application can keep files too, with `KeptFiles`. See [Keep the files a turn changes](/docs/conversation-management#keep-the-files-a-turn-changes).

## Your settings file and the model's tools

In `chat`, `run-job`, `eval` and `serve`, the model's file tools can read `~/.config/acton-ai/config.toml`, the desktop app's `config.toml` and a file you name with `--config`, and can no longer change them. If a job of yours has the model edit the file it was started with, give the job a copy with `--config`. Nothing else a job may do has changed, except that a job started inside a folder the command keeps its own files in can now work there.

## Exit codes

**Breaking for scripts.** The exit code of the command says what kind of failure a run had: 4 for a wrong configuration or request, 5 for a provider failure, 6 for a run stopped at its round limit or spending cap, 7 for a run without an answer, 9 for a run that repeated itself. All of these exited with 1, which now means none of them. See [Exit codes](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#when-a-run-fails).

With `--json`, a failed run prints one JSON object with an `error` on stdout, where it printed nothing. `acton-ai --json session delete` prints what it deleted as JSON on stdout. Its sentence on stderr is gone.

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

## OpenAI providers use the Responses API

**Breaking.** An `openai` provider with no `base_url`, or with one of OpenAI's own, now sends its requests to `/v1/responses`. GPT-6 Astra and GPT-6.1 Sol take no tool calls on Chat Completions, and other recent models take them there only with reasoning turned off.

Most configurations need no change. Check these:

- **A seed, stop sequences or a penalty** on an OpenAI provider, a job or a prompt. The Responses API has none of them, so they are now refused by name before a request is sent. Remove the setting, or go back to the earlier API:

```toml
[providers.openai]
type = "openai"
model = "gpt-4o"
api_key_env = "OPENAI_API_KEY"
api = "chat-completions"
```

- **`extra_body`.** Its keys now have to be fields of a Responses request. `logit_bias`, `logprobs` and `max_completion_tokens` are examples that are not.
- **Comparisons across the upgrade.** The two APIs may answer the same prompt differently. A run record says which one each request used, as `api`.
- **A test server that plays OpenAI.** With its own `base_url` it still gets Chat Completions requests.

Saved chats go on as they were. See [Responses or Chat Completions](/docs/providers-and-configuration#responses-or-chat-completions).

## Reasoning effort by model

`reasoning_effort` now works for Claude, and `xhigh` and `max` exist beside the levels there were. Check these:

- An `anthropic` provider that sets `reasoning_effort`. It was ignored and is now sent, so answers use more output tokens at a high level. `max_tokens` covers the thinking too: raise it if answers are cut short. With a level the model lacks, such as `minimal`, the program does not start and names the levels there are. A model that takes none, such as Claude Haiku 4.5, is sent none, and a notice says so at launch.
- An `ollama` provider with `reasoning_effort = "minimal"`. It was sent as `low`. It now goes by its own name, and is refused when the server names the model's levels and `minimal` is not one.
- Code that matches on `ReasoningEffort`. Add a wildcard arm. To list the levels a model takes, ask its configuration: `config.reasoning_efforts()`.

See [Reasoning effort](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/providers.md#reasoning-effort) for the levels of each model.

## Prices of cached input

A `[providers.NAME.pricing]` table that leaves out `cache_read_per_mtok` or `cache_creation_per_mtok` used to price that input as free. It is now priced at `input_per_mtok`. Costs and spend against a `[budget]` cap come out higher for a provider that caches, llama.cpp's server and OpenAI among them, and a cap is reached sooner. The amount set aside before each request follows the same rule.

For an `anthropic` provider the rates that are left out come from Anthropic's own prices: 1.25 times the input rate for writing to the cache, and a tenth of it for reading.

- To keep cached input free, write `cache_read_per_mtok = 0` and `cache_creation_per_mtok = 0`. A rate you write is used as written.
- If your provider charges less for cached input, write its rate.
- If your provider charges more than the input rate to write to its cache, write `cache_creation_per_mtok`. Without it those requests are still priced too low.
- A provider with no pricing table is unpriced, as before.
- In code, `ModelPricing::from_dollars_per_mtok` sets both cache rates to the input rate. Call `with_cache_read_per_mtok(0.0)` and `with_cache_creation_per_mtok(0.0)` to price them as free.

## Prompt caching on Anthropic

Requests to an `anthropic` provider now ask for prompt caching. Nothing to change, unless one of these is you:

- You send single requests that offer tools and are never followed up. Anthropic charges a quarter more than plain input to store a prompt, so turn it off with `prompt_caching = false` on the provider, or `ProviderConfig::without_prompt_caching()`.
- You set prices for an Anthropic provider. See [Prices of cached input](#prices-of-cached-input).
- You compare request bodies in a test. The system prompt and message text are sent as a list of blocks where they carry a mark.

See [Prompt caching on Anthropic](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/providers.md#prompt-caching-on-anthropic).

## Structured output on the newest Claude models

`extract` and schema-checked jobs need no change to work on Claude Fable 5.1 and 5.2, and on Opus and Sonnet 5.5 and 5.6. Check these:

- A `match` on `StopReason`. Add an arm for `SchemaEnforcementFailed`. If you call a client yourself, discard that reply and send the request again. The runtime does it for you.
- A result type with a map, a field of any type, or a type that contains itself. Anthropic's structured outputs cannot describe it, so these models decide for themselves whether to call the answer tool. Use a list of key and value pairs in place of a map to be sure of an answer.
- An Anthropic provider or prompt with a response format. It was ignored and is now sent.

See [Structured output](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/tools.md#structured-output).

## Several models under one provider

A table under `[providers.NAME.models]` adds a model to a provider. Nothing changes for a file without one. An acton-ai before 0.44 refuses a file that has one. The models of one provider share its `rate_limit`. See the [reference](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/providers.md#several-models-under-one-provider).

## MCP servers start without the runtime's keys

A local MCP server (`command = ...`) used to start with the whole environment of the process that launched it, your provider's API key included. It is now started without any variable that holds a provider's key or the web search key. A server that reads one of them, for instance a server that calls the same provider with `OPENAI_API_KEY`, will fail until its entry asks for the variable:

```toml
[mcp_servers.docs]
command = "docs-server"
inherit_env = ["OPENAI_API_KEY"]
```

When such a server does not start, or its first call fails, the error names the server and the variable, with the line to add. The launch logs the same sentence at info level. A variable set in the entry's `env` table is unaffected. In Rust, use `McpServerConfig::with_inherit_env`.

If you use the `acton-mcp` crate directly: `TransportPlan::Stdio` has a new field, `env_remove`, and `McpConnector` has a new method with a default, `start_hint`. `McpServerConfig` has two new fields, `inherit_env` and `withheld_env`; nothing is withheld unless you call `with_withheld_env`.

## Update Rust dependencies

Run the command for each crate your project uses directly, and update them together.

```bash
cargo add acton-ai@0.44.0
cargo add acton-llm@0.6.0
cargo add acton-inference-accounting@0.6.0
cargo add acton-mcp@0.2.1
cargo add acton-sandbox@0.3.0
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
| `InstructionLayer` | a literal with its fields | `InstructionLayer::new`, then set the public fields you need |
| `ProviderAttempt` | `ProviderAttempt { provider, reason }` | `ProviderAttempt::new(provider, reason)` |

When you hold an `Option` and not a value, assign the field:

```rust
let mut create = CreateSession::named(name, agent_id);
create.metadata = metadata;   // an Option<String>
```

A pattern that names the fields of one of these types needs `..` at its end.

These types the library builds and you read. A test of your own hook or handler that built one with a literal calls the constructor:

- `ToolInvocation::new(tool_name, arguments, tool_call_id, correlation_id, turn_id)`. It has new fields, `conversation`, `agent`, `delegated_by` and `begun_by`, all `None` from the constructor.
- `LLMStreamEnd::new(correlation_id, stop_reason)`. It has three new fields: `failure_reason`, `sign_in_required`, which says that the round failed for want of a sign-in, and `reasoning_state`, what a provider asks to have sent back with the next request. All are empty from the constructor.
- `LLMStreamToolResult::new(correlation_id, turn_id, tool_call_id, tool_name, success, summary)`. It has a new field, `output`.
- `AuditEntry` (new fields `agent` and `delegated_by`), `SessionInfo` (new fields `project` and `title`) and `UsageSummary` (new fields `cache_read_tokens` and `cache_creation_tokens`) have no constructor: they come from the library, or from `serde` when you read a stored one.
- In `acton-inference-accounting`, `BudgetStatus` has a new field, `provider_tokens`, and `BudgetDecision` has six new variants: `WouldExceed`, `TokensSpent`, `TokensWouldExceed`, `SharedTokensSpent`, `SharedTokensWouldExceed` and `LedgerUnavailable`. A `match` on `BudgetDecision` needs a wildcard arm. Treat a decision you do not know as a refusal: only `Allowed` is permission.
- `CollectedResponse::new` and its `with_` methods. It has new fields, `images_left_out` among them.
- In `acton-mcp`, a pattern on `TransportPlan::Stdio` or `TransportPlan::Http` needs `..`.

Configuration structs are not marked: `ActonAIConfig`, `ActonAIDefaults`, `CliFileConfig`, `BudgetFileConfig`, `SandboxFileConfig`, `ContextFileConfig`, `PersistenceConfig`, `PersistenceFileConfig`, `SkillsFileConfig`, `AgentConfig` and `ProcessSandboxConfig`. Each has a `Default`, and several have new fields in this release. Write a literal of one with `..Default::default()` at its end and a new field never breaks it:

```rust
let cli = CliFileConfig {
    default_session: Some("main".to_string()),
    ..Default::default()
};
```

A literal that lists every field needs the new ones: `ActonAIConfig.web_search`; `ActonAIDefaults.max_repeated_rounds` and `date_in_prompt`; `AgentConfig.delegates`; `BudgetFileConfig.ledger`, `provider_tokens` and `chatgpt_tokens`; `CliFileConfig.agents_md`, `approval`, `record`, `memory`, `record_chat`, `record_chat_max_mb`, `keep_changes`, `keep_changes_max_mb`, `suggestions` and `notify`; `ContextFileConfig.keep_tool_rounds` and `tool_history_tokens`; `SandboxFileConfig.enabled`; `SkillsFileConfig.folders`; `PersistenceConfig.session_locks`; `PersistenceFileConfig.memory_path`; `ProcessSandboxConfig.kept_out_paths`, `shielded_paths` and `unwritable_paths`.

`NamedProviderConfig` has no `Default`. Start from a constructor, such as `NamedProviderConfig::anthropic(model)`, and set the fields you need, and the next new field changes nothing for you. A literal of it needs `reasoning_field`, `api` and `prompt_caching`, where `None` keeps the default of each, and `models: BTreeMap::new()`.

These enums have new variants, and a `match` on one needs a wildcard arm or the arm for the variant:

- `ReasoningEffort`: `XHigh` and `Max`. It is `#[non_exhaustive]`.
- `StopReason`: `SchemaEnforcementFailed`. If you call a client yourself, discard such a reply and send the request again. The runtime does it for you.
- `BudgetScope`: `Shared`, a cap that several providers have together. It is `#[non_exhaustive]`.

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

A text-only message serializes as the same JSON string as before, so saved histories, checkpoints and run records written by 0.42 read back unchanged, and text-only output from 0.44 is readable by 0.42. A message with images serializes its content as an array of parts.

## The sessions database

The sessions database moves from schema version 3 to 10 the first time 0.44 opens it. The upgrade adds tables and nullable columns, and changes no existing row. Copy the file first if you may want to go back.

- **Do not use 0.42 on it afterwards.** It reads the text of every message, but it sees no images, it expects one chat for a project, and it knows nothing of the lock below, so it can write into a session that is open elsewhere.
- **A newer database is refused.** From 0.44 on, opening a database whose schema version is above the build's own fails with `PersistenceErrorKind::NewerSchema` and changes nothing in it.
- **Knowing an upgrade is coming.** `memory::schema_state(&config)` looks at a database without changing or creating it and answers `Absent`, `Current`, `Behind { found }` or `Ahead { found }`. An application that wants a copy calls it before launching the store and copies on `Behind`. Copying the file alone can miss what is still in the `-wal` file beside it, so take the copy with `memory::backup_database(&config, &to)`.
- Memories an embedder saved with `StoreMemory` are untouched and belong to no project.

### Who may write to a session

A session is open in one program at a time. A `MemoryStore` says who may write to a session. Send `ClaimSession` before you read a session you are going to write to, and `ReleaseSession` when you are done:

- `Held` and `HeldHere`: this store has the session, and no other program gets it.
- `OpenElsewhere`: another program has it. Read nothing and write nothing.
- `Unprotected`: the lock could not be taken, for example because the file system has none. You can go on, but say so to the person.

**Breaking.** `DeleteSession` refuses a session that another store has claimed. The error's `is_session_open_elsewhere()` is then true.

Programs that share a database share its claims, because the locks are in `session-locks` beside it. Name another folder with `with_session_locks` only for a database that no other program uses.

### What the store can do now

- **Save a turn whole.** `SaveSessionTurn` saves a `SessionTurn` in one transaction: what was asked, the summaries the turn made and the answer. Build one with `SessionTurn::new(session, conversation_id, asked, answered)`, `.with_compactions(..)` and `.with_note(..)`. `SessionTurn::starting_at` says how many messages the session holds before the turn. The store then saves the turn only there and otherwise answers with `PersistenceErrorKind::TurnOutOfPlace`, so a save that is sent again stores nothing twice.
- **A note per turn.** An application that draws its own chat can give a `TurnNote { turn_id, text }` with the turn. It is read back, oldest first, with `LoadTurnNotes`. The text is the application's own and at most 1 MiB (`MAX_TURN_NOTE_BYTES`). The library never sends one to a model.
- **A list for a sidebar.** `ListSessionSummaries` answers with each session's name, project, times, message count and opening, and with none of the metadata, settings or system prompt that `ListSessions` returns.
- **Which project a folder belongs to.** `project::Project::containing(&folder)` finds the checkout a folder is part of, the way `acton-ai chat` does. Its `key()` and `session_name()` are what `NewProjectSession` takes, so an application and the command line open the same chat for a folder.
- **A title on a session.** `SetSessionTitle { name, title }` sets what the person calls a session, and its `name` stays its identity. `None` or an empty title clears it.
- **A new chat in a project.** `CreateSession::named(name, agent_id).in_project(project)` creates another chat of that project.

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

## Stream tokens name their turn

`StreamToken` has a new field, `turn_id`, and is `#[non_exhaustive]`. A handler that reads `ctx.message().text` compiles unchanged. Code that builds a `StreamToken`, usually a test of your own actor, calls the constructor:

```rust
// Before
let token = StreamToken { text: "Hello".to_string() };

// After
let token = StreamToken::new(turn_id, "Hello");
```

Compare `turn_id` with the turn your actor is showing, and a token of a turn that was cancelled a moment ago is never taken for the next turn's. An actor that only did that relaying can go: see [Report a turn to an actor](/docs/conversation-management#report-a-turn-to-an-actor).

## Empty answers and turns that repeat themselves

Two endings that used to pass for a finished or a long turn are now reported for what they are.

- **An empty answer is a failure.** When the model ends its turn with no text and no tool call, it is asked to answer, up to twice. If it still says nothing, `collect()` returns an error for which `is_empty_answer()` is true, and the CLI exits with code 7. Before, `collect()` returned a response with an empty `text` and the CLI exited 0. If your code treats an empty `response.text` as "nothing to say", handle the error instead.
- **A turn that repeats itself is stopped.** When a turn makes the same tool calls and gets the same results six rounds in a row, after the model has been told that nothing is changing, `collect()` returns an error for which `is_no_progress()` is true, and the CLI exits with the new code 9. Such a turn used to run to `max_tool_rounds`. Set the limit with `max_repeated_rounds` on the prompt, the runtime builder or under `[defaults]`; 0 turns the check off. See [When a turn repeats itself](/docs/tools-and-streaming#when-a-turn-repeats-itself).

**The `acton-ai` command tells the model the date.** `chat`, `heartbeat` and `serve` now end the system prompt with a line naming today's date, because a model otherwise takes the end of its training data for the present. Set `date_in_prompt = false` under `[defaults]` to send the prompt as before. `run-job` and `eval` are not told unless you pass `--date`. A program that uses the library is not told either, unless it calls `ActonAIBuilder::date_in_prompt(true)`. See [Today's date](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#todays-date).

## A provider's error says what to do about it

A request that the only provider failed now fails with `ActonAIErrorKind::ProviderError`, and a turn that runs out of tool rounds with `ToolRoundsExceeded`. Both were `PromptFailed`. `ProviderError` and `ProviderAttempt` have a field `remedy`. A pattern that names every field needs `..`, and a `ProviderAttempt` is made with its constructor:

```rust
// Before
ActonAIErrorKind::ProviderError { reason } => show(reason),
let attempt = ProviderAttempt { provider, reason };

// After
ActonAIErrorKind::ProviderError { reason, .. } => show(reason),
let attempt = ProviderAttempt::new(provider, reason);
```

Read the steps with `ActonAIError::remedies()`, which covers the other kinds of error too.

## Getters that return owned values

**Breaking.** What a runtime uses can change while it runs, so these return a value of your own where they returned a reference:

- `ActonAI::context_window()` returns `Option<ContextWindow>`, and `ActonAI::compaction()` returns `Option<CompactionConfig>`. Add `.as_ref()` where a reference is wanted, and drop a `.cloned()`, a `.copied()` or a `*`.
- `provider_names()` yields `String`, in alphabetical order. Where a `&str` is needed, collect the names first and borrow from them.
- `provider_model(name)` returns `Option<String>`. Compare it with `.as_deref()`.
- `provider_failover(name)` returns `Option<Vec<String>>`. Use `.as_deref()` for a slice.
- `ActonAI::skills()` returns `Option<Arc<SkillRegistry>>`. Drop a `.cloned()` after it, and keep the value in a variable before you borrow from it: `let skills = ai.skills()?; skills.get("notes")`. Ask again, or use `ActonAI::watch_skills()`, instead of keeping one value for the whole run.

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

## Calls that cannot work are not put to a person

A call that would be asked about is first shown to its tool. When the arguments alone show that it cannot work, it is refused with the tool's own answer, and the approval hook is not run. `edit_file`, `write_file`, `bash`, `web_fetch` and `web_search` look at their arguments this way.

- A tool registered with `with_tool_executor` has its `validate_args` called at this point, and again when it runs. It has to give the same answer both times and must not change anything. A hook that used to repair such arguments no longer sees them.
- In the audit trail and in a turn's record the call is refused, decided by `rules`. The reason is `DenialReason::CannotWork`.

## Which names the file tools refuse

Nothing to change in most programs. `PathValidator` compares `..`, `.git` and `.env` with whole names now, so `.github/workflows/ci.yml`, `.gitignore` and `.env.example` can be read and written by the file tools. If your program relied on them being refused, add them yourself:

```rust
let validator = PathValidator::new()
    .with_denied_pattern(".github")
    .with_denied_pattern(".gitignore");
```

A pattern you add is looked for anywhere in a path inside an allowed directory, as before. See [the names that are refused](/docs/secure-tool-execution#default-behavior).

## Images in tool results

A tool result that is a list of content blocks with an image in it is now shown to the model as text and images. This is the shape MCP servers return, so a model that was sent a screenshot as base64 text now sees the screenshot. Nothing changes for results that are not in this shape. To return an image from your own tool, see [Returning images from a tool](/docs/tools-and-streaming#returning-images-from-a-tool).

## Smaller changes

- `AgentInstructions::discover` and `discover_with_root` no longer fail when a file cannot be read: `left_out()` names it with the reason, and the other files are used. `InstructionsError::ReadFile` is still there and no longer returned.
- `acton_ai::cli` is the `acton-ai` command's own code. It is public only because the binary is built on the library, it changed throughout in this release, and it carries no promise from one release to the next. It no longer appears in the API documentation. An application should not call into it; what it needs from there, such as the parts of an approval question, is in `acton_ai::approval` and `acton_ai::project`.
- A `LaunchEvent` can be an `McpNotice`. A `match` on it needs a wildcard arm; an application can show its `text`, and the `acton-ai` chat does not.
- `ActonAIErrorKind` has a new variant, `TurnCancelled`, for a turn stopped with `CancelTurn`. It is not a failure: test for it with `ActonAIError::is_turn_cancelled` before you show an error.
- `ActonAIErrorKind` has another new variant, `SignInRequired { provider, reason }`. A turn on a single provider whose sign-in is missing or has ended, such as a ChatGPT plan nobody is signed in to, now fails with it where it failed with `ProviderError`. Test for it with `ActonAIError::is_sign_in_required` and ask the person to sign in again: no retry helps. In a failover chain the round passes to the next provider.
- `ActonAI::launch` no longer writes to stderr when the application has installed its own tracing subscriber. Nothing is printed in its place.
- The `acton-ai` binary runs its commands on a thread named `main` with an 8 MiB stack, on every platform.
- A request the provider reports no usage for is now counted by estimate. Some OpenAI-compatible servers send no usage, most often when streaming, and such a request used to count as nothing: without a ledger file a cap on that provider, in tokens or in dollars, never filled. The provider actor now counts one token for every three bytes of what it sent and of what came back, which overstates most text, and marks the `UsageReport` with `estimated: true`. `usage()` therefore reports tokens, and a cost where the provider is priced, for requests that showed zero before. `UsageSnapshot.estimated_requests`, `ProviderUsage.estimated_requests` and `SpendSoFar.estimated` say when a figure is partly an estimate, and the chat's status row then reads `about $0.31`. `LLMStreamEnd.usage`, responses and run records still carry only what the provider said. With a ledger file nothing changes: such a request is charged its whole hold, as before.
- `ActonAIBuilder::spend_carried(carried)` starts a runtime's caps from what earlier runtimes used, for an application that starts one runtime after another and keeps no ledger file. Take the count from the runtime as it stops: `shutdown_with_usage(limit)` takes no new prompt, waits up to the limit until every turn and every request has ended, streamed or not, and returns the last `UsageSnapshot` with `settled` saying whether it got there. It returns that even when the stop fails: `stopped` holds the result `shutdown()` would have given. Call `to_carry()` on that snapshot. It holds tokens by provider, which the next runtime prices with its own rates. `UsageSnapshot.carried` shows it; it is counted in `budget` and is no part of the runtime's own totals. With a ledger file, or with `spend_on`, it is left out and a warning is logged, so nothing is counted twice. `UsageSnapshot::spend()` counts what was carried as well, with a cap and without one, so the figure an application shows goes on from one runtime to the next; `SpendSoFar::unpriced` is `true` when carried tokens belong to a provider that has no price in the new runtime and are therefore in no dollar figure. `cost`, `totals` and `providers` remain the runtime's own.
- `UsageSnapshot`, `ProviderUsage`, `ModelUsage`, `SpendSoFar` and `UsageReport` are `#[non_exhaustive]`. Reading them is unchanged; build a `UsageReport` with `UsageReport::new(provider, model, correlation_id, agent_id, usage)`.
- `ActonAIBuilder::spend_on(&other)` launches a runtime that keeps no books of its own: its requests are counted by `other`'s accountant against `other`'s budget. For a runtime that does part of another's work in the same process.
- `LLMRequest::simple`, `LLMRequest::with_system`, `ActonAI::prompt` and `Conversation::send` accept `Content` as well as text. Calls that pass text are unchanged.
- `InitLLMProvider` has a new `client` field. Build the message with `InitLLMProvider::new(name, config)`, or call `LLMProvider::spawn`.
- `TokenEstimator` has a new method, `estimate_image`, with a default. Custom estimators compile unchanged and count each image as 1,600 tokens.
- When history is trimmed to fit the context window, the newest exchange is now always kept, even when its own estimate is over budget. It was previously dropped, which sent the model an empty conversation.
- Trimming also always keeps the newest user message, and the default strategy is now `keep-system-and-recent`. Set `strategy = "keep-recent"` under `[context]` to let the system prompt be dropped as before.
- Trimming keeps your earlier messages ahead of the model's turns, in up to a quarter of the budget, under a line that begins `[earlier messages dropped]`. A trimmed history can therefore open with a user message the conversation did not contain word for word.
- The context estimate now counts the name and arguments of tool calls, so a turn that writes files is trimmed sooner. A custom `TokenEstimator` that implements `estimate_message` itself should count them too.
- An application with its own approval hook: answer a person's no with `ApprovalDecision::Declined { words }`, where `words` is what they wrote with it, if anything. `ApprovalDecision::deny(acton_ai::approval::refusal::declined(tool))` is taken for a no without words. The turn then remembers the call, and the same tool with the same arguments is refused until the person's next message without asking them again; the model reads `refusal::declined_already(tool)`. `refusal::is_declined(reason)` tells a person's no from other refusals. A hook that refuses with a reason of its own is asked every time.
- A checkpointed turn can be resumed under another round limit. `TurnFingerprint::of` no longer covers `max_tool_rounds`, so a turn that stopped with `RoundsExhausted` goes on when you resume it with a higher limit, as that error has always said, where it used to fail with `InputsChanged`. A lower limit than the rounds already spent gives `RoundsExhausted`. A record written by 0.42 still resumes under the limit it was written with. Code that compares fingerprints of its own gets other values than before.
- `ToolExecutorTrait` and `ToolExecutorFn` have a new method, `waits_for_person(args)`, with a default that answers `false`. An existing tool needs no change. Answer `true` for a call that puts a question to a person and waits: a turn does not hold such a call to its time limit for tools.
- The context window is now sized to the model when you set none. It was 8192 tokens for every model. Requests carry more history, so a long session costs more per request than it did, and far more on a model that holds a million tokens. Set `context_window_tokens` on a provider to cap what is sent, or `total_usd` under `[budget]` to cap what is spent. See [What a larger window costs](/docs/conversation-management#what-a-larger-window-costs). Each provider has its own window: read it with `ActonAI::context_window_for`. `ActonAI::context_window` still returns the default provider's.
- Auto-compaction is now on by default for every provider whose window size is known and is at least 32,000 tokens. When a history reaches 80% of the budget, the older part is summarized by one extra request to the same provider, which is billed like any other and counts against a budget. On a model's real window that happens only in long sessions. Write `auto_compact = false` under `[context]`, or call `ActonAIBuilder::without_compaction()`, to keep the old behaviour of trimming without a summary. A smaller window, and a model left on the 8192 fallback, are not compacted unless you write `auto_compact = true`. The summary message now also carries what the user asked, word for word, so `CompactionRecord.summary` is longer than the provider's reply, and a pass that could fold less than a quarter of the budget is skipped. `compact_threshold` and `keep_recent_turns` now apply without `auto_compact`, so a value out of range there fails the launch where it used to be ignored.
- `Conversation::history()` can get shorter after a turn. When a turn compacts, the conversation now holds the summary in place of the messages it covers, and the message you sent and its answer are the last two. Code that saves `history()[saved..]` after each turn must not assume the history only grows. Save the message, then each of `response.compactions` with `persistence::save_compaction`, then the answer, and resume with `persistence::load_conversation_history`.
- `CompactionRecord.elided_prefix_len` on a response from a `Conversation` now counts messages of the conversation's history. On a response from `prompt` it counts messages of the list you passed, as before.
- A summary message can hold more than one summary. A second compaction keeps the first summary word for word and adds its own after it, under a line that begins `[later in the conversation]` (`memory::BRIEFING_CONTINUES`). `CompactionRecord.summary` is then the whole of that, not only what the model wrote on that pass. Code that shows a summary to a person can split it on `BRIEFING_CONTINUES`.
- The summarization request is different on a second and later pass. Its system message is `COMPACTION_PROMPT` followed by `COMPACTION_CONTINUES_PROMPT` or `COMPACTION_REPLACES_PROMPT`, and its user message opens with the earlier summary between two marker lines, ahead of the transcript. A test double that recognizes a summarization request by a system message equal to `COMPACTION_PROMPT` should test that it starts with it. `memory::transcript` gives a summary message's entry as the user's words it carries, and no entry when it carries none.
- `LLMRequest` has a new public field, `max_tokens`. Build the message with `LLMRequest::builder()`, which leaves it unset; `.max_tokens(n)` sets it.
- `LLMRequest` also has a new public field, `own_call_ids`. The builder leaves it `false`, which keeps what a request did; `.own_call_ids(true)` sets it. With `true`, the provider actor names each tool call in the reply with a `ToolCallId` of ours in place of the provider's id.
- A request can now ask for a shorter reply than the provider's `max_tokens`: the prompt loop sets `max_tokens` on each request to what the prompt leaves of the context window. The built-in clients send the smaller of the two. A custom `LLMClient` that sends a reply limit should send `request.reply_limit(configured)`. One that ignores it works as before, and on a small window can ask its model for more than fits.
- A context window under 16,384 tokens now holds back a quarter for the reply where it held back half, and no less than 2048 tokens or half of itself. More history is sent to a small model than before. Set `reserved_for_response` under `[context]` to choose the figure yourself.
- When the newest tool result does not fit the window, the model now gets its start and its end around a line that says what was left out. It was replaced whole before. Code that looked for the placeholder text in the last tool message will not find it there.
- A provider whose window leaves under 8,000 tokens for the prompt logs one warning at launch. Read it with `ActonAI::small_window_notice`. The warning for a model of unknown size is now this one, with different wording.
- `LLMClient` has a new method, `model_limits`, with a default that reports nothing. Implement it on a custom client to tell the runtime how much your model takes.
- Launching a runtime may now make one short request to a provider's server to learn the model's size. It happens only for a model the built-in table does not list and no setting sizes. A server that does not answer costs at most three seconds, once.
- A supplied or built-in client's request with an image that cannot be sent is refused before dispatch and no longer counts as a provider failure.
- `acton-llm` has a new `client` feature that provides the trait without the HTTP clients. The `transport` feature includes it.

## The approval desk

New: `acton_ai::approval::desk` puts a tool call to a person, for any front end. Build rules with `ApprovalRules::new(mode)` and `preapprove(names)`, and pass the approvals to `SafeDefaults::ask_through(&approvals)`. The desk follows `cli.approval`, which `ActonAI::change_settings` changes while the runtime runs. Answer with `Answered::new(ticket, answer)`, and add `.saying(words)` when the person wrote something with a no.

`Approvals::staff_while` refuses what is open when the person leaves, `never_unasked` asks where the mode is `auto`, and `CallAnswered` is broadcast with who decided each call. See [The approval desk](/docs/tools-and-streaming#the-approval-desk).

An application with several conversations open can name who answers for each of them, with `Approvals::staff_conversation`. Their questions do not wait for each other. An "always" counts only in the conversation it was given in.

For a run with nobody to ask, `Approvals::refusing_by_default(tools)` leaves the listed tools running. A `deny` that somebody wrote comes before every list. A `match` on `ApprovalDecision` can meet `AsListed`: the call runs because the operator listed the tool.

When you show a call that did not run, read `refused` on `LLMStreamToolResult` or `ToolEnded`, and not the text of `summary`.

## Approval questions

A person can now read all of a call before they allow it, and a call that no front end would show in full is refused without asking. The approval desk refuses it for you. An application with its own approval hook should do the same: before it asks, deny a call that `approval::too_long_to_ask` names a reason for. The reason tells the model to make smaller calls. It applies to a call with more than 200,000 bytes of arguments (`Limits::whole_bytes`).

A change the model proposes to a setting is shown in full too. `ProposeSetting::reason` is the whole reason, up to 2,000 characters. A longer one is refused, and the person is not asked. Where a card has no room for that much, `ProposeSetting::parts(Extent::Short, &limits)` gives each text by its two ends and says in `shortened` that it did. `Extent::Whole` gives all of it.

## Instruction files

New, for an application that asks a person before it uses a file somebody else wrote:

- `InstructionLayer::leads_to` is the file a linked `AGENTS.md` leads to. Show it before the person agrees.
- `agreements::Agreements` is an actor that keeps the answers. Ask it with `CheckAgreement`, tell it with `RecordAnswer`. An answer covers the path, the text and where a link leads, so a file that changes is asked about again.
- `AgentInstructions::keeping` drops the layers a person left out.
- `TurnOptions::context_sources` names the files a turn was told of in the audit trail.
- `instructions::InstructionFiles` is an actor for one chat that does all of this but the showing. It reads the files again before each message, so an edit is not used until the person has seen it.

```rust
let agreements = Agreements::spawn(&mut runtime, &answers_file).await;
let files = InstructionFiles::start(
    &mut runtime,
    InstructionFilesConfig::new(agreements)
        .for_folder(&folder)
        .with_own_file(home.join(".agents/AGENTS.md"))
        .showing_to(&panel),
)
.await;

// Before each message. When no answer comes in time, send it without any file.
let given = files.ask_with_timeout(InForceNow, Duration::from_secs(2)).await;
let given = given.map(|said| said.in_force).unwrap_or_default();
conversation.set_system_prompt(given.after("Be brief.")).await;
let options = TurnOptions::new().context_sources(given.sources);
```

- `InForce::waiting` names the files that were left out because the person was not asked yet.
- The actor given to `showing_to` gets an `InstructionsChanged` after the first look and after each change. `InstructionsView::next` is the file to ask about. `LookNow` gives the same view on request, and `publishing_to` puts it in a `watch` channel for a window outside the actors.
- `DecideLater { shown }` says that they want to decide later. The file stays out, and this chat asks again only when it changes or they want to be asked.
- `InForce::news` has what they were not told yet of files that cannot be used. Say it, then send it back in `LeftOutTold { news }`.
- `AnswerAbout` keeps what the person said. Its reply is the new view, or an `AnswerError` when the file has changed since they were shown it. `AskAgain` brings back a file they left out.
- A supervisor can run it: call `InstructionFiles::configure` in the child's setup.

**Keep the answers file where the model's tools can't write.** A tool that can write there could answer for the person. The library can't check this, because it doesn't know which folders your tools reach.

**An answer can count in several programs.** `agreements::shared_file()` names the file in which the CLI keeps the person's answers. Start `Agreements` on it to share them. An answer decides what the model is told, so keep the model's tools away from the file, on every run and not only on those that ask:

```rust
if let Some(folder) = agreements::shared_file().as_deref().and_then(Path::parent) {
    builder = builder.shield_from_tools(folder);
}
```

The built-in file tools then refuse the folder. A shell command can still reach it with the sandbox off, or when the workspace holds the folder, as a home folder does. `instructions::own_file()` is the path of the person's own `AGENTS.md`.

`keep_tools_out_of` is the stronger choice, and it has a price. It closes the folder to sandboxed commands as well, once the folder exists. In a workspace that holds it, no tool can then create a file directly in the workspace, and a launch where nothing can hold a command back fails. Use it for what a tool must not read, such as a credential.

## Project memory

New: `acton_ai::memory` keeps facts about projects and offers a model the tools for them, as the chat does.

- `FactStore` is the actor that holds the facts. It answers `SaveFact`, `UpdateFact`, `ForgetFact`, `ListFacts`, `ListFactEvents`, `ListFactProjects` and `EraseFactHistory`. Start one with `FactStore::start(&mut runtime, &FactStoreConfig::shared(&config, None), secrets)` for the person's own work, and with `FactStoreConfig::in_memory()` or `FactStoreConfig::at(file)` for a test or a trial.
- `secrets` are the keys and tokens to keep out of the facts. `ActonAI::secret_source` gives a runtime's. A program that has no `ActonAI` passes `SecretSource::from_config(&config)`, and a test `SecretSource::default()`, which knows none.
- `SaveFact` has `refuse_nearly_the_same`. `true` refuses a fact that is saved in slightly other words, with `FactError::NearlySaved`, which carries the one that is there.
- `UpdateFact` and `ForgetFact` have `expected_revision`. Give the revision the change was decided on, and it is refused with `FactError::ChangedSince`, which carries the fact as it is, when someone else was faster.
- Build an author with `FactAuthor::model` or `FactAuthor::person`.
- `Project::of_folder` finds the project of a folder a person picked, and `config::session_database` says where the command line keeps its chats.

### What one chat knows

`ProjectMemory` is an actor for one chat. It remembers which facts the model was told, and in which wording:

```rust
let place = FactStoreConfig::shared(&config, None);
let facts = FactStore::start(&mut runtime, &place, ai.secret_source()).await?;
let memory = ProjectMemory::start(
    &mut runtime,
    ProjectMemoryConfig::new(facts, project.key())
        .in_app("your-app")
        .for_session("api")
        .counting_turns_in(sessions)
        .within(ai.context_window_for("main")),
)
.await?;

let told = memory.ask(WhatWasTold).await?;
let prompt = told.after("Be brief.");
let conversation = MemoryTools::new(memory.clone())
    .install(ai.conversation().system(&prompt))?
    .build()
    .await;

// Before each message the person sends:
if let Some(news) = memory.ask(NewsForTurn).await?.result? {
    conversation.note(news.text.clone()).await;
    memory.send(NewsTold { news }).await;
}
```

- `WhatWasTold` gives the text for the system prompt, and the facts in it as data.
- `NewsForTurn` gives what others changed since the model last heard. It gives the same news again until `NewsTold` says that the model has it, so you can wait for the answer as briefly as you like: what comes too late comes with the next message. `MemoryNews` has the text for the model and lists of the facts that were saved, changed and forgotten, for your own words to the person.
- When you open a saved conversation again, pass its history through `told.resume(history)`. News from last time then gives way to the list in the new prompt.
- `LookUpCall` gives the fact that a call to `memory_update` or `memory_forget` names, to show when you ask the person about the call. If the error's `refuses_the_call()` is true, refuse the call with that error's text and ask nobody. The library's approval desk does all of this once you call `Approvals::show_facts_of(&memory)`.
- `ConversationCleared` says that the model has forgotten everything but its system prompt.
- `FactWatch::start` sends a `ProjectMemoryChanged` with the project's facts to an actor of yours, at once and within about two seconds of a change, also one that another application made. Stop it when nobody looks.

## A record of every turn

New: `record::TurnRecords` is an actor that keeps a record of every turn of the conversations you name. It writes each record while the turn runs, keeps your providers' keys out of it, says who decided each call, and removes the oldest records once they take more than the limit you set. See [Recording every turn](/docs/conversation-management#recording-every-turn).

When a session is deleted, the store broadcasts `memory::SessionDeleted`, and `TurnRecords` removes the session's records and answers with a broadcast `RecordsRemoved`.

Every run record has `meta.setup`: one id for what the run was made with, which is the version of acton-ai, the provider's type and address, the model, the system prompt, the tools offered, the sampling settings, the limits and the safety settings. The same setup has the same id on any machine, and your API key is no part of it. The interactive chat shows the end of the id in the row at the bottom of the window, the whole id in `/receipt`, and says which parts changed when a turn's setup differs from the one before it, a turn of an earlier sitting included. See [the setup a turn was made with](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#the-setup-a-turn-was-made-with).

## What a turn took

New in `acton_ai::record`, each read from a turn's `RunRecord` as plain data, so an application shows it in its own words:

- `TurnReceipt`: the models that answered, the tool calls with who decided them, the tokens, the cost and the web pages the turn drew on.
- `ContextFigures`: how full the model's window was, what the last request carried and what the model no longer has.
- `Setup`: the system prompt, tools, model, sampling and answer format a turn was made with, named by one code. `Setup::changed_since` says which of them differ from an earlier turn.

`DecidedCall::decided_by` is a `DecidedBy`, the approval desk's own type.

`UsageSnapshot::plan_use` says what each ChatGPT plan has used, in tokens and against its cap.

## Cases and checks

New: `acton_ai::case` makes a test case of a recorded turn and holds an answer against its checks. The dataset is the one `acton-ai eval` runs. See [Making a test case of a turn](/docs/conversation-management#making-a-test-case-of-a-turn).

New: `acton_ai::case::suggest` asks a model for the check a test case should make. See [Asking the model for the check](/docs/conversation-management#asking-the-model-for-the-check).

A dataset's `history` can hold tool calls and what they returned.

## Running a turn again

New: `acton_ai::again` runs a recorded turn several more times and says how often it went the same way. See [Running a turn again](/docs/conversation-management#running-a-turn-again).

A program of your own keeps every run until it calls `RunsConfig::with_limit_mb`, and removes a deleted session's runs once `RecordsConfig::with_runs` names their folder. Sessions that are kept in a runtime without an `ActonAI` need a `record::RecordsRemover` there. See [Recording every turn](/docs/conversation-management#recording-every-turn).

## Running a chat

New: an application that keeps its own loop around a `Conversation`, with a queue, saves and stopping, can let `session::sessions` do that and only draw the `View`. See [Let a session run the chat](/docs/conversation-management#let-a-session-run-the-chat).

The parts it is made of can be used alone:

- `acton_ai::input` has the rules a front end needs around its text box. `MessageQueue` keeps what a person writes while the model works, and holds it when an answer failed. `Recall` is the way back through the messages sent before. See [What a person writes](/docs/api-acton-ai#what-a-person-writes).
- `session::turn::Saved` says what a turn added to the history, also after a summary or a second try at a message. `ActonAI::secrets` gives the keys and tokens to take out before you save. See [Save what a turn added](/docs/conversation-management#save-what-a-turn-added).
- `session::open::OpenChat` finds, claims and reads a saved session. It never reads what another program is still writing. See [Open a saved chat](/docs/conversation-management#open-a-saved-chat).
- `OpenedChat::rows` gives a saved chat as rows to draw. See [Draw what was said](/docs/conversation-management#draw-what-was-said).
- `acton_ai::session::note` reads and writes the text a `TurnNote` holds, for an application that shows a saved chat the way the person saw it. `Note::for_turn` makes the `TurnNote`, `note::read` reads one back, and `note::by_question` puts each at its question. Most of its types are `#[non_exhaustive]`: start from `Note::ended`, `Tool::new`, `Returned::new`, `AnsweredBy::new` or a default, and set the public fields you need. See [Keep what a turn showed](/docs/conversation-management#keep-what-a-turn-showed).
- `memory::note::read` takes a user message apart: what the person said, and the notes in it by kind, such as a command they ran with its output and ending. See [Let the person run a command](/docs/conversation-management#let-the-person-run-a-command).
- A turn begun with `TurnOptions::add_from(&actor)` asks that actor, between two of its rounds, for what the person has written meanwhile, and takes it in. See [Add to a turn while it runs](/docs/conversation-management#add-to-a-turn-while-it-runs).

Give what `OpenChat` says was added to the last question to the conversation next to the history, so that "try again" keeps the question in its place:

```rust
let conversation = runtime
    .conversation()
    .restore(chat.history)
    .restore_added(chat.added)
    .build()
    .await;
```

## Going back in a saved chat

New: `BranchSession` lets a saved session go on from an earlier message and keeps what it had as a chat of its own. `AlsoIn` names the other sessions that hold some of the same messages. See [Let a saved chat go on from an earlier message](/docs/conversation-management#let-a-saved-chat-go-on-from-an-earlier-message).

## Keep the files a turn changes

New: an application can keep a file before a tool changes it, with `KeptFiles`. Send it `PutBack` with a turn, and the files that this turn and all later ones changed go back to how they were. The answer names the turn that undoes it. See [Keep the files a turn changes](/docs/conversation-management#keep-the-files-a-turn-changes).

## Closing folders to a chat's tools

New: [`safe_start`](/docs/tools-and-streaming#a-chat-with-a-person) starts a chat with a person and closes the folders that the command closes: the sign-ins, the person's answers to a project's files, and their settings.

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

### Images a model does not take

A provider that does not take an image refuses the whole request, and the image stays in the conversation, so the next request is refused too. The turn fails. The error says when the model takes none.

A chat with a person in it can go on instead:

```rust
let options = TurnOptions::new().leave_out_refused_images();
let answer = conversation.send_with(content, options).await?;
if let Some(left_out) = &answer.images_left_out {
    // Tell the person: the model answered without these.
    show(&left_out.images, left_out.takes_none);
}
```

Leave it off where nobody sees that an image was missing, as in a test of a model: an answer about an image the model was not shown is no result.

## Pointing at a file with `@`

New: with `acton_ai::mention` a front end can list a project's files while a person types after an `@`, and send the pictures they name. See [Pointing at a file with `@`](/docs/api-acton-ai#pointing-at-a-file-with).

Files that git tracks although an ignore rule matches them are not listed. Typing the path still works.

## Calling a person back

New: `acton_ai::attention` decides when a person who has gone to another window should hear that an answer is needed, or that long work is done. Send its actor what happens in each conversation, and show the `Notice` it broadcasts in your front end's own way. See [When to call a person back](/docs/api-acton-ai#when-to-call-a-person-back).

The interactive chat does this, and sets the terminal's title. `notify = false` under `[cli]` turns both off.

## Models that join while a runtime runs

`ActonAI::add_model(provider, model)` adds a model that is in no file. See the [API page](/docs/api-acton-ai#add-model).

`ActonAI::list_models(provider)` asks a provider's service for its models, for a list a person picks from. With `add_model()` a front end can offer every model a provider has, not only the configured ones. In the chat, `/model` does. See the [API page](/docs/api-acton-ai#list-models).

A client of your own can answer too: implement `LLMClient::available_models()`. Without it, the list says that the client can't tell.

## Setting up a first model

New: `acton_ai::first_model` says what a machine has that can serve a model, asks a server which models it lists, and creates a first configuration file at a path you choose. It is what the CLI's first run and `init` use. `Choosing`, and `Chooser`, the actor that holds one, keep the state of the choice for a front end that shows it step by step. See [Writing a first file from your own app](/docs/providers-and-configuration#writing-a-first-file-from-your-own-app).

## Settings of one conversation

New: `acton_ai::config::conversation::ConversationSettings` holds the provider, reasoning effort and temperature that a person chose for one conversation, reads and writes them as the text a saved session keeps, and says which provider answers when that session is opened again. A settings list made for one conversation can have the source `SettingSource::Conversation`. See [What one conversation chose for itself](/docs/api-acton-ai#what-one-conversation-chose-for-itself).

## Turns that report to an actor

New: the actor named with `report_to` is sent the tokens, the tool calls and the end of a turn. It is also sent a `RoundStarted` for each request to the model and one `TurnSettled` when nothing of the turn runs any more, and `ToolEnded::output` holds what the tool returned, not redacted. See [Report a turn to an actor](/docs/conversation-management#report-a-turn-to-an-actor).

## When a server or a setting changes

`ActonAIBuilder::start_without_what_failed()` lets a launch go on without an MCP server or a skill path that fails, for an application a person sits at. The interactive `chat` does this. See [When a server does not start](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/mcp.md#when-a-server-does-not-start). `McpTools::origin` says which server a tool belongs to.

`ConfigChanged` is broadcast, and `change_settings()` answers, once the runtime uses the new value. Whoever hears of a change can send a question at once and count on it. A context window that a provider's server has to be asked about is the exception: a `LimitsChanged` of its own tells you.
