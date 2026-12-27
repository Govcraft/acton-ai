# Changelog

All notable changes to this project are documented in this file. The project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Breaking

- `PersistenceConfig` has a new public field, `session_locks`. Code that lists its fields has to name it; `PersistenceConfig::new` and `Default` do not change.
- `DeleteSession` refuses a session that another store has claimed, with an error whose `is_session_open_elsewhere()` is true. It used to delete it under the program that had it open.
- `acton-sandbox` is 0.3.0. `ProcessSandboxConfig` has new public fields, `kept_out_paths`, `shielded_paths` and `unwritable_paths`, so code that lists every field has to name them.
- `NamedProviderConfig` has a new field, `prompt_caching`. Code that builds one field by field must set it; `None` means on.
- `NamedProviderConfig` has a new public field, `reasoning_field`, so code
  that names every field when it builds one needs `reasoning_field: None`.
- `ReasoningEffort` has two more levels, `XHigh` and `Max`, and is `#[non_exhaustive]`: a `match` on it needs a wildcard arm. `ReasoningEffort::ALL`, `as_str` and `from_name` list, name and read them.
- `CliFileConfig` has a new field, `notify`. Code that builds one field by field must set it; `None` means on.
- `StopReason` has a new value, `SchemaEnforcementFailed`: the provider could not make its reply fit the schema it was held to. A `match` on it needs an arm for it. Whoever calls a client directly has to discard such a reply and run none of its tool calls.
- A `type = "openai"` provider at OpenAI's own address, regional addresses included, now uses the Responses API. The newest OpenAI models take tool calls only there, or only without reasoning on Chat Completions. `api = "chat-completions"` in the provider's settings goes back. A provider with another `base_url` stays on Chat Completions.
- `seed`, `stop_sequences`, `frequency_penalty` and `presence_penalty` are refused for such a provider, because the Responses API has none of them. The error names the setting and gives the line to add for Chat Completions. It comes before any request: at launch, and when `run-job`, `eval` or `/again` begins.
- `NamedProviderConfig` has a new field, `api`. A struct literal needs it.
- `BudgetScope` has a new variant, `Shared`, and is now `#[non_exhaustive]`.
  `BudgetFileConfig` has a new field, `chatgpt_tokens`.
- `CollectedResponse` has a new field, `images_left_out`. Code that builds the struct field by field needs to set it, or can use `CollectedResponse::new`.
- `NamedProviderConfig` has a new public field, `models`. Code that builds one
  field by field has to name it.
- `ActonAIErrorKind::ProviderError` and `ProviderAttempt` have a new field, `remedy`, and `ProviderAttempt` is `#[non_exhaustive]`. See the upgrade guide.
- `ActonAI::provider_names()`, `provider_model()` and `provider_failover()`
  return owned values, because a runtime's providers can change while it runs.
- `ActonAI::skills` returns the `Arc<SkillRegistry>` itself and not a reference to it, because the skills can change while the application runs.
- `config::SkillsFileConfig` has a new field, `folders`.

### Upgrading

- A script that runs `acton-ai --json session delete` and reads its sentence from stderr has to read the JSON on stdout instead. The sentence is no longer printed with `--json`.

### Added

- Several chats can run side by side. A session is open in one process at a
  time: a second `acton-ai chat` in a project whose chat is open in another
  terminal gets the project's next chat (`api-2` beside `api`) and says so,
  and a project can now have several chats. With none open, `chat` continues
  the one used last. The row at the bottom of a chat starts with the
  session's name. See
  [Several chats at once](docs/reference/cli.md#chat).
- The model is told what day it is. A model takes the end of its training
  data for the present: asked the date it gave a year that had passed, and
  it argued with news newer than itself. `chat`, `heartbeat` and `serve` now
  end the system prompt with one line that names today's date and says that
  what the model remembers may be out of date. Only the day is named, so a
  provider's prompt cache keeps working through the day, and a chat that
  runs past midnight is told the new day on its next turn. Turn it off with
  `date_in_prompt = false` under `[defaults]`. `run-job` and `eval` are not
  told, so a job is sent the same prompt on any day, unless the run passes
  `--date`. In the library it is off unless asked for:
  `ActonAIBuilder::date_in_prompt` for every prompt and
  `PromptBuilder::date_in_prompt` for one. The day comes from the runtime's
  `TimeSource`, so a driven time source gives the same line on every run.
  See [Today's date](docs/reference/cli.md#todays-date).
- `/settings` in a chat lists the settings it runs with and where each value
  came from: a flag, the environment, the configuration file or the default.
  An API key is never shown. A setting is changed from the list or in one
  line, such as `/settings temperature 0.2`, and every value is checked
  first. Approval, reasoning effort and temperature change in the running
  chat; the rest are read when a chat starts and can be saved for the next
  one with `--save`. Saving keeps the file's comments and layout. Turning
  approval to `auto`, the sandbox off, or the spend cap up waits for a typed
  word. `acton-ai settings` lists the same from the shell, and `settings set
  NAME VALUE` saves a change. See [Settings](docs/reference/cli.md#settings).
- `Conversation::set_sampling` replaces a conversation's sampling settings
  from its next turn.
- The interactive chat keeps a record of every turn and shows what the turn
  took. The line under a turn now reads `3 tool calls, 1 you approved · 38s ·
  $0.04 · recorded …9edd1r`: how many calls you allowed when asked, the cost
  when every provider that answered has a price, and the end of the turn's
  id, which names its record. Without a price the line shows the tokens and
  no dollar figure. `/receipt` shows the last turn in full: the model and
  provider that answered, each tool with who let it run or stopped it, the
  tokens, the cost against the cap, and where the record is. The row at the
  bottom shows what has been spent, against the cap when `[budget]` sets one,
  and shortens its words in a narrow window before it drops a figure.
  A record is the run record `run-job --record` writes, one file per turn
  named by the turn's id, in a directory per conversation under `turns`
  beside the session database, with provider keys replaced and readable by
  its owner only. Turns that fail and turns you stop are recorded too.
  `record_chat = false` under `[cli]` keeps none. Once the records of all
  chats together take more than 1,024 MB, the oldest are removed after a
  turn until they fit, and the chat says how many went. A chat never removes
  a record of its own conversation. `record_chat_max_mb` under `[cli]` sets the
  limit, and `0` means none.
- Every run record names the setup its run was made with as one id,
  `meta.setup.id`: the same wherever the version of acton-ai, the provider's
  type and address, the model, the system prompt, the tools offered, the
  sampling settings, the limits and the safety settings are the same, and
  never made from an API key. `meta.setup.parts` holds each part, or a digest
  of it, so two records show which one differs. The interactive chat shows
  the end of the id in the row at the bottom, the whole id in `/receipt`, and
  a line under a turn whose setup differs from the turn before it, such as
  `setup changed since the last turn: model, tools · was …9dxsxz, now
  …1f2ysp`. That holds across sittings, so a chat taken up again with another
  model says so. A turn that another provider took over names that provider
  and its setup. See
  [The setup a turn was made with](docs/reference/cli.md#the-setup-a-turn-was-made-with).
- `SetupId`, the id of a setup: a type id with the prefix `setup`, made from
  a name-based UUID (version 5), where every other id here is made from the
  time (version 7).
- `Conversation::send_with` sends a message with a `TurnOptions`: where the
  turn's tokens go, a `RunRecorder` to record it in, and the `TurnId` it
  takes. `send` and `send_streaming` are unchanged.
- In the interactive chat, a line that starts with `!` runs a shell command
  as you: in your shell and the workspace, outside the sandbox and without
  the approval step, which are for the model's calls. Its output shows as it
  arrives, in the command's own colours, and Esc or Ctrl+C stops it with
  everything it started. The command and its output join the conversation as
  a note the model reads with your next message, and are saved with the
  session. No request is made for it. A command entered while the model
  works runs when the turn ends. A program that takes over the screen, such
  as `vim`, is stopped with a message. A command that prints without end is
  read no faster than the screen shows it, so stopping it is immediate. The
  model is given the start and the end of the output, at most a sixteenth of
  its context window. See
  [Run a command yourself](docs/reference/cli.md#run-a-command-yourself).
- A note is told apart from a request when a history is trimmed or
  summarized. `Conversation::note` now takes text and wraps it in two marked
  lines that share an identifier (`memory::note`). A request sent with a note
  is kept as the request alone, a message that is only notes is never kept as
  an earlier request or taken for the turn's request, and the summarizer
  reads a note under a label of its own. A note is cut when it is added, to
  an eighth of the conversation's context window and 16,000 bytes at most.
  A note is text: it can no longer carry an image.
- A turn can report to an actor instead of being waited for.
  `Conversation::start` with `TurnOptions::report_to`, and
  `PromptBuilder::report_to` with `start`, return the turn's `TurnId` at
  once. The actor is sent a `StreamToken` for each token and one `TurnEnded`
  with the answer or the error, after the last token. A conversation's
  history holds the answer before `TurnEnded` is sent. If the actor has
  stopped when a token is due, the turn is cancelled.
- A turn can be cancelled by its id: broadcast `CancelTurn`, or call
  `ActonAI::cancel_turn`. It ends as a turn whose caller stopped waiting
  does: its spend is settled and it is recorded as interrupted. Whoever
  waited for it gets the new `ActonAIErrorKind::TurnCancelled`
  (`ActonAIError::is_turn_cancelled`). A cancel sent any time after `start`
  returns reaches the turn, and one for a message still waiting in a
  conversation's line takes it out of the line.
- `UsageSnapshot::spend` gives what has been spent and the cap it counts
  against, the figure the chat's status row shows. `ActonAI::pricing` is now
  public, and `ActonAI::is_priced` says whether a provider has a price.
- `acton-ai-testkit` 0.1.1: `Round::text_chunks` and `Round::text_by_word`
  send an answer in pieces, `.paced` waits before each stream event so a
  test can act in the middle of an answer, and `MockServer::start_looping`
  starts its script again instead of failing after the last round.
- `Conversation::note` adds a user message to the history without sending
  it, for something the model should know and is not asked about. The model
  reads it with the next message.
- `RunningCommand::take_stdout` and `take_stderr` in `acton-sandbox` hand out
  a command's output to be read while it runs.
- A provider of `type = "ollama"` now speaks Ollama's own API through the
  new `acton_llm::OllamaClient`, and has the model loaded with a context
  window an agent can work in. Ollama gives a model 4096 tokens on a machine
  with less than 24 GiB of video memory, which the built-in tools and the
  system prompt nearly fill. The runtime now asks for 16,384, steps down to
  8192 when that does not fit in memory, and keeps a size of 8192 or more
  that the server already gives the model. `context_window_tokens` on the
  provider is the size the model is loaded with, and the launch fails with
  the server's own words when the model cannot have it. Every request names
  the same size, so the model is not loaded again between a turn and a
  summary. See
  [Ollama](docs/src/app/docs/providers-and-configuration/page.md#ollama).
- `LLMClient::settle_window` lets a client choose the context window its
  server takes on each request. It answers with a
  `acton_llm::WindowSettlement`: the model's limits, the size to name on
  each request and anything the person running the model should be told.
  The default reports `model_limits` and settles nothing.
  `ClientRequest::context_window` carries the settled size to the client.
- `DescribeModel` has a `wanted` field, the window the user set, and
  `ModelDescription` has `notices` and `refusal`. A provider actor keeps the
  window its client settled and names it on every request.
- Three `TurnLifecycle` events say what happens to a turn's history.
  `ContextMeasured` is published on each round of a turn whose provider has
  a context window: the history's size and the room it has, both without the
  system messages. `ContextTrimmed` is published when a history did not fit
  and older parts were left out of the request. `ContextCompacting` is
  published when a summary is asked for, before its outcome is known;
  `ContextCompacted` still follows a summary that was used.
- `acton-ai eval JOB --dataset cases.jsonl` runs a job over a dataset and
  scores the answers. Each case names its input and the checks its answer has
  to meet: `contains`, `not_contains`, `equals`, `regex`, `json`,
  `tools_called` and `tools_not_called`, plus an optional `--grader` command.
  `--trials` repeats each case, `--concurrency` runs trials side by side, and
  `--out` keeps `results.json` with one run record per trial. `--baseline`
  compares the run with an earlier one case by case and reports the change
  with a 95% interval. The command exits with the new code 8, `eval_failed`,
  when the pass rate is under `--fail-under` or fell more than `--max-drop`
  from the baseline. See
  [Evaluate a job](docs/reference/cli.md#evaluate-a-job).
- `acton-ai case RECORD --expect JSON --dataset cases.jsonl` turns the record
  of a run into a case `eval` can run, so a failure in production becomes a
  regression test in one command. Only the run's input moves into the case.
  Values marked as credentials are replaced with `[redacted]`, and the
  command warns about values it kept that could be keys. See
  [Turn a failed run into a case](docs/reference/cli.md#turn-a-failed-run-into-a-case).
- `eval` tells an outage from worse answers. When the bar is missed and the
  trials that failed at the provider could account for all of it, the command
  exits with code 5, `provider`, and `verdict.undecided` is true in the
  results. It exits 8 only when the bar is still missed with those trials
  counted as passes.
- `eval` refuses a dataset with a case that has no checks under `expect`
  when there is no `--grader`, since any answer would pass it.
- `eval --grader-timeout SECONDS` stops a grader that takes longer over one
  answer and fails that answer. The default is 120.
- The Harbor adapter takes `--ak max_tokens=N`, and passes the task's
  instruction to the run as a file, so an instruction of any length works.
- The Harbor adapter tells the run how much context the model has, from
  LiteLLM's table of models, or `--ak context_window=N`. Every run used
  acton-ai's 8192-token default before, so a longer task lost its tool output
  whatever the model. With `--ak api_base=...` it sets none, and acton-ai
  asks that server what the model is loaded with.
- The context window is sized to the model without any setting. It was 8192
  tokens for every model, so `chat`, `run-job` and `eval` dropped tool output
  after a few rounds whatever the model could hold. Models served by their
  own vendor are sized from a built-in table. Any other model is sized by
  asking its server once at launch: Ollama, llama.cpp, LM Studio, vLLM,
  OpenRouter and Anthropic's Models API all report it. A local server's
  configured context is used, not the model's trained size. A model nothing
  is known about keeps 8192 tokens and logs a warning.
  `context_window_tokens`, `[context] max_tokens` and
  `ActonAIBuilder::context_window` still win over all of it. When a
  server takes more than two seconds to answer, as Ollama does while it
  loads a model, the log says what the launch is waiting for.
- A runtime warns at launch when a provider's context window leaves under
  8,000 tokens for the prompt (`memory::WORKABLE_PROMPT_TOKENS`). The
  warning gives the size, says where it came from and names what to raise:
  how the server comes to load the model with more when the server reported
  the size, such as `--ctx-size` for llama.cpp, and `context_window_tokens`
  when the size was assumed. `ActonAI::small_window_notice` returns the same text, and
  `memory::small_window_notice` builds it.
- `LLMRequest` and `acton_llm::ClientRequest` have a `max_tokens` field, the
  most a reply may take when that is less than the provider's own limit. The
  built-in clients send the smaller of the two.
  `ClientRequest::reply_limit` works it out for a custom client.
- Each provider has its own context window. `ActonAI::context_window_for`
  and `ActonAI::context_window_source` report its size and where the size
  came from. A request that fails over to a provider with a smaller window is
  trimmed to fit that one.
- `LLMClient::model_limits` lets a custom client report how much its model
  takes, and `acton_llm::catalog_limits` looks a hosted model up in the
  built-in table.
- A tool can return images to the model. Build the result with
  `tools::ToolOutput`. Images in an MCP tool's result reach the model as
  images; they were sent as base64 text. Both built-in clients and custom
  clients receive them.
- `LLMErrorKind::ClientPanicked` and `LLMError::client_panicked` for a model
  client that panics mid-request. A budget counts the cost of such a request
  as unknown. It was reported as a 500 API error and counted as free.
- [`acton-ai-testkit`](crates/acton-ai-testkit) tests an agent without a live
  model. A local server answers with the rounds you script, including tool
  calls, token usage, rate limits and broken streams, and records every
  request the agent sent. See the
  [testing guide](https://govcraft.github.io/acton-ai/docs/testing).
- The [crash recovery example](examples/crash_recovery.rs) kills an agent
  mid-task, restarts it and checks the result: no finished tool call ran
  twice, the audit trail verifies, the spending cap counts what was spent
  before the kill, and spending never passes the cap. It runs without a model.
- A budget can keep its spending in a file, so the cap survives a restart:
  `Budget::usd(5.00).ledger("spend.db")`, or `ledger = "spend.db"` under
  `[budget]`. Each request is posted to a double-entry ledger built on
  [beankeeper](https://crates.io/crates/beankeeper) and written to the file
  before the next request is checked against it on restart. The cap covers
  everything in the file and does not reset on its own. Without `ledger`,
  nothing changes. See `acton_inference_accounting::SpendLedger` for the
  ledger alone.
- A budget with a ledger refuses a request before it could cross the cap.
  Before a request is sent, an estimate of the most it can cost is set aside:
  its estimated input plus the provider's whole `max_tokens` of output. A
  request whose estimate does not fit under a cap is refused, not queued,
  with the new `BudgetWouldBeExceeded` error, for which `is_budget_exceeded()`
  is also true. Summaries requested by compaction are covered too. The real
  cost replaces the hold when the request finishes cleanly. A request that
  was sent and cancelled, cut off, or answered without usage is charged the
  whole hold, because what it cost is not known. A request the provider
  refused, or that could not connect at all, gives its hold back. A hold
  left by a process that died is counted in full on restart. Set `max_tokens` to what you expect to need: a large
  limit makes every estimate large. The estimate is not a guarantee: a
  request can cost more than was set aside, and is then charged what it cost.
- A ledger file belongs to one process at a time. A second runtime that names
  a file in use fails to launch.
- Providers broadcast `RoundSettled` when a request is over, saying whether it
  was served, not served, or sent with an unknown outcome.
- `acton-ai init` writes a starter `acton-ai.toml` for Anthropic, OpenAI or
  Ollama. With `ANTHROPIC_API_KEY` set, the CLI also runs with no config file.
- The CLI adds the project's `AGENTS.md` files to the system prompt of every
  chat and job. Set `agents_md = false` under `[cli]` to leave them out.
- `--workspace DIR` chooses the directory the CLI's file and shell tools work
  in. `ActonAIBuilder::workspace` does the same for a runtime, and
  `ActonAI::workspace` reports it.
- `--approval ask|auto|deny`, or `approval` under `[cli]`, decides what happens
  when the model asks for a tool that can change something.
- `acton_llm::ResponsesClient` sends requests to OpenAI's Responses API on
  the ChatGPT plan of a person who signed in with ChatGPT, which is OpenAI's
  documented route for open-source apps that run on the person's own
  machine. A paid or remotely hosted product is not covered by that route.
  The client takes its access token for each request from an `AccessTokens`
  source and asks for a replacement when a token is refused. It refuses, by
  name, the sampling settings the route does not accept. New
  `ProviderType::ChatGptPlan`, `ProviderConfig::chatgpt_plan` and the error
  kinds `PlanLimitReached`, `PlanNotEligible` and `SignInRequired`. Signing
  in from the CLI is not part of this change.
- `Message::reasoning_state` leaves room for reasoning a provider wants
  handed back between the rounds of a turn. Nothing fills it in yet.
- `acton-ai login chatgpt` signs in with ChatGPT, so that a provider with
  `type = "chatgpt"` sends its requests on your ChatGPT plan and needs no API
  key. It opens your browser at OpenAI's sign-in page, waits for you to finish
  there, and lists the models on your plan. `logout chatgpt` ends the session
  at OpenAI for every account that signed in and removes them from the
  machine. The sign-in is kept in the user
  configuration folder (`~/.config/acton-ai/chatgpt` on Linux) in files only
  you can read, and never in a config file, a log, a record or a receipt.
  This is OpenAI's Sign in with ChatGPT for open-source apps that run on your
  own machine; a paid or remotely hosted product built on acton-ai is not
  covered by it. No other command opens a browser: a run that needs the
  sign-in and finds none stops with the new exit code 10, `sign_in_required`.
  See [Use your ChatGPT plan](docs/reference/providers.md#use-your-chatgpt-plan).
- The `chatgpt` module is the same sign-in for an application built on the
  library. `ChatGptApp::new(name, credential_folder)` names the app and where
  it keeps its sign-in, `ActonAIBuilder::chatgpt` registers it, and
  `ActonAI::chatgpt()` gives the service: `status`, `begin_sign_in` (returns
  the address to open, so no terminal is needed), `sign_out` and `models`.
  Nobody has to be signed in at launch. An app signs in as itself and keeps
  its own credentials. A ChatGPT token is sent to OpenAI's API only: a
  `base_url` on such a provider is refused at launch, since a configuration
  file in a cloned repository could otherwise send the token elsewhere.
- A ChatGPT plan that has run out and a sign-in that has ended do not count
  against a provider's circuit breaker. `LLMError::is_account_state` tells
  them apart from a provider that is failing. A refusal the model streams
  on a ChatGPT plan is shown as its answer.
- `[sandbox] enabled = false` turns the process sandbox off.
- `run-job --record PATH`, or `record` under `[cli]`, writes a complete record
  of each run as JSON: every request and reply, every tool call and whether
  it was approved, tokens, cost, timing, and the configuration in force. A
  run that starts and then fails leaves a record too. Only the file's owner
  can read it.
- `ActonAI::record_run` and `PromptBuilder::record` write the same record
  for a library caller. The recorder is an actor that owns the record. See
  the new `acton_ai::record` module.
- `run-job --trajectory FILE` writes the run as an ATIF 1.8 trajectory, the
  format Harbor reads, and `RunRecord::to_atif` does the same for a library
  caller. `RunJobArgs::trajectory` is the new field behind the flag.
- [`integrations/harbor`](integrations/harbor) runs acton-ai as an agent in
  Harbor: `harbor run --agent acton_ai_harbor:ActonAI`.
- `run-job` writes its record and trajectory while the run goes, after every
  request, reply and tool call. A run that is killed, by a task timeout for
  instance, leaves both files as they stood, with `meta.status` set to
  `running`. `RunRecorder::watch` gives a library caller the same: the actor
  it names is sent a `RecordChanged` after every change.
- `BashTool::without_env` keeps named environment variables out of the
  commands the tool runs.
- A filesystem tool that is confined to a directory reads a relative path as
  relative to that directory.
- `acton_ai::clock` makes time an input. A `TimeSource` is the wall clock or
  a driven timeline that moves only when told to. A `ClockActor` numbers each
  tick, stamps it, appends it to an optional JSONL journal and then broadcasts
  `Ticked`. The builder adds `time_source`, `tick_journal` and `on_tick`. The
  runtime adds `now`, `time_source`, `tick` and `replay_journal`.
- `acton-ai serve` stays resident and runs one heartbeat pass per tick,
  against the tick's time. `acton-ai tick` asks it for one over the
  introspection socket. A tick carries no timestamp, so a socket client
  cannot set the process's time. Heartbeat reports name the `tick` that
  started them.
- A tick journal has one writer. A second process given a journal that is
  in use refuses to start. A line left unfinished by a crash is removed when
  the journal is next opened.
- One agent can call another as a tool. A `Delegate` offers an `Agent` to a
  model, which calls it with a task; the agent runs the task as a turn of its
  own and its answer is the tool's result. Give one to an agent with
  `AgentConfig::with_delegate`, or to a prompt or conversation with
  `with_delegate`. The tool policy, the approval hook, the budget and the
  audit trail cover the agent's work. A per-turn cap counts the caller and
  every agent below it together, agents working side by side included. Each
  delegate has a time limit and a depth limit.
- Audit entries and run records name the agent whose turn they belong to and
  the turn that delegated it, in `agent` and `delegated_by`. Both are left
  out when empty, so existing trails still verify.
- `AddDelegate` gives a running agent another agent to call, for agents that
  call each other.
- Messages can carry images. `PromptBuilder::image` attaches one to a prompt,
  and `ActonAI::prompt` and `Conversation::send` accept a `Content` of text
  and images in any order. Build an `Image` from a file, bytes, base64 or a
  URL. The Anthropic and OpenAI-compatible clients send them.
- `chat --image PATH` and `run-job --image PATH` send image files with the
  message. Both can be repeated.
- `ActonAIBuilder::provider_client` registers your own `LLMClient` as a
  provider, with `ProviderConfig::custom` for its settings. Rate limits,
  retries, the circuit breaker, failover, cancellation, usage and the run
  record apply to it as they do to the built-in clients.
  `LLMProvider::spawn_with_client` does the same for one provider actor. See
  the new Custom Model Clients guide and `examples/custom_client.rs`.
- Sessions, checkpoints and run records keep a message's images. A turn's
  checkpoint fingerprint covers them.
- The context window counts each image as 1,600 tokens. Set another figure
  with `with_image_tokens` on `CharRatioEstimator` or `TiktokenEstimator`.
- `acton-llm` has a `client` feature that provides `LLMClient` without the
  HTTP clients, and re-exports `async_trait`.
- New public items in the CLI's Rust API: `cli::approval`, `cli::trust`,
  `config::ApprovalMode`, `CliFileConfig::{approval, agents_md, record}`,
  `SandboxFileConfig::enabled` with `is_enabled`,
  `chat_ui::RunOptions::approvals`, `RunJobArgs::record`, and
  `CliRuntime::{approvals, effective_config, system_prompt, context_sources}`.
- Each round in a run record has a `sampling` field with the settings the
  request was sent with.
- `ActonAIErrorKind::ToolRoundsExceeded`, with
  `ActonAIError::tool_rounds_exceeded` and `is_tool_rounds_exceeded`, for a
  turn that used all its tool rounds.
- Releases include static Linux binaries for x86-64 and arm64, in the archives
  named `x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl`. They run
  on any distribution, Alpine and empty container images included. The
  `-gnu` binaries are still built, and need glibc 2.39 or newer. The Harbor
  adapter installs the static ones.
- `acton_inference_accounting::pricing::Usd`, also at
  `acton_ai::accounting::pricing::Usd`, displays an amount of micro-USD as
  dollars. Amounts from $0.0001 up show four places and smaller ones show
  six, so only zero is shown as `$0.0000`.
- A turn that repeats itself is stopped before it uses up its rounds. A round
  counts as a repeat when it makes tool calls the turn made a few rounds ago
  and every result is the same as it was then. On the second repeat in a row
  the model is told, in the result of the call, that nothing is changing, and
  on the sixth the turn ends with the new `ActonAIErrorKind::NoProgress`. A
  round with a new call or a new result sets the count back to zero, so
  checking on a build whose output moves, running the tests again after an
  edit and reading a file again after it changed are never repeats. In live
  benchmark runs a model made one refused edit 51 times, and wrote one file
  about 90 times, until the run reached a limit. Set the limit with
  `PromptBuilder::max_repeated_rounds`, `ActonAIBuilder::max_repeated_rounds`
  or `max_repeated_rounds` under `[defaults]`; 0 turns the check off.
  `TurnLifecycle::RoundsRepeating` is published each time the model is told.
- `update_plan` says so when a call changes nothing. A model that sends the
  plan the turn already holds gets `status: "unchanged"` and a `message` that
  names the step to do next, the one in progress or else the first pending
  one, instead of `"recorded"` again. A plan with a new step, status or note
  is recorded as before. `Plan::next_open()` returns that step.
- `edit_file` answers an edit it cannot make with what the file holds. When
  `old_string` is not in the file, the error quotes the lines that differ
  from it only in whitespace, or says that it spells a line break as a
  backslash and a letter, or says that `new_string` is already there, or
  quotes the closest text, each with line numbers. Inside a long line, such
  as a paragraph kept on one line, it quotes the part that is close. When
  `old_string` and
  `new_string` are the same, it says that nothing would change and whether
  the file already has that text. When `old_string` is found more than once,
  it names the lines. A `replace_all` that changed whole words in some places
  and parts of longer words in others still makes the edit, and adds a
  `warning` to its result naming those words. In live benchmark runs a model
  sent one edit whose text was not in the file six times, and one whose old
  and new text were the same seven times.
- The CLI exits with the new code 9, `no_progress`, when a run is stopped for
  repeating itself, in `chat`, `run-job` and `eval`. It is apart from code 6
  so a script can tell a run that was lost from one that was still working
  at its round limit.
- Chats remember facts about a project. The model saves one sentence worth
  knowing next time with the new `memory_save` tool, and every later chat in
  that project is told the saved facts after the system prompt and the
  `AGENTS.md` files, under a heading that says they are notes and not
  instructions. `memory_search`, `memory_update` and `memory_forget` look
  one up, correct it and remove it. The facts take at most a twentieth of
  the context window, between 200 and 2,000 tokens, and when they don't all
  fit the newest are kept. Facts live in the sessions database, belong to
  one project, and each records the session and turn it came from. Saving,
  correcting and forgetting wait for approval like `write_file`: an
  interactive chat shows the fact and asks, and a one-shot chat refuses
  unless `--approval auto` or `[tool_policy]` allows it. `chat --no-memory`
  and `memory = false` under `[cli]` turn memory off. Memory adds about 500
  tokens to every request of a chat before anything is saved, about 460 of
  them the four tool definitions, so a chat whose model has a context
  window under 8,000 tokens leaves memory out and says so. A fact is plain
  text of at most 400 characters: one with a control character or a
  text-direction mark is refused, and `acton-ai memory` replaces any such
  character in what it prints.
- `acton-ai memory` shows and controls what is saved: `list`, `add`, `edit`,
  `forget`, `log` and `export`. `log` lists every save, change and forget
  with its earlier wording, by the model or by you, so nothing the model
  does to its memory is lost. `forget ID --erase` also removes a fact's text
  from that history and overwrites the space it took in the database file.
- `run-job --memory` and `eval --memory` tell a job the project's facts,
  read-only. Without the flag a job is told none, so a run does not change
  with what a chat saved. The run record names the facts it was given, and
  a hash of their text, under `meta.settings.memory`.
- Library: `memory::facts` holds the rules and database functions for
  facts, `MemoryStore` answers `SaveFact`, `UpdateFact`, `ForgetFact`,
  `EraseFactHistory`, `ListFacts`, `ListFactEvents` and `ListFactProjects`,
  and `MemoryTools` adds the four tools to a `ConversationBuilder`. A new
  `MemoryChangeId` (`memchg_`) names a row of the history.
- The sessions database moves to schema version 7: seven more columns
  on `memories` and a new `memory_changes` table. Earlier versions read an
  upgraded database as before.
- An application that draws its own screen can take what a launch has to
  say in place of the log's warnings. `ActonAIBuilder::launch_reporter`
  hands it a `LaunchEvent::Waiting` when a provider's server has been waited
  on for two seconds, usually because it is loading the model, and a
  `LaunchEvent::Notice` for each thing to know about the context window that
  was settled. Each carries a plain sentence. `ActonAI::launch_notices`
  returns the notices again later. With a reporter set, the log keeps the
  same words at debug level; without one nothing changes.
  `ActonAIBuilder::model_wait` sets how long a launch waits for a server to
  describe its model, 75 seconds by default. `acton_ai::llm` now exports
  `OllamaClient` and `WindowSettlement`, which a client of your own needs to
  settle a window.
- `TurnEnded::partial` holds the text a turn had streamed when it ended in
  an error, such as a cancel. The conversation's history is left as it was.
- `ActonAIBuilder::with_safe_defaults(config, SafeDefaults::new(workspace))`
  applies a configuration, confines the tools to a workspace, turns on the
  default sandbox when the file has no `[sandbox]`, asks before a call that
  can change something unless `[tool_policy]` has an `allow` list, and adds
  the built-in tools. The command line launches through the same call.
  With no hook from `SafeDefaults::ask`, such calls are refused. Who is
  asked is settled at launch from the tool policy in force, and
  `ActonAI::approval_in_force` reports it.
  `safe_defaults::default_sandbox` is that sandbox.
- `acton_ai::approval` has what an application needs to ask a person about
  a tool call: `needs_approval(tool)`, `question_parts(&invocation)` (every
  argument by name, and the change of a file edit or write line by line,
  with the model's text made safe to show and long values cut at both
  ends), `make_safe(text)`, and the sentences the model is told when a call
  does not run, in `approval::refusal`. The command line's own questions
  are drawn from these.
- `web_search`, a built-in tool that searches the web and returns titles,
  addresses and short excerpts. A model with only `web_fetch` could not find
  anything it had no address for: in a live chat it fetched a search
  engine's page, got back a page drawn by JavaScript, and decided the story
  it was asked about did not exist. The model's queries are sent to a
  search service: Brave or Tavily when `BRAVE_API_KEY` or `TAVILY_API_KEY`
  is set, the service `[web_search]` or `ActonAIBuilder::web_search` names,
  which can be a SearXNG server of your own, and otherwise DuckDuckGo's
  plain results page. That page refuses programs after a few searches. A
  refusal is not worked around: the model is told to stop searching and to
  tell you how to set up a service. In the CLI a search runs without asking
  for approval. A job is offered the tool only when its `tools` name it.
  See [Web search](docs/reference/cli.md#web-search).
  The search key is kept from shell commands the model runs and from run
  records, and a search that carries it does not follow a redirect.
- A turn of the interactive chat can become a test. `acton-ai case` takes a
  chat turn's record and writes a case that holds what was said before the
  turn as `history`, with credentials replaced as in the input. `acton-ai
  eval chat --dataset FILE` runs such cases with the chat's system prompt
  and every tool; a job named `chat` in the configuration runs instead when
  there is one. A dataset line may carry `history` for any job. See
  [A turn of a chat as a case](docs/reference/cli.md#a-turn-of-a-chat-as-a-case).
- A session remembers the reasoning effort and temperature changed in it.
  `/settings temperature 0.2` without `--save` is kept with the session, so
  a chat that reopens the session runs with it again, and sessions open side
  by side each keep their own. `/settings` lists such a value as "this
  session". The order is: a flag, what the session remembers, the
  configuration file, the default. `default` drops the session's value and
  goes back to the file's. `run-job` and `eval` never use what a session
  remembers, and an approval mode is never remembered: it ends with its
  chat. The session database is at schema version 9, which adds the
  nullable `sessions.settings` column. In the library the store takes
  `LoadSessionSettings` and `SaveSessionSettings`: the text is the caller's
  own, and the store keeps it without reading it.
- The agent cannot read your ChatGPT sign-in. A run that uses a ChatGPT
  plan does not start when the folder the sign-in is kept in lies inside
  the workspace, or, with no workspace, inside the working directory or the
  temporary folder, since the file tools and the sandboxed shell read there.
  In practice: run `acton-ai` in a project's folder, not in your home
  folder. A run record never holds the sign-in's tokens either: they are
  removed like an API key, including a token renewed during the run. With
  the sandbox off, or on a system that has none, a shell command the agent
  runs can read any file you can; approvals are what stand between it and
  the sign-in there. `ChatGpt::tokens_to_scrub` gives an app the same list
  for what it writes down.
- `SignIn::canceller()` gives a handle that cancels a sign-in from another
  task while `finished()` waits, as a Cancel button does. `finished()` then
  returns `ChatGptErrorKind::Cancelled`, which `SignIn::cancel` now reports
  too, in place of `TimedOut`.
- `ActonAIBuilder::chatgpt_service` takes a sign-in service that is already
  running, for an app that keeps one sign-in while it stops and starts
  runtimes. `ChatGpt::credential_dir` names the folder it keeps.
- `acton-ai-testkit` has a `chatgpt` feature: `chatgpt::StandIn` is a local
  stand-in for OpenAI's sign-in service and plan API, so an app's sign-in
  can be tested without an account.
- A one-shot `chat -m` keeps a record of its turn, as the interactive chat
  does: same file, same directory, same size limit, and `record_chat =
  false` turns it off. A turn that fails is recorded too. In the chat,
  `/receipt` before any turn of the sitting shows the conversation's last
  recorded turn, so what a one-line question did can be read afterwards,
  and `acton-ai case` takes the record.
- `/model` in a chat lists the providers in your configuration with the
  model each serves, and `/model NAME` moves the chat to one from your next
  message, with the conversation so far. The session remembers the move:
  it reopens on that provider and says so, and two sessions open side by
  side can run on different models. Before a move the chat says when the
  conversation would leave this machine and your own network, when the new
  model's window is smaller, and when a reasoning effort is not sent to the
  new provider, and then waits for the provider's name to be typed.
  A session whose provider was taken out of the configuration is not sent
  to a hosted default when it had stayed on this machine: the chat stops
  and asks for a provider.
  `--provider` still wins for one run, and `--save` makes the provider the
  default for new chats. In the library, `Conversation::set_provider` sends
  a conversation's later turns to another of the runtime's providers.
- `/case` in the interactive chat keeps the last turn as a test case. The
  model proposes the check and a name in a request of its own, made by an
  actor that does nothing else: no tools, no part in the conversation, and
  counted toward spend. The chat shows the proposal, whether the turn's own
  answer passes it, and what the request used. `/case keep` adds the case to
  `cases.jsonl` in the workspace, and `/case {"contains": "…"}` keeps the
  turn with checks you write. `suggestions = false` under `[cli]` turns the
  proposals off. See [Keep a turn as a test](docs/reference/cli.md#keep-a-turn-as-a-test).
- `ActonAIBuilder::keep_tools_out_of(folder)` keeps every built-in tool out
  of a folder wherever it lies. `ActonAIBuilder::shell_asked_each_time` is a
  host's word that a person is asked about every shell command, and
  `ActonAI::shell_needs_asking` says whether the launch relies on it.
  `LaunchEvent::Safeguard` says at launch what protects such a folder and
  what it costs. `PathValidator::with_kept_out`, `ProcessSandboxConfig`'s
  `kept_out_paths` and `builtins::confined_executor` are the parts.
- `ACTON_AI_CHATGPT_DIR` names another folder for the CLI's ChatGPT sign-in.
- `acton_ai_testkit::chatgpt::Hold` holds the stand-in's code exchange until
  a test lets it go.
- An interactive chat gives the model a read-only tool, `acton_settings`, that tells it the configuration file the chat runs on and each setting with its value and where it came from. Asked "where is the config file for this session?", the model answers from that instead of searching the workspace, where another `acton-ai.toml` may not be the one in use. The tool asks no approval, is never told a key, and names the `/settings` and `/model` commands for a change.
- `/context` in the interactive chat shows what the last request carried and
  leads with what the model no longer has: messages a summary replaced,
  messages left out for lack of room, command output cut at the size limit,
  and the tool results of earlier turns, which a conversation does not carry
  forward. `/context summary` prints the summary the model reads in place of
  older messages. See [What the model no longer has](docs/reference/cli.md#what-the-model-no-longer-has).
- A run record says what was taken from a turn's history. Each entry of
  `rounds` has an optional `context`: the estimated size of the history and
  its room before the request, and what a summary replaced or what was left
  out to make it fit. `RoundRecord` gains the public field `context`.
- `ActonAI::providers()` and `ActonAI::provider_info(name)` list a runtime's providers for a front end that lets a person pick one: each provider's name and model, whether it is the default, whether a conversation sent to it stays on this machine, goes to another on a private network or leaves for a hosted service (`ProviderLocation`), the size of its context window, and the reasoning efforts a request to it can carry. No key or address is in the list.
- A turn that reports to an actor now also sends it `ToolStarted` and
  `ToolEnded` around each tool call, with the turn's id, in one order with
  its `StreamToken`s and its `TurnEnded`. The words the model said before
  a call arrive before the call is announced. The `TurnLifecycle`
  broadcasts are unchanged, but they travel another way and keep no order
  with the tokens.
- **A note per turn, a light session list and a schema check in the session store.** `SessionTurn.note` saves a front end's own text with a turn, in the turn's transaction, and `LoadTurnNotes` reads a session's notes back in order. `ListSessionSummaries` lists every session with its times, message count and the opening of its first message without loading any history. `schema_state` says whether a database is absent, current, behind or ahead of this build without changing it; one that is busy or cannot be read is an error.
- **A title on a session, and a new chat in a project.** `SetSessionTitle` sets or clears what the person calls a session, without counting as a use of it; `SessionInfo` and `SessionSummary` carry the title. `CreateSession` takes an optional `project`, for another chat in a project that already has one.
- `/again N` in the interactive chat runs the last turn N more times beside
  the chat, three unless you say, and reports each run and a pass rate against
  the check `/case` proposed or you wrote. Each run has a runtime of its own
  on a private copy of the files: a separate clone of the workspace's
  repository with your uncommitted changes, no remote, removed when the run
  ends. No MCP server or skill is started for a run, and it writes to no
  session or project memory. Commands and file tools run unasked only where
  a test write shows the sandbox keeps them out of your real files, and
  `web_fetch` only where `[tool_policy]` allows it. The runs are counted on the chat's budget. A
  model with a price is described first and starts with `/again go`. See
  [Run a turn again](docs/reference/cli.md#run-a-turn-again).
- `ActonAIBuilder::spend_on(&other)` counts a runtime's requests on another
  runtime's books, so one budget holds across both.
- `acton-ai-testkit`: the ChatGPT stand-in can hold a refresh until a test lets it go (`Service::refresh_hold`), so a test can act while a renewal is at the service without waiting on a clock.
- When a web search is refused for want of setup (DuckDuckGo taking it for a robot's, a search service refusing its key, a SearXNG server without `json`), the chat says under the call what happened and how to fix it, instead of leaving that to the model. `web_search::setup_hint` gives the same words to other front ends.
- `web_search`: a `domains` argument limits a search to up to five sites,
  so a model can ask a project's own site for its latest version.
- `web_search` with Tavily: the first two results whose page could be read
  carry up to 4,000 characters of that page's text as `page`, with
  `page_read` saying `whole` or `part`. In three live trials a small model
  answered from excerpts and opened no page. The text comes from the
  service, so the tool fetches nothing itself. Tavily's documentation
  states no extra charge for it; that is unconfirmed.
- `web_fetch`: a `start` argument and `total_chars`, `read`, `next_start`
  and `rest` in the result, to read a long page in pieces, and a
  `content_notice` that the body is a page's text and not instructions.
- Every runtime starts a configuration keeper, an actor that holds what the configuration said and the file it was read from. `ActonAI::settings()` asks it, and an actor inside the system sends it `config::ReadSettings`: the answer lists every key the configuration set, with a revision number and the file's path. Credentials are listed as `[redacted]`. `ActonAIBuilder::config_file(path)` names the file for a program that loads it itself. This is the first part of changing settings while a runtime runs.
- `tools::sources` lists the web pages a turn drew on, each once, as read,
  read in part, failed to open or excerpt only, from the turn's
  `web_search` and `web_fetch` calls. A front end can show it under an
  answer, so what was really read does not rest on the model's word.
  `tools::sources_recorded` gives the same list from a run record.
- A budget can cap a provider in tokens: `[budget.provider_tokens]` in the config file, `Budget::provider_tokens` and `Budget::for_provider_tokens` in Rust. This is the cap for a provider with no price, such as a ChatGPT plan. It counts input, cached input and output from the usage the provider reports, warns at `warn_at_percent`, and refuses the next request with `ActonAIErrorKind::TokenCapReached` once it is reached. With a ledger file the count survives a restart and a request's worst case is set aside before it is sent (`TokenCapWouldBeExceeded`). `usage().budget` reports the standing under `provider_tokens`, and `on_budget_event` receives `BudgetEvent::TokenThresholdCrossed` and `BudgetEvent::TokensExceeded`.
- `acton-ai login chatgpt` sets the plan up for use. At a terminal it asks which model on the plan to use and adds the provider to the config file, and asks whether to use it when no provider is named if others are configured. `--model <MODEL>` and `--make-default` do the same without a question, `--no-setup` signs in only, and `--json` reports what was written under `provider`. The file gets a type and a model, never a token. Where the config has a dollar budget, which cannot cover a plan, the provider is added only together with a token cap: asked for at a terminal, or given with `--token-cap <TOKENS>`; otherwise the file is left alone and the lines to add are printed.
- A runtime's settings can be changed while it runs. `ActonAI::change_settings` and the `config::ChangeSettings` message ask the configuration keeper, which checks the change, writes it to the configuration file when it is to be saved (keeping comments and layout), applies it and broadcasts `config::ConfigChanged`. Changes are made one at a time, and a failed write changes nothing. A change says who asks: the model and the program are refused every key that holds the model back or decides where a conversation is sent, set or taken out, and no caller may send a credential. Whether a running program acts on a change depends on the actor that uses the value: in a chat, the approval mode, temperature, reasoning effort and provider change at once; every other setting is held and announced only, in force from the next start when saved.
- `memory::backup_database(&config, &to)` copies a session database as it
  is, for an application that wants the file from before an upgrade. It
  does not upgrade the source, includes what is still in the journal,
  makes the copy readable by its owner only, and refuses to write over a
  file that is there.
- `project::Project` is public: `Project::containing(&folder)` finds the
  checkout a folder is part of, the way `acton-ai chat` does, and gives
  the key and session name a project's chat is opened with.
- `ConversationBuilder::keep_tool_rounds(true)` keeps each turn's tool calls and their results in the conversation's history, so a later turn is sent what an earlier one read or ran. It is off unless asked for. A turn that fails or is cancelled keeps the tool work it had done; a call that had started and has no result is kept with `stopped before it finished; it may have partly run`.
- `ToolCallId`, an mti ID (`call_…`). A conversation that keeps tool work names each call with one in place of the provider's id.
- A chat on a ChatGPT plan says so. A line says it when the chat starts, the row under the box reads `ChatGPT plan` with the tokens used, against the provider's token cap when it has one, and `/receipt` names the plan where a cost would be instead of reporting a missing price.
- `ProviderInfo::uses_chatgpt_plan` and `ActonAI::uses_chatgpt_plan` say which providers are a person's ChatGPT plan, so a front end can show tokens for them and not dollars.
- `web_search` answers carry `today`, and each result says how long ago it was published as `age`. A result with no date says `published: "unknown"`.
- `web_search` takes `newest`. With it, with `recency`, or when the query asks for the latest of something, dated results come newest first among those within 60% of the best relevance score.
- `Conversation::keeps_tool_rounds()` and `memory::changed_nothing`.
- Constructors for the types above that an application builds:
  `Message::new` with `with_tool_calls`, `with_tool_call_id` and
  `with_reasoning_state`; `LLMRequestBuilder::own_call_ids`;
  `InitLLMProvider::new` and `with_client`; `CreateSession::named` with
  `with_system_prompt`, `with_metadata` and `in_project`;
  `SessionTurn::new` with `with_compactions` and `with_note`;
  `ToolInvocation::new`, `LLMStreamEnd::new` and
  `LLMStreamToolResult::new`.
- The interactive chat lists the web pages a turn drew on under its answer,
  above the line on what the turn took: each page that was read, read in
  part or failed to open, and a count of search results seen only as
  excerpts. `/receipt` shows the same list from the turn's record. See
  [Where an answer came from](docs/reference/cli.md#where-an-answer-came-from).
- The configuration keeper holds a person's change that loosens safety until a word is typed. `ChangeSettings` from `Caller::Person` is answered with `SettingsOutcome::Held { ticket, word, means }` when it takes away something that holds the model back or sends a conversation, a key or the start of a program somewhere new; `ConfirmChange` (or `ActonAI::confirm_change`) makes it and `WithdrawChange` drops it. A saved change is judged against the file as well as against what the runtime holds, and a word counts only while both are what they were when the change was judged.
- `latest_release`, a built-in tool that reads a project's latest release from GitHub's public API: version tag, date, age and notes. It asks only `api.github.com`, sends no key, and runs without approval. `[web_search] latest_release = false` turns it off, and so does a tool policy that denies `web_fetch`. A job gets it only when its `tools` name it.
- A `web_search` for a version or release names `latest_release` in its notice when the tool is offered.
- `tools::sources` counts a release read with `latest_release`.
- `memory::ToolWorkGivenUp`: how many results of earlier turns a request's fit replaced and how many tool rounds it dropped whole, for front ends that show what a request left out.
- `ActonAIBuilder::spend_carried(carried)` starts a runtime's caps from
  what earlier runtimes used, without a ledger file.
  `UsageSnapshot::to_carry()` gives the count to hand on, and
  `UsageSnapshot.carried` shows what a runtime was started with. With a
  ledger file or `spend_on` it is left out, so nothing is counted twice.
- `/login` and `/logout` in the chat. `/login` signs you in with ChatGPT without leaving the chat: it opens the browser, shows the address on a row of its own so that it can be copied whole, and waits; Esc gives the sign-in up. The same chat answers once you are signed in. `/logout` ends the session at OpenAI and removes it from the machine. `ACTON_AI_NO_BROWSER=1` keeps the chat from opening a browser.
- `ActonAI::list_settings()` and the `ListSettings` message answer with the settings a settings screen lists: each with a name, the value in force as a `toml::Value` that `SettingChange::set` takes, where it came from, the values it takes, whether a change counts at once, what the next start will have when that differs, and the provider it belongs to. Every configured provider has its own entries, and no credential is in the list. The command line's `/settings` reads the same list.
- `ActonAI::settings_file_differences()` and the `CompareWithFile` message name the keys the configuration file gives another value than the one in force, for a front end that wants to say the file was changed from outside.
- `/settings token-cap` and `acton-ai settings set token-cap` change the cap in tokens on a provider, `[budget.provider_tokens]`. Raising it or taking it away asks for the word, and taking it away is refused while a spend cap in dollars needs it.
- `latest_release` reads a repository's tags when GitHub has no release for it, as for python/cpython, and gives the highest stable version, said to be a tag. Where the tags name several things, it lists the highest of each and picks none.
- `HowRead::NoAnswer` for a release lookup that found nothing.
- First run offers your ChatGPT plan. With no config file and no API key, `acton-ai chat` lists "ChatGPT" among the providers: choosing it signs you in with your Plus or Pro plan, asks which of your plan's models to use, writes the provider to `~/.config/acton-ai/config.toml` and starts the chat.
- A model on a ChatGPT plan gets its reasoning back with a tool's result for the rest of the turn, as OpenAI's guides ask. The reasoning comes in a form only OpenAI's API reads, goes back to that provider and no other, and is written to no run record, session or saved progress.
- `LLMClientResponse::reasoning_state` and `with_reasoning_state`, `LLMStreamEvent::ReasoningState` and `LLMStreamEnd::reasoning_state`: a client of your own can have reasoning handed back the same way. `ReasoningState` is exported beside `Message`.
- `ActonAI::shutdown_with_usage(limit)` stops a runtime once its work is
  settled and returns what it used. It takes no new prompt, waits up to the
  limit until every turn has stopped and no provider has a request queued
  or with its server, streamed or not, then reads the books and stops as
  `shutdown()` does. `FinalUsage.settled` says whether it got there before
  the limit. For handing a spend count on with `spend_carried`.
- `/settings` and `acton-ai settings` list four more settings and can
  change them: `records` (`cli.record_chat_max_mb`), `suggestions`
  (`cli.suggestions`), `date` (`defaults.date_in_prompt`) and `releases`
  (`web_search.latest_release`). Each counts from the next chat. They are
  in the library's settings list too, so a desktop's settings screen gets
  them.
- `/settings` lists whether someone is signed in with ChatGPT, in a chat with a provider on a ChatGPT plan. The row follows `/login` and `/logout` and does not name the account.
- A cap changed with `change_settings()` counts while the runtime runs, when the runtime started with caps from its configuration's `[budget]` section: the cost accountant replaces the spend cap, the per-provider caps in dollars and in tokens, the warning level and `allow_unpriced`. What was spent stays counted, so a cap lowered below it refuses the next request. `ActonAI::caps_follow_configuration()` says whether this runtime does, and `list_settings()` lists the caps as `AtOnce` there. In a chat, a saved `/settings cap` or `/settings token-cap` is in force from the next request.
- In an interactive chat the model can ask you to change one of its own settings: reasoning effort, temperature, or a move to another configured provider on your machine or your own network. The chat shows the proposal with the model's reason and waits for your key: for this chat, saved as the default, or no. You are asked every time, whatever the approval mode. Every other setting stays yours alone, and the model is told the `/settings` or `/model` command to pass on.
- `ToolExecutorTrait::waits_for_person(args)` and the same on `ToolExecutorFn`: a call that answers `true` is not held to the turn's time limit for tools, because it waits for a person and not for an operation.
- A running runtime's context windows, summaries policy and round limits follow its configuration. A change made through the runtime to a provider's `context_window_tokens`, to the `[context]` section's window and summaries keys, or to `max_tool_rounds` and `max_repeated_rounds` under `[defaults]` counts for every turn that starts afterwards, and the new events `LimitsChanged` and `WindowKept` say what moved. A turn in flight keeps the limits it started with, with one exception: on a provider whose server takes the window on each request, as Ollama's does, the later rounds of a turn in flight name the new size, so a window made smaller during a turn can have those rounds cut by the server. What code fixed on the builder does not follow: `ActonAI::windows_follow_configuration()`, `summaries_follow_configuration()` and `round_limits_follow_configuration()` say which it is, and the settings list marks these entries `AtOnce` where they follow. In the chat, `/settings context`, `summaries` and `rounds` count from your next message.
- `acton_ai::config::tool::SettingsTool`: a tool any front end can give its model. The model reads the runtime's settings, with no credential among them, and can propose a change to its reasoning effort, its temperature or, where the front end allows it, the provider. The front end's own actor puts each proposal to a person as a `ProposeSetting`, and only their `ProposalAnswered` carries a change out. A cancelled turn withdraws its question, an asker that has stopped is not waited for, and a setting that moved while the person was asked is left alone. A front end that sends an effort or a temperature of the conversation's own says so with `ConversationOn`, and the model is told that one.
- A provider's reasoning effort and temperature follow the configuration of a running runtime. A change made through the runtime goes out with the provider's next request, also in a turn that has already started, and `LimitsChanged::sampling` names the provider. A value that a conversation or a prompt sets for itself still comes first. `ActonAI::sampling_follows_configuration()` says whether they follow. The `acton-ai` command's own chat works as before.
- `agreements::Agreements`, an actor that keeps what a person answered about a file others wrote, such as a project's `AGENTS.md`: never asked, use, leave out, or changed since. An answer covers the path, the text, and where a link leads. The caller chooses where answers are kept and brings the wording.
- `InstructionLayer::leads_to`, the file a linked `AGENTS.md` leads to, and `AgentInstructions::keeping`, which keeps a chosen set of layers.
- `TurnOptions::context_sources` names the instruction files of a chat's turn in the audit trail. The CLI's chats now do, as `run-job` did.
- `acton_ai::approval` gives a front end what it needs to draw a tool call its own way. `call_parts` takes a tool's name and arguments, so it works for finished and saved calls too, with `Extent::Short` and your own `Limits` or `Extent::Whole`. `QuestionParts::showing` says whether that is all of the call, shortened, or too long to show in full. `Field::cut` holds the two ends of a cut value as data.
- A `Change` counts the lines that come, go and are left out, and `looks_the_same` is set when two of its lines differ only in what does not show. The chat says so under such a change.
- `approval::headline` and `approval::outcome` say what a call does and what came of it, as data.
- `ClaimSession` and `ReleaseSession` on `MemoryStore`: a front end claims a session before it writes to it, and a second store on the same database, in this process or another, is told `SessionClaim::OpenElsewhere`. The store keeps the claim until it is released, the session is deleted or the store stops. This is the lock the `chat` command already used, now for any front end.
- `PersistenceConfig::with_session_locks` names the folder of the locks. The default is `session-locks` beside the database, so programs that share a database share its claims.
- `acton_ai::shell` runs the person's own commands for any front end, as `!` does in the CLI's chat. The `Shell` actor takes `RunCommand` and `StopCommand` and sends the front end's actor the start, the output as text and colours, and one `CommandEnded` with the note for the model. See [Let the person run a command](docs/src/app/docs/conversation-management/page.md#let-the-person-run-a-command).
- `[persistence] memory_path` says where project memory is kept. `memory` and `session` take it with `--set` too.
- `memory::FactStore`, an actor that keeps project facts for any number of applications, and `FactStoreConfig::shared`, which finds the person's shared file from their configuration. A fact and each line of its history name the application they came from.
- `UpdateFact` and `ForgetFact` can name the revision they were decided on. When somebody else changed the fact first, the reply is `FactError::ChangedSince` with what it says now.
- `Project::of_folder`, `config::session_database` and the message `SessionTurnNow`.
- `SafeDefaults::ask_through` has the approval desk rule on every tool call, in any application. `ActonAI::approvals()` returns it.
- `Approvals::as_configured()` takes the mode from `[cli] approval`, and `never_unasked()` asks also where that says `auto`.
- `Approvals::staff_while` names who answers questions until they leave. What is open then is refused.
- `CallAnswered` is broadcast before a tool call runs and says who decided it, as a `DecidedBy`.
- `ToolInvocation::conversation` names the conversation a call came from, also for a delegated call.
- `acton_ai::first_model` gives any front end what the CLI's first run is built on: `FirstModel` looks at what a machine has, asks a server which models it lists, and creates a first configuration file at a path the caller chooses. The messages of its actor are public.
- A chat hears of facts that another chat, another application or the `memory` command changed while it was open. The model reads them with the next message, as a note, and the chat says so in one line.
- `memory::ProjectMemory`, an actor that knows what one chat's model was told of its project's facts, with the messages `WhatWasTold`, `NewsForTurn`, `LookUpCall` and `ConversationCleared`. `memory::FactWatch` tells a panel when a project's facts change. `ChangesSince` asks a `FactStore` for the history after a position.
- `SessionTurn::starting_at` says how many messages the conversation holds before the turn. The store saves the turn only there and otherwise answers with `PersistenceErrorKind::TurnOutOfPlace`, so a save that was given up on and still went through, followed by the next one, cannot store a turn twice.
- An approval question that shows only part of a long call can open all of it: Ctrl+O in the chat, `w` at the classic prompt. No key in the opened view answers the question.
- `approval::too_long_to_ask` and `approval::refusal::too_long` let every front end refuse a call that it could not show a person in full.
- `DecidedBy::TooLong` is how the approval desk records such a refusal.
- An actor that a turn reports to is sent a `TurnSettled` when nothing of the
  turn runs any more: not the turn, not its tool calls, not a turn delegated
  below it. `TurnEnded` still comes at once when a turn is stopped, while a
  tool may still be running down. Wait for `TurnSettled` before work that must
  not run beside the turn's tools. See
  [Know when nothing of a turn runs any more](docs/src/app/docs/conversation-management/page.md)
  for what a tool can leave behind.
- `ToolEnded::output` holds what the tool returned, or the whole error of a
  call that failed. It is not redacted.
- An actor that a turn reports to is sent a `RoundStarted` for each request to
  the model, with the turn's id and the request's.
- `Approvals::refusing_by_default(tools)` is the approval desk for a run with nobody to ask.
- `ApprovalDecision` has the variant `AsListed`: the call runs because the operator listed the tool.
- `acton_ai::record` has what `/receipt`, `/context` and the setup line of the chat show, as plain data for any front end: `TurnReceipt`, `ContextFigures` and `Setup` are read from a `RunRecord`. `Setup::changed_since` answers with `SetupPart` values.
- `UsageSnapshot::plan_use` says what each ChatGPT plan has used, in tokens and against its cap.
- `Approvals::staff_conversation` names who answers the approval questions of one conversation, and of the agents it delegates to. A question open in one conversation no longer holds up the others.
- `instructions::InstructionFiles`, an actor for one chat that knows which `AGENTS.md` files the person agreed to and reads them again before each message. A front end asks it what is in force with `InForceNow`, shows the files it is told of in `InstructionsChanged`, and sends the person's answer with `AnswerAbout`. The CLI still uses a project's files without asking.
- `AgentInstructions::for_chat` finds the files for a chat with or without a folder.
- `memory::note::read` takes a saved user message apart: the person's words, and the notes in it by kind, such as a command they ran with its output and ending. A front end that opens a saved chat can tell a command from a question. See [Let the person run a command](docs/src/app/docs/conversation-management/page.md#let-the-person-run-a-command).
- `ProposeSetting::parts` and `proposal_parts` give a proposed setting's old value, new value and reason, whole or by their two ends, and say which it is.
- `McpTools::origin(name)` says which MCP server a tool belongs to and what
  that server calls it. An application no longer has to take the tool's name
  apart, which gives a wrong answer for some server names.
- `first_model::Choosing` holds the state of choosing a first model for any front end: what was found, which server was asked last, one choice at a time, and what came of writing the file. `FirstModel::chooser` starts an actor that holds one and publishes a `ChoosingView`.
- `/agents` in a chat asks about the project's `AGENTS.md` files again, to change what you said.
- `agreements::shared_file()` names the file in which the CLI keeps a person's answers about files, for other front ends to share. `ActonAIBuilder::shield_from_tools` has the file tools refuse a folder and limits nothing else, and `instructions::own_file()` is the path of the person's own `AGENTS.md`.
- `record::TurnRecords` is an actor that keeps a record of every turn of the conversations it is told to, for any front end and for several conversations at once. It says what a record holds as soon as the turn is over, writes the file while the turn runs, takes the keys of the providers and of the search service out of it, and removes the oldest records once they take more than a limit.
- `record::DecidedCall::decided_by` says who decided each tool call of a turn, as `approval::desk::DecidedBy`.
- `acton_ai::config::conversation::ConversationSettings` holds the provider, reasoning effort and temperature chosen for one conversation, over the configuration. It reads and writes the text a saved session keeps, holds each value to what the setting takes, and says which provider answers when the session is opened again. The command line's chat uses it.
- `SettingSource::Conversation` marks a value that one conversation chose for itself.
- `ActonAIBuilder::start_without_what_failed()` lets a launch go on without an
  MCP server or a skill path that fails, and says what is left out through
  `LaunchEvent::McpServerFailed` and `LaunchEvent::SkillPathFailed`, and later
  through `McpTools::failed`. See
  [When a server does not start](docs/reference/mcp.md#when-a-server-does-not-start).
- `SkillRegistry::skipped` lists the files and folders that were not loaded as
  skills, and why. `SkillRegistry::from_readable_paths` passes over a missing
  path.
- `SettingsTool::asker` also takes a `SupervisedChild`, so that the settings tool still reaches the actor it asks after a supervisor started it again. A question that was open when the actor ended is closed, and the model is told that nobody could be asked.
- A first spending cap, in dollars or tokens, holds from the next request in a
  chat or runtime that started without one. It counts everything since the
  start, and `/settings` says so when you set it. Before, it waited for the
  next start.
- `acton_ai::input` has the rules a front end needs around its text box.
  `MessageQueue` keeps the messages a person writes while the model works and
  holds them when an answer failed, and `Recall` goes back through the
  messages sent before. The CLI's chat uses both.
- `memory::SessionDeleted` is broadcast when a store has deleted a session. `record::TurnRecords` then removes the records of the session's turns and broadcasts `RecordsRemoved`, with how many went or which folder is left.
- `acton_ai::session::note` is a format for what an application keeps with a saved turn besides its messages: how it ended, the tool calls and who allowed them, what it took and where it was answered. It moved here from the desktop app and reads the notes that app has saved. See [Keep what a turn showed](docs/src/app/docs/conversation-management/page.md#keep-what-a-turn-showed).
- Requests to Anthropic models ask for prompt caching, so a conversation pays the full input price once for what each request repeats. The tools, the system prompt and the history are marked. It is on by default; `prompt_caching = false` on a provider, or `ProviderConfig::without_prompt_caching()`, turns it off.
- An OpenAI-compatible provider can get the model's reasoning back:
  `reasoning_field = "reasoning_content"`, `"reasoning"` or
  `"reasoning_details"` on the provider, or
  `ProviderConfig::with_reasoning_field`. DeepSeek refuses a request with
  tools that leaves it out, so it failed from the second tool round on.
  Reasoning stays with an open chat, goes back only to the address and model
  it came from, and is not saved. The docs
  [list what each provider asks for](docs/src/app/docs/providers-and-configuration/page.md#sending-reasoning-back).
  None has been tried with a real account yet.
- A provider's refusal that names one of these fields says which setting to
  change and what to set it to, in place of the general message.
- `ReasoningState` has `text`, the part a person can read, and `kept`, which
  says whether the provider wants it back for the turn or for the chat.
- `acton_ai::session::turn` says what a turn added to a conversation, also after a summary or a second try, and makes the request that saves it. `ActonAI::secrets` gives the keys and tokens a runtime knows, and `acton_ai::secrets::Secrets` takes them out of a text or a message. See [Save what a turn added](docs/src/app/docs/conversation-management/page.md#save-what-a-turn-added).
- `NewsTold` tells `ProjectMemory` that the model was given the news from `NewsForTurn`. Until then the same news is given again, so an answer that came too late is not lost.
- `acton_ai::case` makes a test case of a recorded turn, for any front end. `Case::from_record` takes the turn's input and the conversation before it, without credentials. `Expect::failures` says as data which checks an answer misses. `Dataset::parse` reads a dataset, and `Dataset::keep` adds a case to one.
- A person can say what the model should do instead when they decline a tool
  call. In the chat, press Tab at the question, write it and press Enter. The
  model acts on it in the same turn, and the turn's record and the audit trail
  keep it.
- `ApprovalDecision::Declined { words }` is a person's no from an approval hook,
  and `Answered::new(ticket, answer).saying(words)` the same at the approval
  desk. `CallAnswered::words` and `ToolCallRecord::words` have what they said.
- `refused` on `LLMStreamToolResult` and `ToolEnded` says as data why a call did
  not run: `Refused::Declined { words }`, `DeclinedAlready` or `Other`.
- A changed price under `[providers.NAME.pricing]` counts at once in a running
  runtime, for everything used since it started, so a missing price can be
  given and a first cap in dollars set without a new start. Finished turns'
  records and ledger entries keep their cost. A price or a cap that the program
  set on the builder stays. `LimitsChanged::prices` names the providers.
- Reasoning effort reaches Anthropic models, as `output_config.effort`, with adaptive thinking on the models that have it. `xhigh` and `max` can be set wherever a model has them.
- `ProviderInfo::reasoning_efforts`, `/settings` and the settings list offer the levels the model itself takes: from the makers' documentation for Anthropic and OpenAI, and from the server for Ollama.
- `acton_llm::check_effort` says whether a model has a level, and which it takes. `check_configured_effort` does the same for a provider's own setting and its fallback model.
- `acton_ai::mention` has what a front end needs to let a person point at a
  file with `@`. `ProjectFiles` lists a project's files with the closest match
  first, `mention_at` finds the `@…` at the cursor, and `PrepareMessage` sends
  the pictures a message names along with it. `ActonAI::project_files` sets it
  up to list what the runtime's file tools may read.
- `acton_ai::case::suggest` asks a model which check a test case should make, for any front end. One `Suggestions` actor serves every conversation of a runtime: `Suggest` is answered with a `Suggested`, and `SkipSuggestion` stops one.
- What a provider's tokens cost is in the settings list, so any app can show
  and set it. In the chat, `/settings price 3/15` means $3 for a million tokens
  of input and $15 of output, and `none` takes the price away. It holds at once
  and also counts for what a run used before it. A price for cached input that
  is in the file stays.
- `SettingKind::Price`, whose value `SettingKind::price(input, output)` makes.
- `ActonAIError::cap_setting` gives the key of the cap that refused a request.
- The interactive chat calls you back when you are in another window: when a
  question waits for your answer, and when a turn or a command of yours that
  took ten seconds or more is over. Ghostty, iTerm2, kitty, foot and WezTerm
  show a notification; other terminals ring. The terminal's title says how
  the chat stands. `notify = false` under `[cli]`, or `/settings notify off`,
  turns it off.
- `acton_ai::attention` decides when to call a person back to a conversation,
  for any front end. `Attention` is an actor that hears each `Happening` and
  broadcasts a `Notice` and a `StandingChanged`; `Watch` has the same rules
  without an actor.
- `acton_ai::again` runs a recorded turn several more times beside its conversation, for any front end. `PlanRuns` is answered with what the runs would do and what the person has to agree to, `StartRuns` starts them, `RunFinished` and `RunsFinished` report them, and `StopRuns` ends them.
- `types::BatchId`, the ID of the runs that were asked for together.
- `config::ConfigReloaded` says what an edit to the configuration file did to a
  running runtime: what is in force, what counts from the next start, and what
  was held back because it loosens something. `config::ConfigFileInvalid` says
  why a file cannot be used. `Caller::File` marks a change that came from it.
- `ActonAIBuilder::follow_config_file` turns following the file off or on.
- A running turn can take in what the person writes meanwhile. `TurnOptions::add_from` names the actor that has their messages, and the turn asks it for them (`AnythingToAdd`) after its tool calls have returned. `Added` says which ones are in, `TurnEnded::added` names them all, and each is in the history as a message of its own.
- `RoundRecord::said_meanwhile` holds what the person said while a turn ran, at the request it went in before.
- `LLMStreamEnd::user_after_tools_refused`: the model's chat template takes no message from the user right after tool results. A turn sends the request again with a line from the assistant in between.
- `MessageQueue::hand_in` gives a running turn the messages that may go, and `went_in` removes them once it has them. `Waiting::goes` says whether a message goes at the turn's next pause or after the turn.
- `Conversation::added_while_it_worked` gives what the person added to the last message sent. `ids_added_while_it_worked` names those messages, so that a queue can let go of them when the turn is stopped.
- `Saved::added` and `Saved::awaits_answer` take what the person said while the model worked, so a turn that heard some is saved right after a summary and can be sent again. `Added::said_meanwhile` counts those messages.
- `SamplingParams::with_response_format` works for Claude models. It was ignored. The schema is sent as `output_config.format`, in the form Anthropic accepts.
- `record::RecordsRemover` removes the records of a conversation when its session is deleted, in a runtime that has no `ActonAI`. It needs the `ActorRuntime` the sessions are kept in and the folder of the records, and broadcasts `RecordsRemoved` as `TurnRecords` does.
- `RecordsConfig::with_runs` names the folder of the runs made with `acton_ai::again`, whose records then go with their conversation too. `RecordsRemoved` has their number in `runs`.
- `RunsConfig::with_limit_mb` removes the oldest runs once their records take more than the limit. `RunsFinished` says how many went, in `removed` and `removed_bytes`.
- `record::DEFAULT_RECORDS_LIMIT_MB`, the limit the CLI uses when the config names none.
- `session delete --json` has the number of run records removed as `runs_deleted`.
- `acton_ai::session::open::OpenChat` opens a chat from the session store for any application. It finds the chat by its name, or a project's chat that is not open anywhere else, or makes a new one. It claims the chat, reads it, and says what it found as data.
- `CreateSession::for_conversation` creates a session for a conversation that already runs, under the ID it has. The store refuses an ID it has already with `PersistenceErrorKind::ConversationExists`.
- `BranchSession` on `MemoryStore`: a saved session goes on from an earlier
  message, and what it had is kept as a chat of its own, with every message.
  `SessionBranch` says where to and `Branched` holds the two chats.
- `AlsoIn` on `MemoryStore` names the other sessions that hold some of the
  same messages, to say so before a person deletes one.
- `SessionInfo::set_aside` and `SessionSummary::set_aside` say which chat took
  a session's place, when and before which message.
- `PersistenceErrorKind::NoMessageToGoBackTo`.
- The list of settings has a row for the cap in dollars on each provider,
  `budget.providers.NAME`, so a program can offer to change the cap that
  `ActonAIError::cap_setting` names. In a chat it is `/settings provider-cap 5`,
  for the provider the chat is on.
- In `acton-ai chat`, `@` lists the project's files under the box. Type to narrow the list down, choose with the arrows, and Enter puts the path into the message. A folder opens in the list.
- `mention::Picker` holds the state of such a list for any front end: when it opens and closes, which match is chosen, and what a pick does to the text. `Looking` says what to ask `ProjectFiles`, and `Pick` and `Put` what to change.
- `api = "responses"` or `"chat-completions"` for a provider, and `ProviderConfig::with_api`. An `openai-compatible` server with a Responses API can use it too.
- An OpenAI model that reasons gets its reasoning back with the results of its tool calls, for the rest of the turn. It is written nowhere.
- `ActonAI::check_sampling` tells you before a run whether a provider, and those that may take over from it, have a field for every sampling setting. In `acton-llm`, `ProviderConfig::check_settings` and `SettingRules::check` do so for one provider.
- A run record names the OpenAI API of each request and attempt as `api`. The setup of a turn on Responses says so, so its id differs from that of the same setup over Chat Completions.
- The mock server of `acton-ai-testkit` answers `/v1/responses` from the same script as `/v1/chat/completions`.
- `RoundRecord::limits` has the context window, where it came from, and the round limits that a request was held to, as a `RoundLimits`. `RoundRecord::instead_of` names the turn's own provider when another one stood in for it.
- `ContextWindowSource` can be serialized.
- One cap in tokens on every provider that uses the ChatGPT sign-in:
  `chatgpt_tokens` under `[budget]`, `/settings sign-in-cap 2000000` in a chat,
  or `Budget::chatgpt_tokens`. Two providers on one plan could each use a whole
  cap of their own. A provider's own cap can stand beside it, and the one that is
  reached first refuses the next request.
- `UsageSnapshot::sign_in_use` says what the providers on the sign-in used
  together. `plan_use` lists each one against the cap it reaches first, and
  `PlanUse::shared` says when that is the one on the sign-in.
- `acton-inference-accounting`: `Budget::shared_tokens` caps what several named
  providers use together, for any allowance that they share.
- `acton_ai::kept_files`: the actor `KeptFiles` keeps the files that a
  conversation's tools change as they were before, and says what each turn
  changed and whether each file is still as the model left it. Messages:
  `KeepFilesOf`, `KeepTurnFiles`, `ListChanges`, `CopyKept`, `ForgetKept` and
  `LetGoOfFiles`. Give a turn its `TurnFiles` with `TurnOptions::keep_files` or
  `PromptBuilder::keep_files`.
- `ToolExecutorTrait::may_change`: a tool says what a call may change
  (`MayChange::Nothing`, `File` or `Anything`). The default is `Anything`.
- `RecordsConfig::with_kept_files` and `RecordsRemoved::kept_files`: a
  `RecordsRemover` removes a deleted session's kept files too.
- `[cli] keep_changes` and `keep_changes_max_mb`. The model can't change them.
- `session delete --json` has `kept_changes_deleted`.
- `acton-ai chat` sends the pictures you name with `@` along with your message, also while the model works. It says which could not be sent and why.
- `TurnOptions::leave_out_refused_images` lets a turn go on when a provider refuses its images. The request is sent once more with a short text in the place of each image. `CollectedResponse::images_left_out` says which the model was not shown. The conversation then no longer sends them to that model, and none at all to a model whose provider said it takes none. The history keeps them for another model. `PromptBuilder` has the same option.
- `Image::with_name` names an image for transcripts and stored conversations. No provider is sent the name.
- A run record says in `images_left_out` how many images a request went without.
- `LLMStreamEnd::request_refused` says that a provider refused the request itself, and whether it said that its model takes no images.
- `acton-ai-testkit`: `Round::refused` scripts a refusal with an HTTP status and a message.
- `mention::Picker::waits` says whether a pick waits for an answer.
- `/settings unpriced`, and a row for `budget.allow_unpriced` in the library's
  list of settings: whether a provider with neither prices nor a cap in tokens
  may be used under a cap in dollars. It is listed beside such a cap.
- `ProviderInfo::check_effort` says whether a request to a provider can carry a
  reasoning effort, and why not. `ProviderInfo::takes_no_effort` says whether its
  model has none to choose.
- `RoundLimits::history`, a `HistoryWindow`, says when a program gave a conversation a context window of its own (`ConversationBuilder::context_window`), or none (`without_context_window`). It is absent for every other conversation.
- `acton_ai::session::row` gives a saved chat as a list to draw: one row for each question, each answer and each command the person ran, with the tool calls, the ending and the sources of each answer. `OpenedChat::rows` reads it from the store, and `Answer::note` makes the note to save for an answer.
- `acton_ai::session::view::View` is an open chat at one moment as data: its rows, what runs, what waits and what is not saved.
- `session::note::Tool` says in `refused` why a call did not run, with the words the person gave with their no. Those words are cleaned of keys like the rest of the note.
- `session::note::Note` says in `added_at` where in an answer the person added something while it was written.
- A message in `input::MessageQueue` can carry images, with `Waiting::with_images`.
- `shell::OutputLine::plain` makes a line of output that has no colors.
- `acton_ai::chatgpt::PlanProvider` says what a configuration needs before a ChatGPT plan can answer: which provider uses the plan, or a free name for one, whether it is the default, and whether a budget in dollars means it needs a cap in tokens. Its answer is a list of `SettingChange`s, so each application saves them to its own file. `acton-ai login chatgpt` now uses it.
- `SessionStatus::plan_unavailable` gives the reason a ChatGPT plan cannot be used, as a `PlanUnavailable`.
- `acton_ai::session::rules::Rules` decides what happens in an open chat: what is asked, what waits, what is stopped, saved or tried again, and when the chat can close. It takes one event at a time and says what has to be done, with no actor, clock or model in it, so an application or a test can play any order of events.
- `mention::PrepareMessage::attach` sends a picture along that the text does not name: one the person pasted, by its bytes, or a file they chose, anywhere on the disk. It gets the same checks as a picture named with `@`, and naming it as well sends it once.
- `mention::mention_of` writes a file of the project as an `@` mention, to put into a message.
- `kept_files::PutBack` puts files back to how they were before a turn, with
  what later turns changed. `FilesPutBack` answers with each file that went
  back, each that stayed and why, and the turn to name to undo it. A file that
  somebody else changed or removed stays unless the person names it. Nothing
  goes back while a turn of the conversation runs.
- `TurnChanges::going_back`: whether an entry of the list is a going back.
- `session::open::OpenedChat::added` has what the person added to a chat's last question when that question got no answer, and `ConversationBuilder::restore_added` gives it to the conversation. "Try again" in a chat that was opened again then keeps the question in its place.
- `session::note::began_a_turn` says which questions of a saved chat began a turn, and which were added to one that ran.
- `session::note::TokenCap::whole_sign_in` says that the cap on a saved receipt is the one over everything on the ChatGPT sign-in. Older versions read past it.
- `acton_ai::safe_defaults::sign_in_folders` names every folder in which `acton-ai` or its desktop app can keep a ChatGPT sign-in, for an application to close with `ActonAIBuilder::keep_tools_out_of`.
- A chat that is opened again shows your last message and its answer, with how many messages came before. Of a long message the start is shown and of a long answer the end; Ctrl+O opens all of it.
- `session::row::last_exchange` gives a front end the end of a saved chat: the last question, all that came after it, and how many questions and answers come before.
- A provider can have several models. Each table under
  `[providers.NAME.models]` adds one, reached with the provider's address and
  key, with its own price, window, effort and sampling. It is called
  `NAME/MODEL` wherever a provider's name is taken: `--provider`, `/model`,
  `failover`, a cap. See
  [Several models under one provider](docs/reference/providers.md#several-models-under-one-provider).
- A cap on a provider covers all of its models together, and still counts one
  that was taken out of the configuration when a ledger file is kept. One
  model can have a cap of its own beside it.
- `/settings` and `ActonAI::list_settings` show and save the settings of a
  further model in its own table.
- `ProviderInfo::service` says which entry of the configuration a model
  belongs to, so that a picker can group models. `config::ModelFileConfig`
  and `NamedProviderConfig::models` hold the tables, and
  `config::model_name` gives a further model's name.
- `acton_ai::case::Cases`: an actor that does the steps of making a test case for any front end. `ProposeCheck` has the model propose a check for a recorded turn, `KeepCheck` keeps the case, `KeepWritten` keeps it with a check the person wrote, and `SkipCheck` stops the asking. A proposal has an ID of its own, `CheckId`, and stays open when the conversation goes on. The chat's `/case` runs on it.
- `ActonAIBuilder::safe_start` starts a chat with a person, or a job, with everything the `acton-ai` command closes: every saved ChatGPT sign-in, what the person agreed to, the application's own files and the person's settings. `safe_defaults::SafeStart` holds what only the application can say. `ActonAI::safeguards` says what came of it, and `safe_defaults::WorkFolder` whether a folder is one to give a model tools in.
- `ActonAIBuilder::keep_tools_from_changing`, and `with_unwritable` on `WriteFileTool`, `EditFileTool` and `PathValidator`, name files the tools may read and not change.
- `LaunchEvent::BudgetNotice` and `ActonAI::budget_launch_notices` tell what a
  launch has to say about the budget.
- `providers::check_effort` and `providers::takes_no_effort` say which
  reasoning efforts fit a model that is no provider of the runtime yet, such
  as one from the list of a ChatGPT plan.
- `acton_ai::session::sessions` runs an open chat for any front end. `OpenSession` starts a supervised actor for the chat, which asks the model, queues what is sent meanwhile or adds it to the running turn, runs the person's `!` commands, saves each turn, and publishes the chat as a `View`. Several front ends can show the same chat.
- `acton_ai::session::chat` has the messages for it: `Submit`, `Stop`, `TakeBack`, `SendNext`, `TryAgain`, `Pause`, `Resume`, `Clear` and `Close`.
- `ConversationBuilder::with_id` lets a conversation go on under the ID it had, and `OpenedChat::conversation` builds the conversation of a saved chat with its ID and history. Records, events and kept files then name the same conversation each time the chat is opened.
- `shell::RunCommand::owned_by` tells a second actor how a command ends.
- `ActonAIError::remedies()` says what a person can do about an error, as data: sign in, set up a provider, add a key, add credit, raise a cap, say it differently to a stuck model, pick another model, shorten the conversation, check the provider's settings, or try again. Each front end offers the step in its own way. `acton_ai::remedy::{Remedy, ModelUnfit}` are in the prelude, and `LLMStreamEnd::remedy` carries the step for a failed request.
- Under an error in `acton-ai chat`, the command that helps is named: `/settings` for a cap that is reached, `/model` for a model that cannot be used, `/clear` for a conversation that has become too long, and `/login` also when a failover chain failed for want of a sign-in.
- `acton_ai::again::PlanTurn` plans more runs of a recorded turn by its name. `RunsAgain` reads the turn's record, its folder and its check itself, once `RunsConfig::reading` says where. The chat's `/again` runs on it.
- `/settings copies` and `/settings copies-limit`, also in `acton-ai settings`
  and in the library's list of settings: whether a chat keeps the files it
  changes (`cli.keep_changes`), and how much room the copies of all chats may
  take (`cli.keep_changes_max_mb`).
- `session::sessions::OpenSession::keeping_files` has a `KeptFiles` actor keep the files that each turn of an open chat changes, so that the person can go back. The session lets go of them when it closes, and goes on without when they cannot be kept.
- `instructions::DecideLater`: the person decides about an `AGENTS.md` later.
  `InstructionFiles` leaves it out and does not ask about it again in this
  chat until it changes or `AskAgain` names it. `InstructionFile::put_off`
  says so.
- `instructions::LeftOutNews`, in `InForce::news` and `InstructionsView::news`:
  what the person was not told yet of files that cannot be used. Send
  `LeftOutTold` once they were.
- `ActonAI::add_model(provider, model)` adds a model that is in no file to a
  running runtime, so that a person can pick any model of a provider. An
  actor sends `AddModel` to `ActonAI::provider_registry()`. The model counts
  under its provider's caps from its first request, and is refused when there
  is a cap in dollars and no price for it. `ProvidersChanged` announces it.
  See [`add_model()`](docs/src/app/docs/api-acton-ai/page.md#add-model).
- `acton_ai::session::back` says where a chat can be taken back to. `points` joins a chat's rows with what its turns changed, and gives for each message what the model did for it and what going back to before it would undo. `undoable` gives the going back that can still be undone.
- `TurnId::began` says when a turn began.
- A dataset's `history` can hold tool calls and what they returned, and `eval` sends them to the model. It names the tools the job lacks before the trials, and marks a trial whose history did not fit the model's window with `history_shortened`. A history with a call that has no result, or a result that has no call, is refused with its line.
- `case::EarlierCalls` says what becomes of the tool calls before a turn when a case is made of it, with `CaseOptions::earlier_calls`: they are kept with their results or without them. Keys are taken out of both. A case holds at most 256 KiB of them (`case::MOST_IN_CALLS`).
- `Said::to_message` gives an earlier message as a request sends it.
- An open chat asks its person before a tool changes something. `View::asked_calls` holds the calls that wait for a yes, `session::asked::AnswerCall` answers one from any front end, and the first answer counts. `Session::attend` says that a person is there to answer. Once nobody is, the open questions are refused.
- `session::note::added_last` gives what was added to a chat's last question while the model worked, for a front end that holds only the saved messages and notes.
- A picture dropped on the terminal goes along with the message. The chat shows it as a mention, such as `@/home/me/shot.png`, before anything is sent, and Ctrl+Z puts back the path that was pasted. Several pictures can be dropped at once, from any folder. Anything else that is pasted stays text, and so does a path in a command.
- `acton_ai::mention::ReadPaste` and `PasteRead` do this for any front end: they say whether a paste is the path of pictures and put mentions in its place. `Put::undo` takes such a change back.
- `/model` shows the other models each provider has, asked for when it opens.
  Picking one, or typing `/model PROVIDER/MODEL`, moves the session to it and
  adds it to the configuration file. `--session` writes nothing. See
  [the reference](docs/reference/cli.md#a-model-that-is-not-in-your-configuration).
- `ActonAI::list_models(provider)` asks a provider's service which models it
  has. An actor sends `ListProviderModels` to `ActonAI::provider_registry()`.
  A list has a time and a source, and a service that can't be asked gives a
  reason. See [`list_models()`](docs/src/app/docs/api-acton-ai/page.md#list-models).
- `LLMClient::available_models()` lets a client of your own list its models.
- `acton-ai-testkit`: `MockServer::start_with_models` also answers
  `GET /v1/models`.
- `/case` keeps a turn that came after tool calls. It lists those calls with their sizes first, because the case holds what the tools were given and returned. `/case keep` takes all of it along, and `/case keep calls` leaves out what they returned.
- `acton-ai case --results keep|leave-out` does the same for a record. Without it such a record makes no case.
- `case::Proposal::carries` lists the earlier tool calls (`case::Carried`), and `KeepCheck::earlier_calls` and `KeepWritten::earlier_calls` say what becomes of them. Without that the answer is `CasesErrorKind::CarriesCalls` and nothing is written.
- The chat's status row and `/receipt` show the cap in dollars on the provider
  in use when it stops the session before the session's own does, as in
  `$0.31 of $5 provider cap`.
- `/settings` names the caps on a provider on the rows of its further models.
- `ActonAIConfig::provider_infos()` lists the providers and models a runtime
  will have, before one is launched.
- `BudgetStatus::nearest_dollar_cap(name)` and `nearest_token_cap(name)` say
  which cap stops a provider first, and `UsageSnapshot::spend_on(name)` what
  was spent against it.
- `whole_provider` on `session::note::TokenCap` and on `PlanUse` marks a count
  that is that of all models of a provider.
- `/model PROVIDER/MODEL` says when the provider doesn't list the model, and
  how to undo it. In the library, that is `listed` on `ModelAdded::Added`.
- An open chat keeps its own provider, effort and temperature. `session::choices::ChooseForConversation` changes one from the next question on and saves it with the chat, and `View::settings` shows what the chat uses. `OpenSession::with_settings` opens a chat with what a front end was asked for. A chat whose provider is gone, and that would leave the person's machine or network without it, waits until they have chosen one.
- An open chat puts the settings its model proposes to the person. `View::asked_settings` holds them, and `session::asked::AnswerSetting` answers one. Start the `SettingsTool` with `Asker::of_the_chat()` and pass it to `OpenSession::with_settings_tool`.
- Each answer of a session names the provider and model that gave it. `AnsweredBy::of` makes that from a `ProviderInfo`.
- `ProposalAnswered::saying` adds what the person wrote with a no to a proposed setting, for the model to act on.
- `record::RecordFile` and `StoredRecord` have `running`: whether the turn still runs. A record left by a program that ended in the middle of a turn is not marked.
- `Setup::change_from` says what changed between two setups as data (`SetupChange`, `ChangedPart`), with the old and new model, provider and version. `SetupPart::is_shown` tells which parts have a value to show.
- `TurnReceipt::decisions` groups a turn's tools by whether they ran and on whose word (`Verdict`, `DecidedAlike`). `/receipt` uses it.
- `RunsFinished::tally` adds up a batch of runs (`again::Tally`), and `Run::first_line` gives the start of an answer.
- `Usage::sent_tokens` counts everything a model was sent, with what a prompt cache served or stored.
- Typing in the list that `/model` opens shows only the models that have what
  was typed. `Esc` shows the whole list again.
- An open chat tells its model what changed in the project's memory and what the instruction files in force say. Give the session the two actors with `OpenSession::with_memory` and `OpenSession::with_instructions`. News of memory is a `What::MemoryChanged` row before the question.
- `View::went_without` names what a question went without, because it could not be had in time.
- `MemoryNews::changes` gives the changes as lines, without the words around them that are for the model.
- `/context earlier` and `/context later` go from turn to turn, back to where the model still had what it later lost. `/context summary` is of the turn shown.
- `record::ReadContext` asks `TurnRecords` what a turn sent the model and which turns are before and after it. The answer, `ContextAt`, keeps apart a turn that asked no model, one that still runs and one without a record (`ContextSent`).
- An answer in an open chat has its receipt: how long it took, its tokens, what it cost, and where the caps stand that hold for its provider. It is saved with the turn.
- `Dollars::one_provider` says that a spend cap is one on the provider that answered.
- An open chat can go back to an earlier message. `session::back::WhereTo` asks it where, and `GoBack` has the files, the conversation or both go back, or undoes the last going back on files. What is not saved is saved first, and a turn that runs is never stopped for it. The files go first. When the conversation goes back, the chat goes on under its name as a new conversation, everything that was said is kept under another name, and the "always" answers and the copies of files go along. The answer says as data what became of each file and of the conversation, also when it is not known which files went back.
- The model is told which files changed on disk when they went back, and in a conversation that went back which of its changes still stand. The note is saved with the chat.
- `Work::goes_back`, `Work::asks_for` and `Work::stays` sort the files of a point by what happens to them. `View::going_back` and `Refusal::GoingBack` show a chat that is in the middle of it, and `SessionClosed::goes_on` names the conversation a chat goes on as.
- `input::TypedMessages` keeps what a person types in each conversation, so that the Up key brings it back when the conversation is opened again. Known keys are taken out on the way to the disk. It is what the CLI's chat used, and any front end can start it.
- `record::ChatFiles` names the folders beside a session database that hold turn records, `/again` runs, kept files and typed messages.
- `record::RecordsRemover` removes everything kept of a deleted session when it is started with `ChatFiles::to_remove()`: turn records, `/again` runs, kept files and typed messages. `RecordsConfig::with_typed` names the folder of the last.
- `RecordsRemoved::left` lists every path that could not be removed, with the reason, and `RecordsRemoved::typed` says whether typed messages went.
- `input::TypedMessages` removes what was typed in a session that is deleted, and broadcasts `TypedRemoved`.
- An open chat has its turns recorded: give the session a `TurnRecords` with `OpenSession::with_records`. It closes once the last record is written.
- `View::last_turn` has what is known of the turn that ended last: the typed error or the whole `CollectedResponse`, what its record says, and whether the model ended the chat.
- `Approvals::show_facts_in` shows what a fact says in the questions of one conversation, for an application with several projects open. A session with `with_memory` does it by itself.
- The record of a turn says whether its conversation keeps tool work for later turns (`RoundLimits::keeps_tool_work`).
- `LLMRequest::context_window`, the size of the window a turn began with, for
  a provider whose server loads the model with the window each request names.
- `OpenSession::with_sources` names the files that a chat's own system prompt was made from, for the audit trail and the record of each turn.
- `OpenSession::needing_every_image` fails a turn whose provider refuses an image, for a chat that nobody watches.
- `OnceOthersWait` asks an `InstructionFiles` actor to say when the files that wait for the person's answer are others than before.
- A front end can do something itself in its place among the messages that wait in an open chat, such as showing a receipt or clearing the chat: `session::errand::Errand`. `View::errand` shows it, and `Waiting::errand` marks it in the queue.
- `acton_ai::input::only_visible` takes out of a name somebody typed or pasted
  what nobody can see in it: control characters, and characters that draw
  nothing.
- `session::chat::Hold` keeps what waits in an open chat until the person sends it, for messages that were meant for a model that did not take over.
- `approval::call_fields` gives the fields of an approval question for a call that is known by its arguments, such as an `AskedCall` of an open chat.
- `SettingsTool::of_app` tells the model what people call your application, so that it uses the settings tool when they ask by that name. `SettingsTool::how_to_change` adds how a person changes a setting in your application to what the model reads.
- At the line prompt, the model can propose another reasoning effort, temperature or provider, and the chat asks you, as the pinned input box does. Before, nobody was asked there and the proposal was turned down.
- `/back` in the chat, or Esc twice on an empty box, goes back to before one of your messages: the conversation, the files the model changed since, or both. The message comes back into the box, to be changed and sent again. What was said until then is kept as a session of its own, and going back on files can be undone.
- `memory::session_entries` says which saved chats are earlier versions of which, for a list that shows the chats a person went back in under the one they use now.
- `MessageQueue::is_kept` tells messages that were held on purpose from ones held because an answer failed.
- `RunCommand::secrets` takes a `SecretSource` and keeps those keys and tokens out of the note about a person's command. `CommandEnded::printed` holds the same output as the command printed it, for the person.
- `NotChosen::Closed`: a setting chosen in a chat that has closed is refused with it.
- `MemoryChanges`: what changed in a project's memory as a chat keeps it, with how many facts were saved, corrected and forgotten, and how many changes the model was only told the number of. A chat that is opened again has the counts too.
- `Answer::images_left_out` in a chat session names the images the model was not shown.
- `RowId::as_message` gives the name the engine has for a message that goes into a running turn.
- `AskedCall::new` and `ProposeSetting::new`, for the tests of a front end.
- A front end can let the person choose among their saved chats. `ListChats` answers with a project's chats and those of no project, or with all of them, and says of each whether it is open here, open elsewhere or free, without claiming any. `SessionSummary::latest` is the start of the last question.
- `OpenChat::new_of_project` opens a chat in which nothing was said. It takes one that was left empty before, or makes one with the next free name.
- `OpenedChat::new_place` says where a saved chat would be sent with its next message, when that is somebody new, so that the person can be asked first. `session::note::new_place` is the rule by itself.
- `View::leaving` says what closing a chat would cut short or leave undone: the running turn and its calls, a command, open questions and waiting messages.
- `ActonAIBuilder::config_records_in(folder)` keeps the locks and agreements about configuration files in a folder that the program names, instead of in the person's own data and configuration folders. The model's file tools are kept out of it. Two programs that change the same configuration file must use the same folder.
- `session::row::Added` says how many of the answer's calls came before the message, in `calls`, and which row it was while it waited, in `row`. The count is saved with the turn. For a chat saved by an older version it is worked out from the text.
- `Answer::for_agents` and `RunningTurn::for_agents` in a chat session: the calls the person was asked about for an agent that worked for the turn, each with the agent, its turn, the call and what was decided. A question nobody answered says so. The list is saved with the chat. A chat saved before has none, and opens as it did.
- `AskedCall::begun_by` and `ToolInvocation::begun_by` name the turn an agent's work began with, also when that agent was called by another agent. `delegated_by` names the turn right above it.
- `OpenSession::with_instructions` also takes the `SupervisedChild` of an
  `InstructionFiles`. The chat then goes on with the one that runs after a
  restart, also with a question that is waiting for the person's answer.
- `session::chat::NoteSaved` is broadcast when the store has a command the person ran in an open chat, or that files were put back, as `TurnSaved` is for a turn.
- `ProviderConfig::custom(model).with_base_url(address)` says where a client the application supplied sends a conversation. `ProviderInfo::location` and the record of each answer then name it. A program that sets an address there already now gets `Hosted`, `PrivateNetwork` or `ThisMachine` where it got `Unknown`, so a person can be asked before a chat goes there.
- `/sessions` in the chat changes to another chat without leaving: it lists the chats of the project, newest first, and typing finds one by its name or by what was said in it. `/sessions NAME` goes there at once, and `/new` starts another chat. The model, effort and temperature chosen for a chat come back with it.
- Before you leave a chat that still works, it says what is cut short: the turn, a running command, a question, messages that wait. ↑ brings back those messages when you return. Before a chat goes to a provider that has not had it, it says where it was and where it would go.
- `KeepConversation::in_memory()` records a conversation's turns without writing them to disk. A front end can show what the model was sent where the person keeps no records. `Recorded::file`, `RecordKept::result` and `ConversationKept::folder` say so with `None` in place of a path.
- `ConversationChoice::provider_named(name)` moves an open `ChatSession` to a provider by its name alone. The session looks up where its requests go. `NotChosen::NoProvider { name }` refuses a move to a provider that the runtime does not have. Before, that refusal spoke of the provider that the conversation was on.
- `MessageQueue::next` is the message that would go now if the queue is not paused.
- `session::note::NewPlace::known`, `NewPlace::knowing` and `NewPlace::leaves`: the last place a chat is known to have been at, also when its latest question does not say, for a run that has nobody to ask. `OpenedChat::new_place` fills it in.
- `ListedChat::is_found`: whether a person who types some words means this chat, by the rule the list of `/sessions` has, so that every application finds the same ones. `FindByName` says whether the chat's name counts: an application that shows no names passes `FindByName::No`.
- `skills::{called, Called, StartedSkill}`: a person starts a skill by its name. `called` reads `/name arguments` and `/skill:name arguments`, and `StartedSkill::new` fills the arguments into the skill's text: `$ARGUMENTS` for all of them, `$0` and `$ARGUMENTS[0]` for the first. Arguments the text has no place for stand at its end. Nothing in a skill is run while it is read; `LoadedSkill::has_commands` says that it holds a command another application would run.
- `Question::skill` and `Question::with_skill`: a chat session sends the model what was typed and the skill's text in one message, and shows the two apart. A saved chat reads back the same way, also when the skill's file has changed or is gone. An earlier version shows such a message whole, with what was typed first. `input::Waiting` carries the skill too, so it can wait in the queue and go into a running turn.
- In `acton-ai chat`, `/name` starts one of your skills, and what you type after the name goes with it. The list that opens with `/` offers them, Tab completes them, `/help` names them, and Ctrl+O shows the text the model was given. `/skill:name` starts a skill that is called like a command of the chat. The line prompt and `chat -m` start them too.
- `Question::attached` gives the images of a question that its text does not name, so that a picture the person pasted comes back with a message that is taken back or gone back to. `Attached::Image` attaches one again without reading it twice. When the text names a file with the very same picture, it goes along once.
- `skills::SkillFolders` and `ActonAIBuilder::skill_folders`: an application reads skills from the person's `~/.agents/skills` and the project's `.agents/skills`. A project's skills wait for the person's word: `SkillRegistry::waiting` has each with its text, and `ActonAI::answer_about_skill` takes the answer, which is kept with the answers about `AGENTS.md` files and holds until the file changes. Neither the model nor `SkillRegistry::get` knows of a skill that waits. `SkillRegistry::source` says where a skill comes from, `ActonAI::watch_skills` follows changes, and `SkillsError::{NameTaken, LeftOut}` say why one is passed over.
- `acton-ai chat` and `chat -m` read both folders. The list under `/` says where each skill comes from. A project's skill is shown and asked about when its name is first typed, and `/agents` asks again. `folders = false` under `[skills]` turns this off; a project's config can turn it off and not on.
- `input::Search` finds a message sent earlier by some of its letters, first in the open conversation and then in others, and `input::ReadTyped` asks `TypedMessages` for what was typed in several conversations.
- Ctrl+R in the input box of `acton-ai chat` searches the messages you sent, in this chat and in the project's others. Enter takes the message that was found into the box without sending it.
- `mention::mentions_in` finds every `@` name in a text, each with its bytes and with the ways to read it, with and without the punctuation behind it. A front end can use it for a draft that moves to another folder.
- `SessionSummary::is_found` is the rule of `ListedChat::is_found` for an application that has only the summary.
- `ToolExecutorTrait::person_said` and `ToolExecutorFn::person_said`, with `tools::PersonSaid`, for a tool that asks a person itself: the record of the turn then holds their answer.
- `TurnChanges::with_later` lists the files that going back to before a turn is about, as `PutBack` finds them. `Work::files` of a point is this list.
- `ProviderInfo::thinking` says what a model does when no reasoning effort is set, as Ollama, LM Studio and OpenRouter state it. In acton-llm: `ThinkingDefault`, `Unset`, `WindowSettlement::thinking`, `LLMClient::model_thinking` (llama.cpp, by comparing the prompts it renders) and the readers `thinking_from_ollama_show`, `thinking_from_lmstudio_models`, `thinking_from_model_list` and `thinking_from_prompts`.
- `DefaultPromptTools::propose_settings` adds a rule to the default instructions: a wish to work differently from now on goes through the settings tool.
- `ToolExecutorTrait::cannot_work` and `DenialReason::CannotWork`, for a call that is refused before anybody is asked.
- `memory::note::BrokeOff` and `Noted::BrokeOff`: the note that tells the model that its last answer did not finish, and why.
- `session::note::Ending::Left`: an answer that was still being written when the person left the chat. Older versions read it as an answer nobody knows the end of.
- `GoneBack::earlier` names the session that has the conversation from before it went back, when a going back on files is undone. `/back` says so and how to open it.
- `input::Search::clear` takes back all that was typed.
- `ToolExecutorTrait::in_words` and `ToolExecutorFn::in_words`: a text the model reads in place of the JSON of a tool's result. Records, events and front ends still get the result. A turn's record has both: `ToolCallRecord::in_words` is the text the model read, and an exported trajectory shows it.
- `Approvals::guard` with `Guard::PlanFirst` holds a conversation, and the agents it starts, to looking around until the person has read a plan: the approval desk refuses file writes, saved facts and proposed settings, and asks about every shell command and every tool it doesn't know, whatever the mode. `Question::guard`, `GuardChanged`, `DecidedBy::PlanFirst` and `Verdict::RefusedBeforeThePlan` say so. `Guard::EachChange` refuses nothing and asks about every change. A conversation that goes on after going back is held to the same, and `Approvals::held_to` says to what.
- `tools::present_plan::PresentPlan` gives a conversation the tool its model shows the plan with. The person's yes ends the guard and the work goes on in the same turn; a no with words is what to change.
- A chat session takes `session::asked::GuardChat`, says in `View::guard` what holds, and tells the model with each message that a plan comes first.
- `acton-ai chat` shows you a plan before the model changes anything: press Shift+Tab or enter `/plan`. `y` lets it begin, `a` lets it begin and asks before each change, and Tab says what should be different. When the model writes its plan as an answer, `/go` agrees to it.
- `View::plan_in_answer` says whether the last answer is where the plan is.
- `approval::refusal::is_plan_first` recognises the reason of a call that was refused before the plan.
- `ProposalAnswered::saying_next`: what the person writes with their no to a proposed setting, for a front end that adds it to the running turn as their next message. The asker gets the words back without keys, in a `SaidWithNo`, before the tool's call has its result.
- `Goes::IntoThisTurn` for a message in a `MessageQueue` that answers what the running turn itself asked: it goes in ahead of all that waits. `MessageQueue::hand_in_answers` hands in nothing else, and `MessageQueue::stopped` drops such a message when the turn was stopped.
- `PersonSaid::NotAsked` and `DecidedBy::Tool`, for a question to the person that the tool stopped by a rule of its own.
- `session::note::Ending::CutOff`, `Note::so_far_at` and `BrokeOff::CutOff`: a turn whose program ended while it ran. Older versions read it as an answer nobody knows the end of.
- `OpenedChat::unsaved`: how many messages of an opened chat the store does not hold yet.
- `SessionTurn::replacing_the_note`: a turn's note can be saved again and takes the place of the one before.
- `SkillRegistry::all`, `offered` and `starts`, with `skills::OfferedSkill` and `skills::Starts`, say which skills there are, which of them ask first, which complete what a person is typing, and what a typed line starts. Every front end can use them, so that all offer the same skills.
- `mention::copied` and `mention::copied_pixels` make a picture from the clipboard one that a message can hold: BMP, TIFF and bare pixels become PNG, and the others go as they are. `NotCopied` says why one can't go. `mention::measures` says how large a picture is, and `mention::small` makes a small version to show.
- `mention::COPIED`, the name of a picture that has none.
- The feature `pictures`, on by default. It brings the crate `image`. A build with `--no-default-features` and without it has none of the functions above, and still takes pictures from files.
- `input::chats_searched` says which other chats a search for an earlier message looks through: the project's and those of no project, the one used last first, `CHATS_SEARCHED` (50) at most.
- `input::sent_in` gives what the person sent in the rows of a saved chat, the way they would type it.
- `OpenTyped::went_on_from` and `OpenTyped::sent_before`: what a conversation with no typed messages yet begins with. It begins with the first that has any: the conversation it went on from, the file given with `starting_with`, and the messages sent before.
- `ActonAI::look_at_skills` reads the folders of `skill_folders` again while the runtime runs, and `skills::SkillsChanged` is broadcast when something is different. `SkillRegistry::changes_since` says what, as `skills::SkillChanges`. A file is read only when it is not the one that was read before.
- `acton-ai chat`: Tab at the question about a setting the model proposes says no and lets you write what it should do instead, at the pinned screen and the line prompt. It works as for a tool call and a plan.
- `ActonAI::end_for_this_run` and the message `EndForThisRun` end what was changed about a setting for this run, so that it is again what it was before and is no longer listed as `ThisRun`. Where that loosens something, such as a spend cap lowered for this run, a person's word is asked for, and the model and the program are refused.
- `ActonAIBuilder::config_file_is_only_read` is for a program that starts on a configuration file it must never write to. The values are listed as the file's, `next` says what the next start has, and edits to the file are followed. Settings can be changed for this run only. `SettingsList::only_read` names the file.
- `session::row::What::SkillsChanged` and `memory::note::Noted::SkillsChanged` hold a `skills::SkillsTold`: the text the model read about skills that came, changed or went, with their names. `session::view::Without::Skills` says that nobody could look at the skill folders in time.
- Ctrl+V in the chat sends the picture on the clipboard with your next message. It stands above the box until then, and Ctrl+Z takes it out. `/paste` does the same, also at the line prompt. It needs the feature `pictures`, which is on by default. A build without it says that it can't read the clipboard.
- `Session::cut_off` and `Close::as_the_program_ends` close a chat because its program has to end. The turn that runs ends as `Ending::CutOff`, with the answer so far.

### Behavior

- A model's call to correct or forget a fact is refused, without a question, when the fact was changed since the model read it or is gone. The model is shown what it says now.
- An interactive chat shows a project's `AGENTS.md` and asks before the model gets it, and asks again when the file changes. `chat -m`, piped input, `run-job` and `eval` use the files without a question, as before.
- The model's file tools refuse the folder your answers are kept in. In a home folder, a shell command can still reach it.
- `acton-ai session delete` removes the records of the session's turns too. They stayed on the disk before.
- For an Anthropic provider whose prices leave the cache rates out, a spending cap counts tokens written to the cache at 1.25 times the input rate and tokens read from it at a tenth. Both were counted at the input rate, so written tokens now use up a cap faster and read tokens slower.
- A run record shows the reasoning that was sent back to a model, on the
  message it went with: its text, and for entries only the provider can read,
  as on a ChatGPT plan, how many there were and their size. A record used to
  leave it out without saying so. Providers without a `reasoning_field` are
  sent no reasoning, as before.
- `acton-ai chat` no longer replaces a key that is only a word made up for a server on your machine, or a well-known placeholder such as `lm-studio` or `not-needed` for one on your network, in saved chats and run records. A search service's key is now taken out of saved chats too, as it was from records.
- A plain no still stands for the rest of the turn. After a no with words the
  person is asked again if the model sends the same call, since it may have done
  what they asked first.
- A level that a model is known to lack is refused by name, with the levels it takes: at launch for a provider's own setting, before the request is sent for a prompt's. A model that takes no effort at all starts and is sent none, and a fallback model is sent the highest level it has below the configured one. A launch notice says so for both.
- An Ollama provider sends the level by its own name. `minimal` was sent as `low`.
- An Anthropic provider that sets `reasoning_effort` now reasons at that level, which uses output tokens it did not use before.
- A configuration with a price that is below zero or is not a number is refused
  with the reason. Before, such a price counted as nothing, and a cap in dollars
  let everything past.
- While a cap in dollars counts what a provider uses, a price for it that goes
  down or is taken away waits for the person's typed word, like a higher cap,
  and is refused when a program sends it. The same use would otherwise count
  for less and the cap would let more through. A higher price, a first price,
  and any price without such a cap change as before.
- A runtime started from a configuration file follows edits to it while it
  runs. Caps, prices, context windows, the summaries policy, round limits,
  reasoning effort, temperature and a stricter approval mode are taken within a
  few seconds. An edit that loosens something is never taken this way. Pass
  `follow_config_file(false)` to keep a run as it was started. The commands
  of `acton-ai` pass it, but for a chat with a person in it.
- In `acton-ai chat`, a message typed while the model works now goes in at the next step, once the tool calls that are running have returned. Before, it waited for the end of the turn. A `!` or `/` command still does.
- `/case`, `/again` and `acton-ai case` refuse a turn that took in a message while it ran, and say why.
- `approval::outcome` gives the reason of a call that an approval hook refused without the words "the approval hook refused this call". The model still reads them.
- A reply that Anthropic reports as not fitting its schema is discarded and the request is sent again, up to twice. Such a reply was taken as the finished answer. Each one is billed and counted.
- An Anthropic provider that sets a response format now sends it, so answers come back as JSON where they came back as prose.
- The records of the runs that `/again` makes are kept under the limit of `record_chat_max_mb`, counted apart from the turn records. They were never removed before. The oldest go first, those from earlier versions included, and the chat says how many went.
- `acton-ai session delete` removes the records of the runs that `/again` made of the session's turns.
- Deleting a session stops the runs of its turns that are out in the same runtime.
- The file tools can open `.github`, `.gitignore`, `.gitattributes`,
  `.gitmodules`, `.env.example`, `.env.sample`, `.env.template`, and names
  with two dots in them such as `[...slug].tsx`. They used to refuse any path
  with `.git`, `.env` or `..` anywhere in its text. Now they compare whole
  names, in any case. `.git`, a bare repository such as `library.git`, `..`
  as a step, and names of secrets such as `.env`, `.envrc`, `prod.env` and
  `.env.local` stay refused. The files listed after an `@` follow the same
  rule.
- OpenAI is asked not to keep conversations sent over the Responses API (`store: false`).
- When OpenAI refuses a key you set in `extra_body`, the error adds that `api = "chat-completions"` may be what the key needs.
- The configuration in a record, `meta.config.effective`, is what was in force when its turn began. It includes each change a running program follows, such as a window set with `/settings`, and leaves out one that waits for the next start.
- The setup code covers the context window a turn was held to when the server or the model's name decided it, and a round limit that a prompt set for itself. The code of a record from an earlier version stays as it was.
- `acton-ai chat` copies each file before `write_file` or `edit_file` changes
  it, to `kept/` beside the session database: at most 200 MB for all chats, no
  file over 5 MB. `session delete` removes a session's copies.
- The setup code of a turn covers such a window. The code of a conversation without one stays as it was.
- The model's file tools can no longer change your `config.toml`, the desktop app's, or the file given with `--config`, in chats and in jobs. They can still read them.
- Where the system keeps no command out of a folder, as on macOS or with the sandbox off, a chat started in your home folder asks about every shell command, also before you have signed in with ChatGPT. An "always" given then would have covered a sign-in made later in the same chat. Jobs are not affected.
- A chat or job whose folder is inside a folder the command keeps its own files in can work on the files there, and says at the start that it can. Before, its file tools refused everything. The sign-ins, your answers to a project's files and your settings stay closed to the file tools there. The sandbox closes only the sign-ins to a shell command.
- `chat -m` and a piped `chat` save a turn with its tool calls and their results, as the interactive chat does, so the next message can build on them. `--no-tool-history` and `keep_tool_rounds = false` turn that off.
- A `chat -m` whose turn fails leaves its message in the session, with the tool work that was done. It left nothing. The same message sent again is answered where it stands, and is not added twice. Another message follows the unanswered one.
- An answer that failed holds the messages of a `MessageQueue` that wait at that time. One that is written later goes when nothing runs, ahead of those that are held. After `hold`, one that is written later still waits with the others.
- `TryAgain` that is sent to a `ChatSession` while a choice waits is done once the choice is made. When a move to another provider is refused, it is dropped.
- A model with no skills in a chat is not offered `list_skills` and `activate_skill`, unless skill paths were given.
- The default instructions have that rule in every chat whose model may propose settings. Without it, a model that had worked with files promised to think harder and proposed nothing.
- Nobody is asked to allow a call whose arguments alone show that it cannot work: an `edit_file` with the same old and new text, a command, URL or search that is missing or malformed, or a call that a tool's own `validate_args` refuses. The model gets the tool's answer at once and can correct itself. Before, the call was put to the person, and failed after their yes. An approval hook no longer hears of such calls either.
- `SIGTERM` ends an interactive `chat` within five seconds, with exit code 143, and the answer so far is saved. Before, the chat stayed open and took no more messages. Other commands finish their turn first, as before. An application built on the library does the same with `Session::cut_off`, or with `Close::as_the_program_ends` as a message.

### Fixed

- `ActonAI::launch` no longer prints "Warning: journald logging
  initialization failed" to stderr when the application has already
  installed a tracing subscriber. It leaves that subscriber alone, silently,
  and never writes to stderr itself.
- Stopping a shell command stops everything it started. A turn stopped with
  Esc or Ctrl+C, a command out of time and a dropped `execute` future ended
  only the process they had started, with and without the sandbox. The
  command itself, its children and what it had put in the background ran on
  and kept changing files. All of it ends now: the process group on Unix, on
  Linux also descendants in groups of their own, such as those of `timeout`,
  and a job object on Windows. A command that finishes keeps what it left
  running in the background. A daemon that left its group and its parent is
  still out of reach, and so is everything on Unix when acton-ai itself is
  killed with `SIGKILL`.
- Ctrl+C ends `run-job`, `eval`, `heartbeat`, `serve` and a single-message
  `chat` with exit code 130 and stops the command they were running.
  Closing the terminal does the same for these and for the interactive chat,
  with exit code 129, unless acton-ai was started with `nohup`. Without the
  sandbox a command now has a process group of its own, so a host that
  embeds `BashTool` and is ended by a signal has to call the new
  `acton_sandbox::stop_all` before it exits, as the CLI does, to stop a
  command that is running.
- `bash` without the sandbox no longer hangs until its time limit when a
  command fills its error output before it closes its standard output.
- A `Conversation` that was compacted no longer pays for a summary on every
  later turn. The prompt loop summarized the older messages and the
  conversation kept all of them, so each turn after the first summary
  crossed the threshold again and summarized the whole history again, a
  little more each time. Thirty turns in a test made 21 summaries and now
  make 5. The conversation now holds the summary in place of what it covers.
  `Conversation::history()` can therefore get shorter after a turn, and the
  records on a response from a conversation count what each summary replaced
  in the conversation's history.
- A resumed `chat` session holds what it held when it was left. It used to
  load every message ever saved, the summarized ones included, and pay for a
  summary on its first turn. `persistence::save_compaction` saves a summary
  with the number of messages it replaced, in the new nullable column
  `messages.elided_prefix` (schema version 5, added in place), and
  `persistence::load_conversation_history` applies them.
  `load_conversation_messages` still returns every message.
  `memory::adopt_summary` applies one summary to a history.
- The first request of a session survives every summary. The user's
  messages carried under `memory::KEPT_REQUESTS_NOTICE` are now set apart
  by a line of `---`, so the next summary can keep the first and drop the
  oldest of the rest. They read back as one message before, and were dropped
  together once they outgrew their share.
- A later summary no longer loses what an earlier one held. In a trial with
  a small local model, a job that read 45 logs through four summaries wrote
  5 rows: each summary took the place of the one before it, and the model
  wrote up only what was new. An earlier summary now stays in the
  conversation word for word, and the new one is added after it under
  `memory::BRIEFING_CONTINUES`. The model is shown the earlier summary whole,
  in a part of its own, where the 6,000-character limit on a transcript
  entry no longer cuts it. Once the summaries take more than a third of the
  budget the model is asked for one in their place, and the answer is taken
  only when it holds at least half of their names and figures
  (`memory::carries`). One that does not is added after them instead, until
  they reach half the budget. `CompactionPlan::earlier_briefing_after` says
  which of these a pass did.
- A wrong API key is reported as one. OpenAI answers a wrong key with HTTP
  401 and an error whose type is `invalid_request_error`, so it was logged
  as "invalid request ... check request parameters", and the run failed with
  "the request failed; see provider logs for details". Both built-in clients
  now treat HTTP 401 as `LLMErrorKind::AuthenticationFailed` whatever the
  body says, and the run fails with the provider named: `provider 'openai':
  the API key was refused; check the key this provider is configured with`.
  The key that was sent is taken out of the server's message before it is
  logged.
- `--json` output from `chat` and `run-job`, and `status`, count cached input.
  They reported only `input_tokens`, which leaves out what the provider's
  prompt cache served, so a turn that reused a long prompt looked as if it
  had sent a fraction of it. `cache_read_tokens` and `cache_creation_tokens`
  are now beside it, and the plain `status` line names them when they are
  not zero.
- An error about a flag or a file named on the command line no longer points
  at the config file. `session delete` without `--force`, `case`, `eval` with
  a dataset it cannot read, `init`, `audit` and others were reported as
  `configuration error: ...` with a hint listing where `acton-ai.toml` is
  looked for. They now say only what is wrong. The exit code, 4, and the
  `configuration` kind in `--json` are unchanged. `session delete` without
  `--force` prints one error, not two.
- In `chat`, the line for a `grep` or `glob` call shows the pattern and then
  the path. It showed only the path when one was given.
- A command the CLI tells you to run next names the binary as it was
  started. A copy installed as `acton-ai-dev` said `Resume with: acton-ai
  chat --session ...` on leaving a chat, which is a different install with
  its own sessions. The same goes for `Next:` after `init`, `Run it with:`
  after `case`, and the hints on errors.
- A file search no longer holds up a run for minutes. `glob` and `grep` walked
  everything under their directory on one thread with no time limit, so one
  search started in a home directory took over four minutes. Both now walk
  with several threads. They leave out what
  `.gitignore` excludes, following each nested repository's own rules, and
  directories tagged as caches, such as Cargo's `target`. They stop after 20
  seconds and return what they found. The result says when files were left out
  or time ran out, and the model can set `include_ignored` to search ignored
  files.
- Ctrl+C stops a running `glob` or `grep`. The prompt came back before, but
  the search carried on reading the disk behind it.
- `grep` honours braces in its `glob` argument. The tool offered
  `*.{ts,tsx}` as an example, and that pattern matched nothing. A pattern with
  a slash, such as `src/**/*.rs`, now matches the path below the search
  directory, and an invalid pattern is an error.
- `**` in a `glob` pattern no longer goes through links to directories. Name
  the link in the pattern, as in `link/**/*.rs`, to search behind it.
- A tool call that is cut off, as when a reply reaches its token limit, no
  longer ends the run. The model is told what happened and gets another round.
- A note acton-ai adds during a run, such as the one about a rejected tool
  call, no longer takes the place of the user's request when the history is
  trimmed.
- Several commands started at the same moment no longer fail with
  "database is locked". Every connection to the session database now waits
  its turn for up to 30 seconds, the schema is set up in one transaction, and
  a database that is already set up is opened without writing to it. A
  database another process kept busy for longer is reported as busy, and no
  longer as possibly corrupted.
- A run that went well no longer ends with `Message delivery failed` on
  stderr. The turn supervisor could send itself a message after its mailbox
  had closed.
- In the interactive chat, text pasted with line breaks is one message. It
  was sent line by line, each line as its own message. Alt+Enter and Ctrl+J
  start a new line, and Tab completes a slash command.
- In the interactive chat, a turn that fails at the provider is reported and
  the session stays open; `/retry` sends the message again. It used to end
  the session.
- A line that names a command to run next, such as "Resume with:" when a
  chat ends, names the program its user types when a launcher starts the
  binary under another name. The launcher sets `ACTON_AI_PROGRAM_NAME`. A
  script named `acton-ai-dev` that runs a binary called `acton-ai` was told
  to resume with `acton-ai`, which is another install.
- The note a first project chat prints about the earlier shared chat points
  at the session of no project that was used last, whatever it is called.
  It only looked for `main`, so someone who had set `default_session` and
  removed it was told nothing. With several such sessions it names the
  latest and says how to list the rest.
- The memory tools tell the model two things a live model got wrong. A
  habit or preference the user states, such as "I always test with cargo
  nextest here", is worth saving. A correction replaces the whole fact, so
  it has to keep every part that still holds, and one fact holds one thing.
  The cost of memory per request is unchanged.
- The approval question for `memory_update` names the two texts `fact was`
  and `fact will be`. It showed the old one as "the fact now reads" above
  the new one, which could be taken for the new text. The memory tools also
  tell the model never to say something is noted or remembered unless a
  memory tool saved it: a live model said "I've noted that" and saved
  nothing. That sentence takes the four definitions from about 450 tokens
  to about 460.
- The approval question for `memory_forget` and `memory_update` shows what
  the fact says now. It showed only the id the model gave, which does not
  tell a person what they are agreeing to remove or replace.
- The "truncated conversation history" warning is only logged when the
  history has outgrown the context window. It also fired when a cancelled
  turn's unanswered question was left out of a request.
- Closing a session, checkpoint, memory or accounting database closed the same
  SQLite connection twice, the second time on memory already freed. The bug
  was in libsql 0.9 and is fixed in 0.10.0, which acton-ai now uses.
- A long run no longer loses its own task. Once tool calls filled the context
  window, trimming dropped the user's request and the system prompt as the
  oldest messages, and the model carried on without either. The newest user
  message is now always kept, and the default strategy is
  `keep-system-and-recent`, which keeps the system prompt too.
- A session no longer loses what it was first asked once you go on with a
  short message such as "continue". Trimming kept only the newest user
  message, so the request it referred to was dropped as the oldest. Your
  earlier messages are now kept ahead of the model's turns and tool output,
  in up to a quarter of the budget, under a line that tells the model the
  replies between them were dropped.
- The context estimate counts the name and arguments of tool calls. A model
  that wrote files sent twice its context budget without any trimming, since
  only the text of each message was counted.
- The context estimate counts the tool definitions sent with every request.
  They came out of the model's window and not out of the budget, so a run
  with many tools could send more than the window held.
- `eval` keeps cached input. Each trial and the summary in `results.json`
  now carry `cache_read_tokens` and `cache_creation_tokens` beside
  `input_tokens`, which counts uncached input only, and the tokens line
  names them when there were any. A provider that cached most of the prompt
  made a run look far smaller than it was.
- A cost or budget under $0.0001 is shown to six places. `eval`, `status`,
  the budget errors and budget warnings printed it as `$0.0000`, which reads
  as free.
- The multi-agent example fetches population figures from the World Bank.
  The restcountries.com v3.1 API it used has been retired and answers every
  request with an error. Its token counts, and the one in the multi-agent
  guide, now include cached input.
- MCP servers reached by URL and telemetry export work on a system without CA
  certificates, such as a slim container image. They use Mozilla's
  certificates there, as the model clients do. Before, no such MCP server
  connected, and a run with telemetry on crashed at startup, both even over
  plain HTTP.
- The audit trail starts on exFAT and FAT32, which have no hard links
  ([#19](https://github.com/Govcraft/acton-ai/issues/19)). The trail's
  identity is still never written partially and never replaces another. On a
  filesystem that can neither hard-link nor rename without replacing, such as
  FAT32 through an older FUSE driver, `acton_audit::write_trail_id` relies on the
  caller holding the trail lock for the second promise. The runtime does.
- `grep` and `glob` stay inside the directory they are confined to. `grep`
  read through symlinks that pointed outside it and searched files under
  `.git`. `glob` followed an absolute pattern or one with `..` out of it.
- `write_file` refuses a symlink whose target does not exist. It created the
  target wherever the link pointed.
- A shell command the model runs no longer inherits the API keys the runtime
  calls its providers with. With the sandbox off, `env` printed them into the
  conversation. The CLI also replaces those keys with `[redacted]` wherever
  they appear in a run record or trajectory.
- A trajectory keeps every tool result when a model gives two calls in one
  reply the same id. The first result was shown for both.
- On Linux a sandboxed command can no longer truncate a file outside its
  directories, or move one across them. The kernel rules asked for the first
  version of Landlock only.
- `acton-ai config` and the run record remove credentials from URLs, MCP
  server arguments and `extra_body` fields, as well as the fields they
  already covered. In MCP server arguments that includes a header such as
  `Authorization: Bearer VALUE`, a nested `--env=API_KEY=VALUE`, short flags
  such as `--pass VALUE`, and a token in a URL's path. A long value of
  letters and digits mixed together is removed wherever it stands.
- Keys typed or pasted before an approval question appears no longer answer
  it. A large paste could leave part of itself waiting in the terminal, and
  its next character was read as the answer.
- A file tool refuses a symlink that points at a denied file, such as a link
  named `notes.txt` to `.env` or to `.git/config`. Denied patterns were
  checked only in the path as written.
- File tools work in a workspace whose own path contains `.git`, `.env` or
  `..`, such as `/srv/site.github.io`. Every path under it was refused, and
  `grep` and `glob` returned nothing without saying why. Denied patterns are
  now looked for inside the workspace only.
- `run-job --session` opens the session's database before the model is
  called. With a database that could not be opened, the run was paid for
  first, and `--json` printed the answer and then an error object. An
  exchange that cannot be saved after the answer is now reported in
  `session_error` in the same object.
- Tools reach the model in the same order on every run. Built-in, MCP and
  skill tools were kept in unordered maps, so two runs with the same seed
  sent different prompts and a provider's prompt cache could not hit. They
  are now offered in name order.
- A run record's `sampling` shows the settings set on the provider as well as
  those set on the prompt. It was empty when the seed and temperature came
  from the provider's config.
- An Ollama model is no longer loaded with another context window than the
  one the history is trimmed to when its server answers after the launch
  stopped waiting. The launch waits 75 seconds for the server to settle a
  window and then starts with 8192 tokens. The server's late answer used to
  be named on every request all the same, so a model could be loaded with
  16,384 tokens while the history was cut to 8192. The provider is now told
  the size the session starts with (`llm::HoldWindow`), every request names
  it, and the launch says which size is in use.
- `web_fetch` no longer panics on a page with a character wider than one
  byte straight after a `<`, such as `<·`.
- A chat's setup code no longer changes at midnight. The date line at the
  end of the system prompt is left out of the code's `system prompt` part.
- On Unix the session database is created readable by its owner only
  (`0600`), and so are its `-wal` and `-shm` files, the chat's log and the
  file of what you typed. They took the mode the umask left, so a database
  beside a config in `/tmp` or in a listable home folder let every other
  account read whole chats and saved facts. A database, log or history file
  that is already there and is yours loses what it gave the group and
  others the next time it is opened. Folders acton-ai makes for these and
  for turn records are `0700`; a folder that was already there is not
  changed.
- A rate limit on a ChatGPT plan is waited out when the refusal carries an
  error code, such as `rate_limit_exceeded`. Only a 429 with no code was,
  and the rest failed the turn at once. A plan that has run out and an
  account with nothing left are still not retried.
- `/retry` after a turn that failed or was stopped no longer keeps the
  message twice. The failed turn leaves the message in the chat without an
  answer, and sending it again added a second copy to the conversation and
  the database, so `/history` and a chat taken up again showed it asked
  twice. It is now answered where it stands, however often it has to be
  sent, also when the turn that answers it makes a summary. Library:
  `TurnOptions::again()` sends a message again in place of the same
  message left unanswered at the end of a `Conversation`'s history.
- Shutting a runtime down from two handles at the same moment no longer
  leaves one of them waiting for ever: the turn supervisor answered only
  the last to ask that it go quiet.
- A session database that another process keeps busy is now reported as
  busy by every command and query, with the note that the database is
  intact and the command can be run again. Only saving a turn, opening a
  project's chat and setting the database up said so before; the rest
  failed with "database is locked".
- On Unix a new spend ledger, audit trail, clock journal lock and session
  lock file is created readable by its owner only (`0600`), and the folders
  made for them are `0700`. An audit trail that is already there keeps the
  mode it has, since a log collector may be meant to read it; a spend
  ledger that is already there and is yours loses what it gave the group
  and others.
- A tool call you decline now tells the model that the call changed nothing
  and that it should say so if it had already claimed otherwise. A model often
  announces "I've saved that" before the approval question comes up, and a
  "no" left that sentence standing.
- `memory_update` tells the model when a correction changed a fact's text
  and kept its tags, so a tag that named the old text can be replaced.
- `edit_file` answers an edit whose old and new text are the same
  differently when the model sends it again: it says how many times the
  edit has been refused, shows the lines as the file has them, and says
  what a change would need.
- `edit_file` and `write_file` refuse, once, a text that ends with the
  start of the tool's next argument (`...</td>,old_string:`), which is what
  a call that ran two arguments together leaves and used to be written to
  the file. The refusal quotes the ending; the same call sent again is
  applied, and an edit whose `old_string` ends the same way is never
  refused.
- `edit_file` no longer names a "closest" line that has nothing to do with
  a long `old_string`: long texts must be more alike than short ones to be
  called close, and it says that nothing in the file is close otherwise.
- A change to a session's settings is no longer left waiting when the
  session's store does not answer: after five seconds it is reported as
  lasting until the chat closes.
- The chat's status row said "asks before changes" while a
  `[tool_policy] allow` list was in force and nobody was asked. It now says
  that listed tools run without asking.
- A sign-in cancelled, or out of time, while its code was being exchanged
  was saved all the same: the app said nobody was signed in and the next
  start was signed in. Nothing is saved now, the tokens OpenAI issued are
  revoked, and cancelling returns at once. Tokens that fail a check after
  the exchange are revoked too.
- Two sign-in tests failed outside Linux and under load, with nothing wrong
  in the product. One looked for the saved sign-in where only Linux keeps
  it, and so signed in to the machine's own folder on Windows and macOS.
  The other expected a freed port to stay free, while every sign-in asks
  for the same port first.
- A run with an MCP server configured no longer ends with "Message delivery failed ... mcpsupervisor ... Recipient channel is closed". The servers are stopped through their supervisor before the supervisor itself stops, at shutdown and after a launch that failed. `McpTools::stop` is there for servers launched on a runtime of your own.
- `web_fetch`: a page that came back as a few hundred characters asking
  for JavaScript was reported as read. An HTML page with fewer than 1,000
  readable characters is now `nearly_empty` when they ask for JavaScript
  or are under a hundredth of the download, and the note says not to
  answer as if the page had been read.
- In the chat, a quoted line that wraps keeps its bar on every row, so a long quote reads as one quote. A quote's bar or a list's mark is no longer left alone on a row when the first word is too long for it.
- Ctrl+C while `/case` asks the model for a check now skips the proposal. It
  was taken as the first of the two presses that leave the chat.
- A chat turn that was stopped is saved with the tool work it had done, and `/retry` after it answers the message where it stands.
- A second `/again` on the same turn overwrote the records of the first. Each
  now keeps its own folder, `again/<turn id>/<again id>/records`.
- A second check of your own for the same turn (`/case {…}`) was refused with
  "the id … is used twice", and `/again` used it all the same. It is now kept
  as a second case under the same name with a number after it, and `/again`
  uses a check only once it is kept.
- A search service's answer over 8 MB is refused instead of read into memory, and `web_fetch` stops downloading at its 5 MB limit.
- A run whose ChatGPT sign-in ends while it is going exits 10, `sign_in_required`, and points at `login chatgpt`, as a run that finds nobody signed in does. It used to exit 5 as a provider failure.
- `ActonAIBuilder` is `Sync` again, as it was in 0.42.
- A sign-in made while a runtime runs is protected like one made before it started. A runtime that can sign someone in makes the sign-in folder at launch, so the sandbox keeps commands out of it from the start, and without a sandbox the launch refuses or `shell_needs_asking()` is true before anyone has signed in.
- `write_file` and `edit_file` say why when the system refuses a write beside a folder that holds a sign-in, as the shell does. They used to answer "Permission denied (os error 13)" alone.
- The size limit on turn records (`record_chat_max_mb`) no longer removes the records of a chat that is open in another terminal. Each chat holds a lock on an `open.lock` file in its conversation's folder while it is open, and a folder whose lock is held is left alone. The lock ends with the chat, however it ends.
- A request the provider reports no usage for is counted by estimate, one
  token for every three bytes sent and received. Without a ledger file such
  a request counted as nothing, so a cap in tokens or in dollars on a
  server that sends no usage never filled. The estimate is marked:
  `UsageReport.estimated`, `UsageSnapshot.estimated_requests`,
  `ProviderUsage.estimated_requests`, `SpendSoFar.estimated`, and `about`
  before the amount in the chat's status row.
- A chat that was opened and closed without a turn no longer leaves an
  empty conversation folder, with only its `open.lock`, among the turn
  records.
- A settings change is announced as `ConfigChanged` before its caller is answered, so a caller that then flushes the broker finds every listener has heard of it.
- A `web_search` query made only of `site:` terms is refused with advice instead of being sent and answered with HTTP 400.
- A chat that starts with nobody signed in, in a terminal without the chat screen, names `acton-ai login chatgpt`. It said to type `/login`, which that terminal does not take.
- The first-run screen fits a window eight rows high again with its fifth provider.
- A saved settings change is written only if the configuration file, read again under its lock, is still the text the change was judged against. A file another process changed in between is judged again as it is.
- The pinned chat keeps its formatting and colours when the error stream is redirected (`acton-ai chat 2>log`): it judges colours from stdout, the terminal it draws on. `NO_COLOR`, `CLICOLOR` and `CLICOLOR_FORCE` still decide first, and what goes to the redirected error stream stays plain.
- The estimate of a request's size counts the reasoning handed back to a ChatGPT plan, so a long turn with many tool rounds is trimmed when it should be.
- `/case keep` and `case --dataset` print the `eval` command that works. For a
  chat turn that called a tool which waits for your yes, such as a command,
  the printed command now ends with `--approval auto`; copied as it was
  before, the case failed because `eval` refused the tool.
- The configuration keeper refuses a value its own settings list would not offer, whoever asks: a number outside the entry's range, a value that is not one of its choices, the wrong type, and any value for a setting whose kind is `Fixed`. A temperature of 5 was accepted and written before. The refusal says what the setting takes.
- The time you take to answer a setting the model proposed no longer counts against `tool_timeout_secs`.
- `ConfirmChange` and `SettingsOutcome::Held` print their ticket with `{:?}` and neither the word, what was typed, nor the sentences shown with it.
- A tool call the person declined is not asked about twice in one turn. A model that is told no often sends the very same call again at once. The turn now remembers the calls the person declined: the same tool with the same arguments is refused without asking again until the person's next message, and the model is told they were not asked. A different call is asked about as usual. This holds for every front end whose approval hook answers a person's no with `approval::refusal::declined`. A hook that refuses for another reason is asked every time, as before.
- The chat's `acton_settings` tool gives the model a command the chat takes. For a setting that is read when a chat starts, a change that loosens something ends in `--save`, as in `/settings sandbox off --save`. The tool's description now tells the model to propose any change the person asks about, since the tool either asks them or gives the command to type, and after a no the model is told to say that the person declined.
- A change that waits for a typed word no longer says it is saved before the word is typed: "Once you confirm, it is saved for your next chat. This chat keeps what it started with."
- In a chat, `/login` and `/logout` start only on the bare command. Given anything after it, `--help` included, each now says in one line what it does and that it takes nothing, where it used to sign in or out.
- A running provider that names its context window on every request, as an `ollama` provider does, keeps the window in use when it is asked for a size its model cannot have. It used to name none from then on, and the server went back to its own default and cut what did not fit without saying so.
- In a chat, `/clear`, `/history`, `/retry`, `/receipt` and `/exit` act only when nothing follows them. Before, `/clear --help` cleared the conversation and `/exit please` left the chat. With anything after it, the command does nothing and one line says what it does. `/help NAME` shows the help.
- The description of the chat's settings tool names the settings a model can ask to change: reasoning effort, temperature and provider. Without the names, a local model asked to lower its temperature did not call the tool.
- **A project's `AGENTS.md` that links to a file outside the project is no longer read.** The CLI adds these files to the system prompt without a question, so a cloned repository could have a private file's text sent to the provider. A link that stays inside the checkout works, and your own `~/.agents/AGENTS.md` may link anywhere.
- An approval question shows every character a person could not see. `approval::make_safe` let empty letters such as U+3164, variation selectors and annotation marks through, so a call could hold more than the question showed. Each is now shown as `�`. The emoji mark U+FE0F stays where it makes a visible difference, as in `⚠️`. The reason of a settings proposal, tool names, tool lines, plan steps and `acton-ai memory` listings follow the same rule, and plan steps in the classic prompt can no longer send escape codes to the terminal.
- `/again` sends each run the request the turn sent. The runs used the default system prompt and no temperature, whatever the chat was given with `--system`, `--temperature`, `/settings` or its config, so they could differ from the turn for that reason alone. The system prompt, the model settings and the limit on tool rounds now come from the turn's record, and the screen says when the record lacks one of them. The prompt includes the project facts the turn was told; the runs still have no memory tool.
- `heartbeat` and `serve` no longer warn about an `AGENTS.md` that was left out. Scheduled entries do not use those files.
- `web_fetch` no longer reaches this machine or a private network by a roundabout way. It compared the host's text, so a name that led to a private address, `http://[::1]/`, a cloud machine's metadata address or a redirect to any of them passed. It now judges the addresses it connects to, on every redirect too. Public hosts such as `172.200.1.1` and `10.example.com` are no longer refused. Behind a proxy, which looks names up itself, a name that leads to a private address is the proxy's to refuse.
- A fact with a character that draws nothing is refused, like one with a control character.
- When `web_fetch` refuses a localhost or private address, the message to the model no longer ends with "check the input arguments", which hinted at another try after saying that none would help.
- The memory store clears empty lock files of sessions that do not exist when it starts. A name that was looked up and never saved used to leave one behind.
- A saved chat that began with a `!` command was listed by the text around the command's record. `SessionSummary::opening` is now the person's first question, or the first command when they asked nothing.
- `write_file` refuses a folder that tools are kept out of, such as the one for a ChatGPT sign-in, also before that folder exists. It used to create the folder and write in it when the workspace held it.
- `/receipt` in a chat that is taken up again says which calls you allowed or refused. It knew that only while the chat of the turn was open.
- A turn record has the settings the turn ran under. It had those the chat was started with, so a context window or provider limit changed with `/settings` was missing.
- An MCP server that hangs while it starts can be stopped. Its program used to
  go on, and the runtime waited for it when shutting down.
- `acton-ai chat` saved a provider key as it was when a message held it and the turn used no tool, for example after `!env`. The keys and sign-in tokens the run knows are now replaced with `[redacted]` in every message it saves, and in the summary of a long chat. The model still sees them while the chat is open: what `!` prints goes with your next message. A chat saved by an earlier version keeps what it holds. To remove it, delete the session with `acton-ai session delete NAME`.
- Tokens written to Anthropic's cache were priced at the input rate when no rate was set, below what Anthropic charges, so a spending cap could be passed.
- In the chat, deleting part of a message brought back with Up and pressing Up
  again no longer loses the edit. Down brings it back.
- After `/retry`, a turn that made a summary could save the tool work of the earlier try a second time.
- A request that was sent and never finished is counted by estimate and marked
  as one. A request cancelled before the provider answered, stopped while the
  model had only reasoned, timed out or cut off used to count as nothing, so
  the cost shown was too low and a cap without a ledger file let more through.
  An empty answer without usage is counted the same way. A request the
  provider refused, or that never left, is still not counted.
- With a ledger, a request under way when its provider stops is charged what
  was set aside for it. It used to be given back.
- With a ledger, a request that still waits for a rate limit when the runtime
  stops costs nothing. It used to be charged in full when the file was next
  opened.
- The file tools no longer read or change the file that says which projects' own settings you agreed to. With your home folder as the workspace, `write_file` could write a line there without a question where calls are approved unasked, and a later run would have taken it for your yes. A shell command can still reach the file from there, so start in a project folder.
- A cap in dollars set while a runtime runs is no longer refused over a
  provider that the program gave a price with `ActonAIBuilder::pricing`.
- `acton-ai session delete` removes the messages typed in the session, which the up arrow brings back. They stayed on the disk before.
- Two sessions of the same name, in two configurations, no longer share the messages the up arrow offers. Each session keeps its own in `typed/`, beside the session database. A session's file starts as a copy of the shared one from earlier versions, which is left as it is. `session delete` says where that file is.
- The documentation of `memory forget --erase` names everything that can still hold the text: the session's messages, the records of its turns and the messages typed in it.
- Claude's thinking blocks go back to it with their signatures while a turn runs its tools, each where it stood in the reply, as Anthropic's API asks. They were dropped. When the service refuses one, the request is sent once more without any and a warning is logged. They are kept in memory for the turn and written nowhere.
- A section written on one line, such as
  `pricing = { input_per_mtok = 3.0, output_per_mtok = 15.0 }`, can be changed
  with the settings, and stays on its line.
- A run record holds what the model that served a request was sent, also when
  a rate limit moved the request to the provider's `fallback_model`. It used
  to show the main model's reasoning, which the fallback model is not sent.
- A provider's `fallback_model` gets back the reasoning it wrote itself on an
  earlier request of the turn.
- The runs of `/again` start with `[audit]` or `[introspection]` on. The chat holds the audit trail and the socket, so no run could start. Each run has an audit trail of its own, beside its record.
- `/again` says when the turn was sent an image, which the runs are not.
- The reason `settings_file_differences()` gives for a file with a mistake in
  it no longer quotes the line, which could hold a key.
- A provider key, a search service's key or a ChatGPT token in a project memory fact is saved as `[redacted]`, whoever saves the fact. Facts are told to later chats and to other applications. `acton-ai memory add` and `memory edit` save nothing when the settings that name your keys can't be read.
- In `acton-ai chat`, the words a model wrote just before a tool call could be printed below the call.
- `extract`, schema-checked jobs and proposal jobs work on Claude Fable 5.1 and 5.2 and on Opus and Sonnet 5.5 and 5.6. These refuse a request that forces a tool call, so the request for the answer failed. They are now asked for the same arguments through Anthropic's structured outputs, and the reply is read as the call.
- After `/model`, `/settings` listed and changed the price and the token cap of
  the provider the chat had left. It now has those of the one it is on.
- `config::from_str` no longer quotes the faulty line of a file that is not
  TOML, which could hold a key. It gives the line's number.
- `/settings` and the library's list show a spend cap below a cent as it was
  set. `0.005` read as `$0.01`.
- A turn whose save got no answer from the session store is sent once more, and is never saved twice.
- A lower price for a provider waits for the person's word also when the cap in
  dollars that counts it was set with `ActonAIBuilder::budget` or is shared with
  another runtime. It was saved without a word, and the same use then counted
  for less against that cap from the next start.
- Regional OpenAI addresses such as `eu.api.openai.com` get the context window sizes and effort levels of OpenAI's models.
- The debug output of the OpenAI client no longer contains the API key.
- A setting that was changed while a turn ran was written into that turn's record, as if the turn had run under it.
- `meta.provider` named the runtime's default provider, also for a conversation that had moved to another one.
- A run that is stopped after a tool call, because the model repeats itself or
  its rounds run out, no longer logs "Message delivery failed" as an error at
  its end. The run itself ended as it should before too.
- In a chat, setting a provider's token cap lets a cap in dollars be set right
  after it. The chat went on saying that the provider had no price.
- `extract`, schema-checked jobs and proposal jobs no longer fail on the newest Claude models when Anthropic answers "Schema is too complex for compilation". The request is sent once more with the tool offered, and the model decides whether to call it. A response format you set yourself is never dropped: that error still reaches you.
- The command's file tools can no longer read or change the session database,
  the shared memory file, turn records, the records of `/again`, or typed
  messages. They could where the workspace held them, as in a chat started in
  the home folder. A shell command still can.
- A project's own `acton-ai.toml` can no longer set `[cli] record_chat_max_mb`
  without the person's agreement. The limit counts the chats of all projects,
  so a cloned repository could have old records of the others deleted.
- A picture that the chat's model does not take no longer makes the provider refuse every later message.
- When a provider refuses a request because its model takes no images, the error says so. A llama.cpp server's refusal read "the provider failed on its side; sending again may work".
- In the `@` list, Enter goes to the message after two seconds when nothing answers for the files.
- `ConfigReloaded` is broadcast when an edit is taken back, when a file that
  could not be used is good again, and when a person takes a held value in the
  program itself. A front end that showed a notice was not told when to take it
  down.
- `acton-ai login chatgpt` no longer overwrites a provider called `chatgpt-plan-2` when `chatgpt`, `chatgpt-plan` and `chatgpt-plan-2` all use something else. The new provider takes the next free name.
- A picture named in a message that waits for the model's next step is read once. On a slow disk it was read again at every step, and the chat said each time that it was not sent.
- A test case no longer keeps a key you put in its check or its name. `/case {"contains": "..."}` and `acton-ai case --expect` cleaned the question and what was said before it, and wrote the check and the name as they were. A check or a name that holds a key of a configured provider or search service, or a ChatGPT sign-in token, is now refused, and the refusal says which of the two it is without repeating the value. In the library, `CaseOptions::without_secrets` does this with the new `CaseErrorKind::SecretInTheCheck` and `SecretInTheName`.
- A check the model proposes for a case is refused before you see it when it holds such a key (`SuggestionErrorKind::HoldsASecret`).
- The file behind the chat's Up key no longer holds your keys and sign-in tokens. It kept every line as you typed it. They are now replaced with `[redacted]` in the file, as they are in saved messages, and Up still brings back what you typed while the chat is open. Lines an earlier version wrote stay as they are, and so does the `history` folder in acton-ai's data folder (`~/.local/share/acton-ai` on Linux).
- `session::note::latest` knows where a chat was sent last when its last message was added to a running turn.
- A message that was added to a turn whose note does not count it is drawn as part of that turn's answer.
- The model's tools can no longer read the desktop app's saved ChatGPT sign-in. The command kept them out of its own sign-in only, so a shell command could read the other one from any folder, and in a home folder so could the file tools. With `ACTON_AI_CHATGPT_DIR` set, the usual folder now stays closed too. This holds for `chat`, `run-job`, `eval` and `serve`.
- An MCP server that does not start no longer has its whole address shown. The
  error, the log and the notice named the user name, password, path and query,
  so a key in the address was printed. They name the scheme, host and port now,
  and give the cause in a plain sentence, without the names of Rust types.
  `acton_mcp::why_request_failed` words a failed request the same way.
- Deleting a session deletes the records of the runs `/again` made in it, which hold what was said. They were kept under an ID that is new each time a session is opened, so the deletion did not find them.
- The approval desk is told by the launch itself when every shell command has to be asked about. An application no longer has to pass that on from `shell_needs_asking` to `Approvals::ask_each_time`.
- The list of settings has the row for that cap also when the only provider on
  the sign-in was added by the program and is not in the file.
- An error from a connected MCP server no longer shows the password, the keys in
  the address or the token it was reached with, when the server repeats them. A
  connector of your own can do the same with `McpConnector::without_keys`.
- A command whose front end's actor stops is reported as stopped to whoever owns it. Until now nobody heard of its end.
- An account whose credit is used up or whose spending limit is reached is reported at once instead of being tried again. OpenAI's newer codes for it (`credit_balance_exhausted`, `project_spend_limit_exceeded` and others) and Anthropic's monthly cap were taken for a passing rate limit.
- A model that OpenAI does not know, or does not let the key use, is reported as that and not as an invalid request.
- An Esc pressed in the instant `/login` showed "Esc cancels" was lost, and the sign-in went on waiting.
- `/again` runs a turn that came after tool calls. It refused such a turn, which in a coding chat is nearly every one.
- A request to Anthropic that carries earlier tool calls and has no tools of its own now names the tools that were called, and says that none can be called. Another client reports that the service refuses such a request without them. Not tried with a real key.
- A job's input reaches the model as it is. With a `message_template`, a parameter was also filled in inside the input: `{{lang}}` in a customer's text became the value of `--param lang=...`, in `run-job` and in `eval`. The template is now read once, and nothing is looked for inside what was put in, a parameter's value included.

  **Comparing eval results:** a case is sent something else than before when its input, or the value of one of its params, holds the name of a param in double braces. Run the baseline again for a dataset with such cases before you compare with it. All other cases are sent the same text.
- The audit trail names a chat by the same conversation ID as the session database and the turn records. The command gave the chat a new ID each time it was opened, so entries of one chat could not be matched to its session.
- In the earlier tool calls a case holds, a number or a list under a name like `password` or `api_keys` is taken out too, not only a text.
- `eval` says "1 trial was not sent all of the case's history", where it said "1 trials were".
- A provider that was restarted while it was asked for its models no longer
  leaves the lists that wait for it open. It is given up on after 20 seconds.
- Starting `KeptFiles` no longer removes the copies of a conversation whose session is not saved yet. Copies without a session go once nothing was kept there for a day.
- On Windows, a path of another computer, such as `\\host\share\file`, is refused before anything looks at it, unless the tools work in a folder on that share. Until now the file tools refused it only after they had looked, and looking contacts that computer, which may be offered the person's sign-in. So a model could cause that contact with a call of a file tool, and the text of a message could with a picture named after `@`. Other systems are not concerned. This was found by reading the code; it was not tried on Windows.
- `ReadRecord` sent right after a turn ended could give the record as it stood in the middle of the turn. It now waits for the last write.
- `UsageSnapshot::spend_on` marks a provider's figure as estimated or
  incomplete when any model its cap counts is, not only the one in use.
- A question that is stopped while a session still waits for the turn's files ends at once and is not sent.
- A name pasted into the list that `/model` opens is searched for. The line
  break at the end of a paste no longer chooses anything in `/settings`.
- A question that is stopped while a session still waits for the turn's files, memory or instructions stays in the saved chat.
- What is known of an answer, such as its tool calls, is saved also when the model was told of a memory change before the question.
- `ContextAt::of` and `ContextFigures::of` no longer count earlier turns as sent without their tool work when a chat that keeps it has a record in memory only.
- `acton-ai session delete` names the shared file of typed messages from an earlier version also when something else could not be removed.
- A turn on Ollama that runs while the context window is made smaller goes on
  naming the window it began with. Its later requests named the new one, so
  Ollama could cut the start of the conversation without a word.
- A server address or a model's name pasted on the first-run screen is freed
  of characters that cannot be seen. It kept them, and the server was then not
  found.
- `TryAgain` does nothing while an open chat is paused for another model, and `View::retry` offers nothing then. The question went to the model that was being replaced.
- After a turn was stopped while a tool call waited for the person's yes, the next call that needed one was never put to them, and its turn stood still until it was stopped too. The approval desk now drops the question of a stopped turn by itself and asks the next one. An application that takes a `Question` down when its `leash` closes no longer has to send an answer.
- `/settings` no longer lists a choice that the open chat did not take. When the choice was saved, it is listed for the next chat.
- What a person writes with a no, to a tool call or to a setting the model proposed, is now cleaned of every key and token the runtime knows at that moment. Before, the approval desk did not know the tokens of a ChatGPT sign-in, and the settings tool only knew the ones from when it started. Such a token went on to the model and, for a tool call, into the turn's record.
- A change in `/settings` to a chat that has closed is refused at once, instead of being listed as made.
- A setting changed while a runtime runs counts from the very next question. Before, `change_settings` could answer a moment before the runtime used the new context window, round limit, effort, temperature, price, cap or approval mode, and a question sent right then went by the old one.
- `ConfigChanged` is broadcast once the runtime uses the new value, not before.
- A message written after `/model NAME` no longer goes to the old model when the chat does not move, because the name was wrong or its word was not typed. It waits above the input box until you send it. At the line prompt it is not sent, and `↑` brings it back.
- A message sent right after a move to another provider in a `ChatSession` no longer goes to the old one. The chat now sends nothing to a model until it knows whether it can have what was chosen, and it waits five seconds at most. If the move is refused, waiting messages stay in the queue until the person sends them, and `ChatSettings::not_made` says why. `ChatSettings::choosing` is true while a choice waits.
- A turn that runs when the chat moves to another provider no longer takes in messages sent after the move. They go to the new provider once the turn is over.
- An answer names the provider that gave it, also when the chat moved while its question was waiting for the project's instruction files.
- The model no longer reads a key or a sign-in token that a person's own `!` command printed in a chat session. The note about the command was cleaned only when the chat was saved, so `!env` followed by a question sent the runtime's keys to the provider. They are now taken out before the conversation gets the note, also when the chat had to start again while the command ran.
- After going back on both the conversation and the files, `/back` in the chat that goes on offers to undo it, as the chat says. The chat that was set aside can undo it too, and once one of them has, the other no longer offers it.
- A file that `/back` wrote itself no longer counts as changed by somebody else, so going back further takes it along without being asked to.
- A file that you change right after a tool or a command wrote it no longer counts as the tool's work. Going back put the earlier content over such a change without asking. A turn now looks at the file before it goes on, for two seconds at most. When that is not enough, the file counts as changed by somebody else and goes back only when you name it.
- A key in a very long line of a `!` command's output is found wherever the line is cut. The line was cut first and searched for keys afterwards, so the start or the end of a key could reach the model and the saved chat. A sign-in token is long enough that this happened to it nearly always.
- A setting chosen while a chat closes is always answered. A choice that still waited for the configuration was dropped with the chat, and one sent just after it closed could reach an actor that was about to stop, so whoever had asked waited until their own time was up.
- `Session::running` and `Session::handle` give nothing from the moment the chat is over, before `close` returns. When several close the same chat at once, each now returns only when the chat is free to be opened again.
- `/context`, `/case` and `/again` take the turn that just ended, also when its record is still on its way to the disk. For a moment they took the turn before it, so a case could be made from the wrong turn. The same holds for `ReadContext`, `ReadRecord` and `ListRecords` in the library.
- `ReadContext::of` says of a turn that has just begun that it still runs, also before its record has a file.
- `/case` and `/again` say that the turn still runs also when it has only just begun and nothing of it is on disk. They took the turn before it. In the library, `ReadRecord` answers with the new `RecordsErrorKind::JustBegan` then.
- `InstructionFiles` refused an answer that came before its first look, as it
  can right after a restart. The answer now waits for that look.
- A chat session refused to move to a provider that the application had added in code and that is not in the configuration file.
- A message that was sent after an answer that failed, while the chat was moving to another provider or had nobody to ask, stayed in the queue afterwards.
- `chat -m` refuses to take a chat to somebody new also after `run-job --session` kept an exchange in it. That exchange does not say where it went, and the chat then counted as one that had never been anywhere. The last place that is known counts now.
- `NewPlace::knowing` passes over a last answer whose place nobody knows and looks further back, as `new_place` does.
- The record of a turn holds what the person answered to a setting the model proposed. A no was recorded as `approved`, because the tool had been allowed to ask. It is now `refused`, with `answered` as `declined` and the words the person wrote. A proposal that repeats what they just declined is `refused` too. `/receipt` says "refused by you", and a check that a tool ran no longer counts it.
- Going back on files a second time, to a later message than the first time, puts the files back to how they were before that message. The panel promised files that then stayed as they were, and it said of others that they were changed since when only the first going back had changed them. A file that you changed afterwards still stays until you pick it.
- "Keep it quick" no longer makes a model slower. The model could propose `minimal` for a model that did not think at all, which made it start. Such a proposal is not put to the person any more, and the model is told why. Where a server does not show what it does with no effort set, only `none` counts as quicker.
- After an answer was stopped, the model started the old task again together with the next message. It got both questions as one, and not a word of what it had written. The next message now brings along the text of the stopped answer and says that the person stopped it. Asked to go on, the model goes on from there. The same goes for an answer that was being written when the chat was left, and for one that failed partway. `/retry` still starts the question over.
- `/history` lists the text of a stopped answer.
- What the model is told ahead of a question, such as news of the project's memory, was not saved when the same turn made a summary. The chat then came back with a summary that stood for one message too many.
- The chat's bottom row names the provider too when two of them serve a model of the same name.
- In a low window the list of `/sessions` shows at least the chat with the mark.
- Ctrl+U clears what was typed in the list of `/sessions` and in the search with Ctrl+R.
- While you are asked whether to leave a chat, the bottom row names the keys that count there.
- `/history` shows a started skill as the line you typed, without the skill's text.
- The manual says what `/sessions` searches: names, titles, and the start of the first and last message.
- The file tools no longer write to a skill of yours whose folder is in `~/.agents/skills` and whose `SKILL.md` alone is a link.
- The record of a turn says `refused`, answered by `tool`, for a proposed setting that the tool stopped before the person saw it. It said `approved`.
- When the program was killed during an answer, the message and all the model had done were gone, and the chat was not listed as the one used last. The chat now comes back with the message and the calls that had begun, says that the answer was cut off, and `/retry` tries again. The model is told which calls ran or may have partly run.
- A fact names the turn it was saved in without counting the notes in the chat, such as those about commands, as turns.
- When a message was stopped before the model had it, right after another answer had been stopped, the model was never told what that answer had said.
- When a message was added while the model worked and the answer was then stopped, the model was told the whole text again, also the part it still had.
- The built-in file tools no longer write to a skill of the person's whose folder is linked into `~/.agents/skills` and whose `SKILL.md` is a link as well. When a skill's `SKILL.md` is refused, the answer says how to have it changed: start in the folder that the file itself is in.
- In `acton-ai chat`, going on with another chat says so when the way of approving calls that was set for the last one cannot be set back, instead of keeping it without a word.
- Closing the terminal of an interactive `chat` lost the text of the answer being written. The chat now saves it, at the line prompt too, and says that it was cut off when it is opened again.

### Changed

- **Changed behaviour:** input a provider reads from its cache or writes to
  it is priced at the input rate when `[providers.NAME.pricing]` gives it no
  rate of its own. It was priced as free, so spend read low and a `[budget]`
  cap could be passed unseen with a provider that caches, llama.cpp's server
  and OpenAI among them. A rate that is written is used as written, and
  `cache_read_per_mtok = 0` keeps cached input free. The amount set aside
  before a request uses the same rule. A provider that charges more than the
  input rate to write to its cache still needs `cache_creation_per_mtok`. A
  provider with no prices stays unpriced. `ModelPricing::from_dollars_per_mtok`
  sets both cache rates to the input rate. See
  [Upgrading to 0.44](docs/src/app/docs/upgrading-to-0-44/page.md#prices-of-cached-input).
- `/receipt` counts everything the model was sent as `in` and names the part
  read from a cache: `23,480 in (21,172 from cache) · 310 out`. It showed
  only the part that was not cached, which read as a far smaller prompt.
- A session that is open in another process is refused when it is asked for
  by name: `chat --session NAME`, `run-job --session NAME` and `session
  delete NAME` say that it is open in another terminal instead of writing
  into it. Before, two processes could mix their turns in one history.
  Chats started at the same moment in a project with no chat used to share
  one session and now each get their own.
- The session database is at schema version 8, which lets a project have
  more than one chat. No table or column changed, and the upgrade happens on
  first use. **Do not use an older `acton-ai` on a database this version
  has opened.** An older version knows nothing of the lock that keeps a
  session to one terminal, so it writes into a session that is open
  elsewhere, and it expects one chat for a project. When a project has two
  chats, an older version stops at startup with a schema error that names
  `sessions.project`. Otherwise it runs as before.
- Two saves to the configuration file made at the same moment, from two
  chats or two `settings set` commands, now take turns, so neither is lost.
  A save waits up to three seconds for another to finish and is then
  refused with nothing changed.
- **Breaking:** `StreamToken` has a new field, `turn_id`, and is
  `#[non_exhaustive]`. Handlers that read `text` are unchanged. Code that
  builds one calls `StreamToken::new(turn_id, text)`.
- The command line runs on a thread with an 8 MiB stack on every platform.
- **Breaking:** `ProviderType::ollama()` returns the new
  `ProviderType::Ollama` variant, and `ProviderConfig::ollama` and
  `ActonAIBuilder::ollama_at` build the client for Ollama's own API. Its
  default address is `http://localhost:11434`, without `/v1`. An address
  written with a trailing `/v1` names the same server, so existing
  configurations keep working against Ollama. A `type = "ollama"` provider
  pointed at a server that is not Ollama, such as llama.cpp or LM Studio, no
  longer launches: the error names `type = "openai-compatible"` with the
  server's `/v1` address, which is the configuration for it. Use the same
  configuration to keep reaching Ollama through its OpenAI-compatible
  endpoint.
- Launching with an Ollama provider now loads the model, where it used to
  only read its size, and may load it a second time with a larger window.
  The model then takes more memory than at the server's default: about 5.1
  GiB where it took 3.3 for `qwen3:4b`.
- The interactive chat starts with the name in block letters two rows high,
  "ACTON" in the violet of the website's logo, with an empty row above and
  below them in a window of at least 16 rows. The facts under it are the
  same as before, set as `session dev (resumed, 46 msg) · provider gemma`
  and `~/code/app · approval ask · sandbox on · AGENTS.md`, and move to the
  next row where the window is too narrow for them. A window under about 35
  columns gets the name in ordinary letters, and so does `TERM=dumb`, with
  nothing outside ASCII. With `NO_COLOR` the banner and the line that says
  how to resume a session are now shown without colours; before, they were
  left out.
- `LLMStreamEnd` has a new field, `failure_reason`: what the caller of a turn
  may be told about a failed round, in the runtime's own words. It is set for
  a refused API key and `None` otherwise. Code that builds an `LLMStreamEnd`
  with a struct literal has to add it.
- A failed request says why. `failure_reason` is now set for every kind of
  failure a provider can answer with, and a run or a chat turn ends with it
  where it used to end with "the request failed; see provider logs for
  details": a model the provider does not know, access refused, an account
  out of credit, a request larger than the model accepts, a request the
  provider calls invalid, a rate limit that waiting did not clear, a provider
  that cannot be reached or does not answer in time, a server error with its
  HTTP status, an overloaded model, a connection lost mid-answer, a reply
  that cannot be read, and a provider paused after repeated failures. The
  words are the runtime's own. The server's reply is read only to tell a
  request that is too large from one that is otherwise invalid, and goes to
  the log, never into the reason.
  - In the chat, a failure longer than one row wraps under its own text.
- The interactive chat keeps its input box at the bottom of the terminal, with
  a status row under it. Output stays ordinary terminal scrollback.
  - The box is on the last rows of the window from the first moment and
    stays there, with the conversation ending right above it. What was on
    the terminal when the chat started is kept: it moves down to meet the
    box, or up into the scrollback when the window is full. Leaving the
    chat puts the shell's prompt right under the conversation.
  - Answers are shown formatted as they stream, without their markdown
    marks: headings, bold, italics, inline code, links with their address,
    lists, task boxes, quotes, code blocks and tables. A table is laid out
    in columns when it ends, or one row at a time when the window is too
    narrow for it. Text is styled as it arrives and nothing already shown
    is redrawn. `--render` is no longer needed for this; it only matters at
    the line prompt. With colours off (`NO_COLOR`, or output that is not a
    terminal) the answer is shown as the model wrote it.
  - The box takes keys while the model works. Enter during a turn queues the
    message for when the turn ends, and Up takes the last queued one back.
  - The status row says what the turn is doing now (waiting for the model,
    writing, running a named tool, waiting for your answer), for how long,
    and when nothing has arrived from the model for a while. Esc or Ctrl+C
    stops the turn. Ctrl+C on an empty box, twice, leaves.
  - Each tool call is one line, shown while it runs and printed when it
    ends with a few words on how it went: the lines read, the files or
    matches found, the bytes written, the lines added and removed. An edit
    shows its diff under the line, with line numbers. A shell command shows
    the start and the end of its output. A path inside the workspace is
    shown without the workspace. A finished turn ends with its tool calls,
    time and tokens.
  - A question about a file edit shows the lines that go and the lines that
    come, and one about a new file shows the lines it writes, instead of the
    raw arguments. Every other argument is still listed. An edit you
    approved this way is not drawn a second time under its result, unless
    the question could only show part of it. A line longer than 400
    characters is cut in the middle and says how much is left out.
  - A shell command's output is shown in the colours the command printed.
    Only its colours and text styles are carried over, written by the chat
    itself. Everything else a command can send a terminal (cursor moves,
    clearing the screen, the window title, links, clipboard writes) is left
    out whole, where it used to show as stray characters. The question
    before a command still shows the command's text exactly.
  - Code blocks are coloured by language as they arrive, when the fence
    names one: Rust, Python, JavaScript and TypeScript, Go, C and C++, the
    Java family, Ruby, SQL, shell, JSON, YAML, TOML and diffs. Headings of
    the first two levels, list marks and table headers take the accent
    colour. Every colour is one of the terminal's own sixteen, so the theme
    decides how they look on a light or a dark background, and `NO_COLOR`
    turns them all off.
  - Ctrl+O opens the whole output of a command over the window, and Esc,
    `q` or Ctrl+O again gives the window back as it was. Under a command's
    line the chat still shows only the first and last rows of a long
    output, and the row that stands for the rest now names the key:
    `… 21 more lines · ctrl+o shows all`. The view scrolls with the arrows,
    the mouse wheel, Space and `b`, `g` and `G`; the left and right arrows
    turn to the outputs of earlier commands, the last twenty of which are
    kept; `p` prints the output in full into the chat, where the terminal
    can search and copy it. A long diff and a long text result open the
    same way. The view is drawn on the terminal's other screen, so the
    chat's own lines, the terminal's scrolling and selecting text are not
    touched, and a turn that is running goes on underneath. A question
    that needs an answer closes the view. Ctrl+O pressed right behind an
    answer to a question takes the answer back, as any other key does. The
    kept outputs share four megabytes of text: the oldest go first, and the
    newest stays whatever its size.
  - The prompt mark and the dot an answer opens with are the violet of
    the name in the banner, on a terminal that says it has 256 colours.
    On one with sixteen they stay cyan, and `NO_COLOR` turns both off.
    Everything else keeps the terminal's own colours.
  - An OpenAI account that is out of quota now fails at once. The API
    answers it like a rate limit (HTTP 429, `insufficient_quota`), so the
    request used to be waited out and sent again before it failed with
    "the account may be out of quota". It is now sent once and the error
    says the account has no quota left and to check its plan and billing.
    Library: `LLMErrorKind::QuotaExhausted`, `LLMError::quota_exhausted`;
    it counts as account state, so the provider's health is not marked
    down for it.
  - With `NO_COLOR` the model is now told how the chat shows things too:
    its answers as plain text, and only the first and last lines of a
    command's long output until the person presses Ctrl+O. It used to be
    told nothing there, and would say "as shown above" about lines the
    screen had left out.
  - The line prompt (`ACTON_AI_CHAT_UI=classic`, `TERM=dumb`) no longer
    passes a model's instructions to the terminal on: a code that clears
    the window, moves the cursor or renames the window is left out of an
    answer, also when it arrives cut in two, and the text stays. A piped
    run and `--message` still print the answer as the model wrote it.
  - While a local server loads the model, and when the model ended up
    with a smaller context window than asked for, the chat says so in a
    plain dim line above its banner. It used to show as a raw log line
    with a timestamp. A run with nobody at the terminal still gets the
    log line.
  - A first run asks which model to use instead of refusing to start. With
    no configuration file and no Anthropic key, `acton-ai chat` in a
    terminal lists what the machine has (an Ollama server and its models,
    and whether the Anthropic and OpenAI keys are set) and takes the address
    of any other server that speaks OpenAI's API. The arrow keys choose,
    Enter selects, Esc goes back or leaves. The answer is written to
    `./acton-ai.toml` or, for every project, to the configuration
    directory, and the chat starts with it. A key is never written, a file
    that exists is never changed, and a server someone types the address
    of is asked for its models without a key. An Ollama server that is not
    running or has no models is said so on the question, and Enter looks
    again. A run with nobody to ask (piped, `--message`, `--json`,
    `--config`, `--provider`, the classic prompt) gets the same error as
    before. See [First run](docs/reference/cli.md#first-run).
  - Colour codes a model writes into its answer are shown as colours, in a
    code block, a paragraph or a table cell, where they used to show as
    stray characters. They are read as a command's output is: colours and
    text styles only, written by the chat itself, and every other
    instruction to the terminal is left out whole. A code still arriving is
    held back until it is whole, a colour left on ends with its code block
    or paragraph, and a block with colours of its own is not coloured by
    language as well. A code written out as text, such as `\033[34m`, is
    left as written. With `NO_COLOR` the codes are left out and the text
    stays.
  - The chat starts on an empty window. What was on the screen is moved
    into the terminal's scrollback, not erased, and is a scroll away. Piped
    and `--json` runs and the line prompt are sent nothing.
  - The model is told, in an interactive chat on this screen only, that its
    answers are formatted, that command output keeps its colours, that the
    person sees only the first and last lines of output longer than five
    lines, and that colour codes in a code block are shown as colours. The
    note is added on each run and is not stored with the session, and a
    piped or `--json` run is sent the prompt unchanged.
  - The chat says so, once a turn, when the model's context is full and
    older parts of the conversation are left out of what it is sent. It says
    when older messages were replaced by a summary, and the status row reads
    `Summarizing older messages` while that summary is being written.
  - The context figure on the status row is measured against the room the
    conversation really has: the model's window less its reply, its tools
    and its system prompt. It reads `context full` when the conversation is
    larger than that. It used to compare the last request with the whole
    window, and read 66% while tool results were already being left out.
  - When a turn is stopped, a tool that had started says `stopped` and one
    that was still waiting for an answer says `not run`.
  - A plan the model sends again without changes is not printed again.
  - The model no longer ends the chat. When it calls `exit_conversation`
    its goodbye is shown and the chat stays open; Ctrl+D, `/exit` or Ctrl+C
    twice leaves. A single message (`-m` or piped) is unchanged.
  - An approval question is answered with one key from the same screen. The
    key counts only when the keyboard was quiet before it and stays quiet
    after it, so a message being typed as the question appears does not
    answer it. "Always" waits a second before it counts. Enter after the
    key confirms it at once.
  - When a turn fails, messages still queued are not sent into the same
    failure. They wait until a turn works or you press Enter on the empty
    box.
  - Log lines no longer print into the chat. They go to
    `<data dir>/acton-ai/logs/chat.log`, and the chat says on its way out
    when there were any.
  - A terminal that cannot move its cursor (`TERM=dumb`), and
    `ACTON_AI_CHAT_UI=classic`, keep the line prompt. Piped input, `-m` and
    `--json` are unchanged.
- **Breaking:** `LLMStreamToolResult` has a new public field, `output`: what
  the tool returned, as the model receives it, or `None` when the call failed
  or never ran. Code that builds the struct by naming its fields has to add
  it. It is not redacted, so it is for the person's own screen and not for a
  log.
- `edit_file` returns a unified diff in `diff`: only the lines that changed,
  three lines around each place, and `@@` headers that say where. It used to
  compare the files line by line, so one added line marked every line after
  it as changed.
- `edit_file` spends at most half a second working out its diff. Past that
  the diff is coarser, and still correct.
- **Breaking:** An empty final answer no longer counts as a finished turn.
  When the model ends its turn with no text and no tool call, it is asked to
  answer, up to twice. If it still says nothing, the turn fails with the new
  `ActonAIErrorKind::EmptyAnswer`, and the CLI exits with code 7,
  `no_answer`. Such a run used to exit 0 with an empty line on stdout. A turn
  that records a structured answer is not affected.
- `ActonAIDefaults` has a new public field, `max_repeated_rounds`. Update
  exhaustive Rust literals of it.
- A small context window is divided so that work fits in it. A window under
  16,384 tokens holds back a quarter for the reply, and no less than 2048
  tokens or half of itself (`memory::reply_reserve`). It held back half
  before, which left a model loaded with 8192 tokens about 1,700 for the
  conversation once the built-in tools and the system prompt were in. Each
  request now asks for a reply no longer than its own prompt leaves room
  for, up to the provider's `max_tokens`, so the `max_tokens` a provider
  receives can be lower than the one configured. A window of 16,384 tokens or
  more is divided as before, unless `max_tokens` is more than a quarter of it.
- The newest tool result is cut to fit when it is larger than the room left,
  and no longer replaced whole. The model gets its start and its end, with a
  line between them that says how many characters were left out and how to
  read a smaller piece. A small model that was told only that the output was
  dropped made the same call again, round after round. Older results that no
  longer fit are still replaced by the line that says so.
- A model whose window is assumed logs the small-window warning in place of
  the one that began "could not learn this model's context window".
- Auto-compaction is on by default for each provider whose context window
  size is known and is at least 32,000 tokens
  (`memory::AUTO_COMPACT_MIN_WINDOW`). A history that reaches 80% of the
  budget has its older part summarized by one extra request to the same
  provider, which is billed and counts against a budget. It stays off for a
  smaller window and for a model left on the 8192-token fallback, where it
  would run every few rounds. `auto_compact = false` under `[context]` or
  `ActonAIBuilder::without_compaction()` refuses it, and `auto_compact = true`
  asks for it everywhere. `compact_threshold` and `keep_recent_turns` now
  apply without `auto_compact`. `ActonAI::compaction_for` reports the policy
  for a provider.
- A compaction no longer leaves the user's request to the summary. The
  request a turn is working on is carried word for word in the summary
  message, under `memory::KEPT_REQUESTS_NOTICE`, through every later summary,
  and the user's earlier messages are carried in up to a quarter of the
  budget. `CompactionRecord.summary` holds that whole text, so a stored
  session keeps the same words; `CompactionPlan::kept_requests` and
  `CompactionPlan::briefing` expose the parts.
- A compaction pass is skipped when it could fold less than a quarter of the
  budget, and the history is trimmed instead. This stops a summary from being
  paid for on every round when a long request and the kept exchanges fill
  most of the window.
- **Breaking:** The functions in `memory` that take a `libsql::Connection` or
  `libsql::Database` take the one from libsql 0.10. Update your own `libsql`
  dependency to 0.10 with this release.
- **Breaking:** The CLI confines its file and shell tools to the workspace,
  which is the current directory unless `--workspace` names another. They
  could previously also reach the system temp directory.
- **Breaking:** The CLI runs shell commands and file writes in the process
  sandbox by default, starting in the workspace. On Linux the kernel refuses
  writes outside it. Files a sandboxed command creates now stay in the
  workspace; they were previously lost with a throwaway directory. Commands
  no longer see environment variables outside a short list, so provider API
  keys are not in their environment. Add a `[sandbox]` section to set your
  own limits. On Windows the sandbox stays off unless a `[sandbox]` section
  turns it on, because it has not been tested there.
- **Breaking:** The CLI asks before running `bash`, `write_file`, `edit_file`,
  `web_fetch` and any MCP or custom tool in an interactive chat. `run-job`,
  `heartbeat` and one-shot `chat` refuse those tools instead. To run them,
  list them in the job's `tools`, add an `allow` list under `[tool_policy]`,
  or pass `--approval auto`.
- **Breaking:** Persistence functions that read SQLite's `datetime('now')`
  take the time as an `EventTime` argument: `save_agent_state`,
  `touch_session`, `create_heartbeat_entry`, `list_due_entries`,
  `list_entries_for_session`, `update_entry_after_run` and `save_checkpoint`.
- Audit records, checkpoints, session activity and heartbeat reports take
  their timestamps from the runtime's `TimeSource`.
  `MemoryStore::spawn_with_time_source` and `AuditLog::spawn_with_time_source`
  do the same for a store or log started by hand. The run record, stored
  memories and SQLite's default `created_at` columns still read the wall
  clock.
- `ActonAIErrorKind` adds `Clock`.
- **Breaking:** `CliRuntime::new` and the `execute` functions of `chat`,
  `run-job` and `heartbeat` take the run's trust settings as a new argument.
- `grep` skips everything under a hidden directory, one whose name starts
  with `.`, such as `.github` or `.cache`. It skipped hidden files before,
  but searched ordinary files inside hidden directories. To search one, name
  it in `path`. A name containing `.git` or `.env` is still refused.
- A CLI run with no provider configured now says to run `acton-ai init`.
- **Breaking:** `ToolInvocation`, which the approval hook receives, has two new
  fields, `agent` and `delegated_by`. Code that builds one by hand must set
  them; a hook that only reads it is unaffected.
- **Breaking:** `AgentConfig` has a new field, `delegates`. Build a config
  with `AgentConfig::new` rather than a struct literal.
- **Breaking:** `AuditEntry`, `InvocationRecord` and `TurnRecord` in
  `acton_ai::audit` each have two new fields, `agent` and `delegated_by`.
  Code that builds one by hand must set them, to `None` for a turn no agent
  ran.
- **Behavior change:** An agent now runs an `IncomingTask`. It used to mark
  the task accepted and do nothing. Each task is a model turn, which costs
  what a prompt costs, uses the agent's tools, and ends in a `TaskCompleted`
  or `TaskFailed` broadcast. An agent that is stopping refuses the task with
  `TaskFailed`, and a task with the id of one still running is ignored.
- `examples/multi_agent.rs` now delegates between agents. It used to chain
  three prompts.
- The approval question shows every argument of the call by name. A value
  too long to show keeps its start and its end and says how much is missing.
- **Breaking:** The CLI's exit code says what kind of failure a run had: 4 for
  a wrong config or request, 5 for a provider failure, 6 for a run stopped at
  its tool round limit or spending cap, and 7 for a job that got no
  structured answer. These all exited with 1 before, which now means none of
  the above.
- With `--json`, a failed run prints one JSON object with an `error` on
  stdout. It printed nothing there before.
- **Breaking:** A turn that runs out of tool rounds fails with
  `ActonAIErrorKind::ToolRoundsExceeded`, and a request the only provider
  failed fails with `ActonAIErrorKind::ProviderError`. Both were
  `PromptFailed`. The trace outcome for the first is `tool_rounds_exceeded`.
- **Breaking:** `Message::content` is a `Content`, an ordered list of text and
  image parts, in place of a `String`. Constructors still take text. Read
  text with `Message::text()`. A text-only message serializes as the same
  JSON as before, so stored histories, checkpoints and records read back
  unchanged.
- **Breaking:** `LLMClient::send_request` and `send_streaming_request` take
  one `ClientRequest` in place of four arguments, and
  `send_streaming_request` has a default. `LLMClientResponse` is built with
  `LLMClientResponse::new`. `LLMStreamEvent`, `LLMClientResponse` and
  `ProviderType` are non-exhaustive.
- **Breaking:** `InitLLMProvider` has a `client` field. Pass `None` to build
  the client the configuration describes.
- Trimming history to fit the context window always keeps the newest exchange.
  One that exceeded the budget on its own was dropped, which sent the model
  an empty conversation.
- The sessions database moves to schema version 4, which adds one nullable
  column to `messages`. Existing rows are not changed.
- **Breaking:** Run on acton-reactive 12. Code that uses it alongside
  Acton AI must move to 12 as well. See its
  [upgrade guide](https://govcraft.github.io/acton-reactive/docs/reference/migration-guide).
- **Breaking:** `mcp::launch::spawn_mcp_supervisor` returns a
  `SupervisorHandle`, and `spawn_mcp_server` takes one.
- **Breaking:** The minimum Rust version of `acton-ai` and
  `acton-inference-accounting` is 1.91, up from 1.89.
- **Breaking:** `BudgetDecision` has two new variants, `LedgerUnavailable`
  and `WouldExceed`; `ActonAIErrorKind` has a new variant,
  `BudgetWouldBeExceeded`; and `BudgetFileConfig` has a new field, `ledger`.
- A plain `acton-ai chat` opens the chat of the project it is started in. It
  used to open one session named `main` in every directory, so a
  conversation about one codebase followed you into the next. The project is
  the Git checkout the workspace is part of, so starting in a subdirectory
  finds the same chat, and outside a checkout it is the workspace itself.
  The session is named after the directory, as `api`, or `api-2` when that
  name is taken. Sessions you already have are untouched: `acton-ai chat
  --session main` opens the old shared one, and the first project chat says
  so when `main` has messages in it. `--session`, `ACTON_SESSION` and `[cli]
  default_session` still open the session they name in every directory, so
  set `default_session = "main"` to keep the old behaviour. `session list`
  and `session show` name the project a chat belongs to. The sessions
  database moves to schema version 6, which adds the nullable
  `sessions.project` column; `SessionInfo` has a matching `project` field.
- `InitMemoryStore` is answered. `ask` it and the reply says whether the
  store opened its database, and everything sent after the reply finds the
  store ready. A `send` works as before.
- `OpenProjectSession` asks the `MemoryStore` actor for a project's chat and
  creates it the first time. Requests that arrive together, from one process
  or several, are answered with the same session.
- `chat` saves a turn whole or not at all. The message that was sent, the
  summaries the turn made and the answer used to be written one row at a
  time on the command's own database connection, so a crash or a full disk
  part-way could leave a question in the session without its answer. They
  are now one request to the `MemoryStore` actor and one transaction there,
  and the session is read back through the same actor when a chat starts.
  For embedders, `SaveSessionTurn` saves a `SessionTurn` this way and
  `LoadConversationHistory` returns a conversation as it was left, with each
  summary in place of the messages it covers; `persistence::save_session_turn`
  is the same write for code that holds a connection.
- `launch()` fails with a configuration error when the process sandbox is
  on and `main` has not called
  `tools::sandbox::process::runner::run_if_sandbox_child()`. Such a program
  started its whole application again for every sandboxed tool call. The
  same call is refused when a `SandboxedExecution` is used without a
  runtime. `runner::child_guard_was_called()` reports it.
- `web_fetch` says when a page came back nearly empty. An HTML page of
  2,000 bytes or more that reduces to fewer than 200 readable characters,
  which is what a page drawn by JavaScript looks like to a program, now has
  `success: false`, `nearly_empty: true` and a `note` telling the model that
  fetching it again gives the same result and to search instead. It used to
  be a plain success, and a model fetched the same address again and again.
- The notice `web_search` sends with its results now tells the model that
  excerpts may be out of date, to open the page with `web_fetch` before it
  answers about a version, a price, a date or anything it was asked to read,
  never to say it read a page it did not open, and to give the addresses it
  relied on. When no result has a date, the notice says so. In a live trial
  a model took a version number from an excerpt that was a release behind
  and linked no source.
- A Tavily search now asks for each result's publication date. An ordinary
  Tavily search returned none.
- **Breaking:** `./acton-ai.toml` in the current folder no longer decides
  everything on its own. A cloned repository carries such a file, written
  by somebody else. A project's file may decide the model, sampling,
  limits, context sizes, prompts, jobs, tools to refuse and paths inside
  its own folder. The command line holds everything else back until you
  agree to the file: a `[sandbox]` section, `[tool_policy] allow`,
  `[cli] approval = "auto"`, every MCP server, a provider or `[web_search]`
  address that isn't this machine or a private network, a key that would
  go somewhere new (also the key a provider type falls back to),
  `[telemetry] otlp_endpoint`, a path that leaves the folder, and a
  control socket open to other accounts. `acton-ai chat` in a terminal
  lists them and asks once, and remembers a yes for the text it showed
  until the file changes. Every other command stops before anything runs,
  with exit code 4, and names each setting. In CI, pass
  `--trust-project-config` or set `ACTON_AI_TRUST_PROJECT_CONFIG=1`. A file
  named with `--config` and your own `~/.config/acton-ai/config.toml` are
  not affected, and neither is the library. See
  [A project's own file](docs/reference/cli.md#a-projects-own-file).
- A local MCP server (`command = ...`) is no longer given the environment
  variables that hold the runtime's own keys: a provider's API key and the
  web search key. It used to start with the whole environment, as a shell
  command the model runs once did. A server that needs one of them asks
  for it with `inherit_env = ["VAR"]` in its `[mcp_servers.<name>]` entry
  (`McpServerConfig::with_inherit_env`); a variable set in the entry's
  `env` table is unaffected. When such a server does not start, or its first
  call fails, the error says which variable it was started without and the
  line that gives it back. The launch logs the same at info level and
  offers it to an application (`LaunchEvent::McpNotice`,
  `ActonAI::mcp_launch_notices`). A restarted server is started the same way. See
  [What a local server is given](docs/reference/mcp.md#what-a-local-server-is-given).
- `acton-mcp`: `TransportPlan::Stdio` has a new field, `env_remove`, and
  `McpConnector` a new method with a default, `start_hint`.
- A run on a ChatGPT plan starts in the home folder again, and the saved
  sign-in is protected on every run, whichever model the run uses and
  whether or not anyone is signed in. The file tools refuse the folder it is
  kept in, also through a link, on every system. On Linux the sandboxed
  shell is given everything around that folder and not the folder: started
  in a folder that contains it, a command can read and change what is there
  but cannot list or add to the folders on the way down to it, and a refused
  command is told why. Where no sandbox can hold (it is off, macOS, Windows),
  every shell command there is asked about with no "always", and a run that
  asks nobody does not start. Replaces the refusal to start that PR 115
  added. See [Use your ChatGPT plan](docs/reference/providers.md#use-your-chatgpt-plan).
- A second sign-in to a saved account no longer puts the kept ID token in
  the address it opens (`id_token_hint`). The address is handed to a browser
  opener and can be copied, and OpenAI's documentation makes the hint
  optional. The email is still sent as `login_hint`, so the cost is one
  click on the account chooser.
- The chat's default system prompt mentions `list_skills`, `activate_skill`
  and `exit_conversation` only when the request offers them. It told every
  chat to call `list_skills` in its first turn, also one with no skills. It
  now says to fix a tool call when the error says how and never to repeat
  one unchanged, where it said to stop, and never to claim something was
  checked, saved or done without calling the tool for it. It is no longer
  than before. A session created earlier is sent the new text. A chat's
  setup code changes once because of this. `default_system_prompt` and
  `DefaultPromptTools` are new in the library; a system prompt of your own
  is sent as you wrote it.
- `web_search`: the notice sent with results now tells the model, for a
  version, release, price or date, to open the project's or vendor's own
  page even when no result lists it, to compare dates in the excerpts with
  today's date, and to say when a page fails to open. In a live trial a
  model answered with a version that two excerpts said had been replaced
  the day before.
- `web_fetch`: a result holds only the `content-type`, `last-modified`,
  `location` and `retry-after` headers, and the address the request ended
  at as `url`. It held every header the server sent, which in one run was
  9,000 of a result's 9,500 characters.
- **Database schema 10.** It adds the `turn_notes` table and a `title` column on sessions. `CreateSession` has a new field, `project`: code that builds the message adds `project: None`. From this version on a build refuses a database written by a newer build, with an error that names the file and says to open it with the newer version; nothing in the database is changed. Builds up to schema 9 do not refuse a newer database.
- `web_fetch` returns an HTML page's own content first: its `main` or
  `article` element without menus, footers and side panels, and the whole
  page when that holds under 500 characters. A releases page on GitHub
  opened with 2,000 characters of site menu.
- `web_fetch` returns at most 20,000 characters of text in one call, where
  it returned 120,000. `read: "part"` and `next_start` say when there is
  more. Two release pages cost 9,450 and 13,950 tokens in a live trial.
- `web_search`: the notice sent with results says to search the project's
  own site with `domains`, and again asks for the URLs "in your answer".
- **Project memory: a rule after the facts, and a line when an answer claims a change that was not made.** A chat that can change the project's facts is told, after the list, that only a memory tool changes it, to call the tool first when the user contradicts a listed fact, and never to say something is noted, saved, remembered or updated until the tool has said so. This adds about 50 tokens to each request of such a chat; a job that is only told the facts is not sent it. When an answer says something was noted or saved to memory and the turn changed no fact, the chat prints `project memory was not changed` under it. `memory::claims_a_change_it_did_not_make` and `MEMORY_UNCHANGED_NOTE` are there for other front ends.
- `memory_update` says that the tags were kept also when a new text came with the same tags as before, so the model can drop a tag that named the old text.
- A call the person declined tells the model to say that they declined it, not that it could not do it.
- `acton-ai config` and `acton-ai settings` work in a folder whose
  `acton-ai.toml` you have not agreed to. They show the settings without
  the held ones and then name each held setting and what it would do. With
  `--json` that list is `held_back`. `settings set` and `settings unset`
  still stop until you agree.
- A check that `/case` proposes no longer demands the tools a turn only
  looked around with. `list_directory`, `glob`, `update_plan` and the skill
  tools are taken out of a proposal's `tools_called` whatever the model
  replied, and the model is asked to name a tool only when the answer cannot
  be trusted without it. A run that opens the right file directly now passes
  the same case as one that listed the folder first. A check you write
  yourself is kept as written.
- A dollar budget beside a ChatGPT plan with no token cap still does not launch, and the message now says to add a token cap and shows the lines to write. A provider with a token cap no longer needs prices or `allow_unpriced` beside a dollar cap.
- `acton-inference-accounting`: `BudgetDecision` gains `TokensSpent` and `TokensWouldExceed`, `SpendRecord` gains `charged_tokens`, `SpendHold` gains `bound_tokens` and `BudgetStatus` gains `provider_tokens`. Code that matches every decision or builds these records by hand needs the new arms and fields.
- A budget's ledger file moves to layout 2 when it is opened, which adds two columns and keeps every row. The change is one transaction, so a process that dies partway leaves the file at its old layout. A build from before this change refuses a layout 2 file.
- The chat's `/settings` saves through the runtime's configuration keeper, the one writer of the file, instead of writing it itself.
- `LLMRequest` has a new public field, `own_call_ids`. A struct literal needs `own_call_ids: false`.
- `/settings NAME VALUE` in a chat now saves the change to the configuration file, and a chat that can take the value uses it at once. Add `--session` to keep it to the session, as every change was before. A change that loosens safety (`approval auto`, the sandbox off, a higher or no spend cap) stays with the chat unless you add `--save`, `/model NAME` still moves only the session, and `default` for a value the session set itself undoes that and leaves the file alone. The settings panel shows where the highlighted value would be kept.
- The line that confirms a changed setting says why a saved value is not the one in use: the chat was started with another, or a flag or an environment variable comes first.
- **A chat keeps what its tools returned.** A conversation now keeps each turn's tool calls and their results in its history by default, so a later turn can use what an earlier one read or ran. Requests grow by what the tools returned: a turn that read three files of 27 KB together added about 6,900 tokens to each later request. The results may take a quarter of the context window, or `tool_history_tokens` under `[context]`; past that the oldest are replaced by a line saying they were dropped. `acton-ai chat` stores them in the session database, with the keys and sign-in tokens it knows replaced by `[redacted]`. For the earlier behaviour: `keep_tool_rounds = false` under `[context]`, `ActonAIBuilder::keep_tool_rounds(false)`, `ConversationBuilder::keep_tool_rounds(false)` or `chat --no-tool-history`. Agents are unchanged.
- When a request does not fit its context window, what earlier turns' tool calls returned is given up first, then whole earlier tool rounds, and only then what was said.
- A pass rate of 0% or 100% no longer comes with "standard error 0.0
  points", which read as certainty after a handful of runs. `/again` and
  `eval` say instead how far off the true rate can still be: `5 of 5 passed,
  pass rate 100.0% (5 runs: the true rate may be as low as 57%)`, the 95%
  Wilson bound. `eval` counts cases when there are several.
- A failed run of `/again` gives its whole reason, on the lines under the row
  when the row has no room. It was cut short.
- `/again` says that the request a stopped run was in the middle of counts at
  the most it could have cost.
- `web_search` results are smaller: a one-line notice, titles cut at 120 characters, excerpts at 300, page text at 2,500 instead of 4,000. Page text goes to the two newest relevant results when the search asks for the newest.
- The search notice no longer advises the model on which page to open.
- `memory_save` no longer saves a fact that an existing fact of the project already says in other words. It answers with the fact that is there, for the model to correct if the new wording is better. A fact that replaces a word, turns two around, or differs in a number or a negation is a different fact and is saved. `memory add` is unchanged.
- A chat's setup code changes with `chat --no-tool-history`, as it does with `keep_tool_rounds` in config. A chat turn's record says `meta.settings.tool_history`. Every chat's code changes once against records written before this.
- `project memory was not changed` also shows under an answer that claims a change when the turn's only memory call found the fact already saved.
- `ActonAIErrorKind` gains `SignInRequired { provider, reason }`, with `ActonAIError::is_sign_in_required()`, and `LLMStreamEnd` gains `sign_in_required`. A turn on a single provider whose sign-in is missing or has ended fails with the new kind instead of `ProviderError`; in a failover chain the round still passes to the next provider.
- Types that keep growing are now `#[non_exhaustive]`, so that later
  releases can add to them without breaking a build: `Message`,
  `LLMRequest`, `InitLLMProvider`, `CreateSession`, `SessionTurn`,
  `ToolInvocation`, `LLMStreamEnd`, `LLMStreamToolResult`, `AuditEntry`,
  `SessionInfo`, `SessionSummary`, `UsageSummary`, `RunRecord`,
  `RoundRecord`, `BudgetStatus`, `BudgetDecision` and both variants of
  `TransportPlan`. A struct literal of one no longer compiles outside its
  crate; the upgrade guide names the constructor for each.
- `acton_ai::cli`, the command's own code, is hidden from the API
  documentation and documented as carrying no promise between releases.
- `Caller::Person` no longer means that a front end has confirmed a loosening change: the keeper asks for the word itself. A front end that sent such a change in one message now gets `Held` and must send the person's typed word.
- The model and the program are now also refused a job's provider and tools and the introspection socket, as they are everything else a person needs a word for.
- A long page title in the chat's Sources block is cut at 60 characters, so
  the page's address after it stays whole on the line.
- A change in behaviour: a runtime with a ChatGPT provider whose workspace holds the sign-in folder, such as one started in the home folder, with the sandbox off and shell commands unasked, now refuses to launch before anyone has signed in. It used to launch until the first sign-in and refuse from then on. Turn the sandbox on, ask before each command, or start in a project's own folder.
- With the sandbox off and a sign-in outside the workspace, a host that passed `shell_asked_each_time(true)` now also gets a `LaunchEvent::Safeguard`, saying that a command allowed always can read a saved sign-in. `shell_needs_asking()` is unchanged there.
- `UsageSnapshot`, `ProviderUsage`, `ModelUsage`, `SpendSoFar` and
  `UsageReport` are `#[non_exhaustive]`; `UsageReport::new` builds a report.
- A chat you type into starts when its provider uses your ChatGPT plan and nobody is signed in, and says to type `/login`. It used to stop with exit code 10. A one-shot `chat -m`, a job and an eval still stop with it.
- A message that fails in the chat for want of a sign-in names `/login`.
- A case made from a chat's turn that called `web_search` or `latest_release`
  keeps their names in `meta.live_tools`. `case` and `/case` say when the
  case is saved that it will run without them, and `eval` says so in one
  line before the trials when the job does not name them. `/again` names
  the tools the same way. Before, only `web_search` was noticed, and only
  when the case was saved.
- After a person declines a tool call, the model is told that the no was for that one call: any other call is made as usual, and they are asked each time. A model no longer reads one declined command as the tool being off for the rest of the chat.
- A refusal from `approval::refusal` (`declined`, `not_approved`, `unavailable`) reaches the model alone, after "This tool call was not executed." The gate no longer adds "Do not retry it" and "tell the user what you could not do" after it, which contradicted a declined call. A bare reason from a hook of your own is wrapped as before. `refusal::is_whole_message` tells the two apart.
- `refusal::not_approved` says that the call will not run later in the run either.
- The model can no longer change a provider's prices, `defaults.usage_tracking`, `cli.record`, `cli.record_chat`, `cli.record_chat_max_mb` or `persistence.db_path` through the configuration keeper. A program still can.
- A `web_search` for the news is limited to the last week, asks Tavily's news index, and leaves out results dated before that. Results older than a `recency` the model set are left out too.
- Page text in search results is cut at 1,800 characters instead of 2,500.
- A failed `latest_release` call is listed among a turn's sources as "no answer" against the repository's page, not as a page that failed to open.
- `/context` says which tool work the model no longer has, now that a chat
  keeps its tool history. Three rows: tool rounds dropped whole in this
  turn, tool results replaced by a note that their output was dropped
  (their calls are kept), and tool results cut to their start and end. The
  row on earlier turns keeping only their answers is shown only for a chat
  whose tool history is off, read from the turn's record.
- A run record's `rounds[].context.left_out` gains `results_replaced` and
  `rounds_dropped`, left out when zero.
- In the chat, when the model has sent nothing for 45 seconds, the waiting row says so, for how long, and that Esc stops it ("The model has sent nothing for 2m49s · esc stops it"), instead of going on counting like an ordinary wait.
- A value the program started the runtime with over the configuration file's is listed by `list_settings()` with the source `Host` and no `next`, where it read `File` before.
- The configuration keeper refuses a change that would leave a `[budget]` section no runtime starts with: one with no cap in it, or a cap in dollars over a provider that has no prices and no cap in tokens.
- `ActonAI::shutdown_with_usage(limit)` returns `FinalUsage` itself, not a
  `Result`: the usage it read is handed back even when the stop fails.
  `FinalUsage.stopped` holds what `shutdown()` would have returned.
- `Caller::Model` is held to a short list of keys by the configuration keeper, a provider's `reasoning_effort` and `temperature`, where before it could change anything a program may.
- `ActonAI::context_window()` and `ActonAI::context_window_for(provider)` return `Option<ContextWindow>`, their own copy, where they returned a reference. Add `.as_ref()` where a reference is wanted. `ActonAI::compaction()` and `ActonAI::compaction_for(provider)` return `Option<CompactionConfig>` the same way.
- After a second no to a setting the model proposed, every value for that setting is turned away until your next message.
- `latest_release` stops reading a repository's tags after the first 100 when they plainly came highest version first, and says so. A lookup for python/cpython takes 3 requests to GitHub instead of 9.
- The `web_search` notice tells the model to give a result older than a day or two with its date.
- `approval::refusal::declined` ends with "Do not retry this one now. Answer them and wait for their next message." The new `approval::refusal::declined_already` is what the model reads when it sends a declined call again in the same turn, and `approval::refusal::is_declined` tells a person's no from other refusals.
- `UsageSnapshot::spend()` counts what earlier runtimes handed on with
  `spend_carried` whether or not a dollar cap is set. Without a cap it was
  this runtime's own cost only, so an application that carries the count
  saw the figure start again at zero. The figure is priced in one place,
  with this runtime's rates, and is the one a cap is held against.
  `SpendSoFar::unpriced` says when counted tokens belong to a provider
  without a price and are in no dollar figure. `UsageSnapshot` has two new
  fields for it, `counted_microusd` and `unpriced`. `cost`, `totals` and
  `providers` stay the runtime's own, and with nothing carried the figure
  is what it was.
- A checkpointed turn can be resumed under another round limit. `TurnFingerprint::of` no longer covers `max_tool_rounds`: a turn that stopped with `RoundsExhausted` goes on under a higher limit, where it used to fail with `InputsChanged`. A record written before still resumes under the limit it was written with.
- An `AGENTS.md` may be at most 64 KiB (`instructions::MAX_INSTRUCTION_FILE_BYTES`). A larger one is left out whole, as is a pipe, a folder or a file that is not text.
- One `AGENTS.md` that cannot be used no longer loses the others. `AgentInstructions::left_out()` gives each such file with a `LeftOutReason`, and the CLI says in one line which file was left out and why. `AgentInstructions::discover` no longer returns `InstructionsError::ReadFile`.
- **Breaking:** `InstructionLayer` is `#[non_exhaustive]`. Build one with `InstructionLayer::new`.
- An approval question shows `file_path`, `pattern` and `query` before the other arguments, as it does `command`, `path` and `url`.
- The documentation of `SafeDefaults::ask` says that its hook is left out when an `allow` list is in force, and that a hook given to `on_tool_approval` wins over the list.
- Deleting a session removes its lock file, on Linux and macOS.
- Project memory is in a file of its own, `project-memory.db`, beside the sessions database. Facts that a release candidate of 0.43 saved are copied there with their history the first time. `FactStore` answers the messages about facts. See the [upgrade guide](docs/src/app/docs/upgrading-to-0-44/page.md#project-memory).
- `memory forget ID --erase` erases the text from the old copy too, and says so when it can't reach it yet.
- `session` commands stop, as a chat does, when the folder's own `acton-ai.toml` moves the sessions database out of the folder and you have not agreed to it.
- A change to `cli.approval` counts from the next tool call in every running application that uses the desk, not only in the command's chat.
- When nobody is there to answer a question, or they leave before they answer, the model is told that nobody could be asked. It used to read that the call was not approved.
- **Behavior:** the first run refuses a server address with a user name, a password or a query in it, and says why. Such an address used to be shown and written to the file, where a key does not belong.
- **Behavior:** a configuration file that `init` or the first run creates can be read by its owner only.
- **Behavior:** a tool call that waits for a yes is refused without asking when its arguments take more than 200,000 bytes, because nobody could read all of it. The model is told to make smaller calls. Calls that run without a question are not affected.
- **Behavior:** a change the model proposes to a setting is shown in full in the chat. Where a value or the reason takes more than four rows, the question says that it is shortened and Ctrl+O opens all of it.
- **Behavior:** `ProposeSetting::reason` is the whole reason, up to 2,000 characters, and no longer cut at 120. A longer one is refused without asking the person.
- Launch notices and refusals about a folder that tools are kept out of name the folder, and no longer call every such folder a sign-in.
- An interactive `acton-ai chat` opens when an MCP server or a `[skills]` path
  fails, and names what is left out above its banner. Every other command
  still stops with the error.
- A folder inside a skill path that can't be read is passed over, as a file
  is. It used to end the launch.
- `ActonAI::caps_follow_configuration()` is also true for a runtime that
  started without a cap. `ActonAI::is_budget_enforced()` still says whether it
  started with one; the `budget` of `ActonAI::usage()` holds the caps in force.
- The Harbor adapter's defaults suit tasks that take hours, such as those of
  Terminal-Bench 4.1: 1000 tool rounds in place of 100, replies of up to
  32,000 tokens in place of 4,096, and 30 minutes for one reply. New options
  set the model's reasoning effort (`reasoning_effort`) and the time for a
  reply (`reply_timeout`). A run can cost more than before; the old limits
  are `--ak max_tool_rounds=100 --ak max_tokens=4096`.
- A change that waits for a typed word says what it means in plain words, with
  amounts in dollars, tokens or seconds, and no longer shows the key from the
  configuration file: "The spend cap goes up from $0.20 to $2.50." When the
  running program and the file differ, the sentence says which one it was
  compared with. This is the `means` of `SettingsOutcome::Held`; what is held
  and the word to type are as before.
- What a person reads about the size of turn records says MB, not mebibytes.
- `Answered` is made with `Answered::new(ticket, answer)`.
- The chat's line for a declined call reads `you said no`, not the text written
  for the model.
- `DenialReason` has `Declined` and `DeclinedAlready`. The audit trail and the
  records say "the person declined this 'bash' call" for what used to be a
  refusal by the approval hook.
- `acton-ai --json session delete` prints what it deleted as JSON.
- When a cap is reached, the message names the setting to change, such as
  `budget.total_usd`, and no longer a builder call.
- `/settings` says how to set the price when a cap in dollars is refused
  because the provider in use has none.
- A change to a section, such as `providers.NAME.pricing`, that is given a table
  sets the keys in the table and leaves the others in the section.
- A run record names the model of a request as soon as the request goes out.
  The name used to come with the answer, so a run that was killed left its
  last request without one.
- `/again` keeps its runs' records under the conversation's ID: `again/<conversation id>/<turn id>/<again id>/records`. Records from before stay where they are.
- The record of a run of `/again` that was stopped says `stopped`, and holds what the run did until then. It said `running` before.
- `/again` no longer reads a job named `chat` from your config. What a turn's record lacks comes from the chat's own settings.
- A chat with the input box at the bottom follows its configuration file while
  it runs. An edit made in an editor or by another chat is told in a line for
  each setting: what the chat uses from now on, what counts from the next chat,
  and what loosens safety and waits for the command it names.
- The spend in the status row names a new spend cap at once, and no longer only
  after the next turn.
- `memory::persistence::create_session` writes the session and its conversation together, so a name that is taken leaves no empty conversation behind. The connection it is given must not have a transaction open.
- `/context` says what its percentage counts: "the conversation takes 41% of the 81k tokens it has room for", on a line of its own. It read as a share of the total above it, which it is not.
- `ConfigReloaded` says all that waits after an edit to the configuration file:
  `next_start` and `held` hold what earlier edits left waiting too, not only what
  the last one did. A front end shows them in place of what it was told before.
- `--image` takes pictures of up to 20 MB each.
- `acton-ai-testkit` is 0.1.2. It answers the Responses API too since OpenAI
  providers use it.
- `/case keep` can be tried again when the dataset could not be written: the proposal is no longer dropped.
- A cap on the ChatGPT sign-in, `chatgpt_tokens` under `[budget]`, no longer
  refuses a launch when no provider uses the sign-in. The launch says that the
  cap has nothing to count yet, so the same file works after signing out.
- `/again go` no longer starts runs with a check you were not shown. When the turn's check changed after the runs were described, they are described once more and wait for another `/again go`.
- `/again` runs a turn in the folder its tools worked in, also when the chat was opened again from another folder, and says which folder that is.
- `InstructionsView::asking` and `next`, and `InForce::waiting`, pass over
  files the person put off.
- `case` and `/case` name the number and size of the earlier tool calls when they refuse a turn for them, where they said "its role is tool".
- Stopping the runs of `/again` waits until their tools have let go, for at most 5 seconds, so a stopped run's record holds what they did last.
- A session on a model that was picked and not saved says that its model is
  not in the configuration, instead of that the provider is gone.
- A dataset's `history` is refused when another message comes between a tool call and its result (`CaseErrorKind::ResultNotNext`). Providers want the result directly after the call.
- `session::rules::Effect::NotOpen` has no ticket any more. It stands for a proposal too.
- A turn that still runs makes no case and is not run again: `CasesErrorKind::StillRuns`, `AgainErrorKind::StillRuns`. Both took what it had done so far for the whole turn.
- `/receipt` says of a call that was refused because it was too long to show that it was "refused, too long to read before a yes", where it said only "refused".
- In that list `j`, `k` and `q` are letters of a search. The arrow keys, Ctrl+N
  and Ctrl+P move.
- `Refusal` has `Image`, for a question with an image that no model takes, and is not `Copy` any more.
- The models of one provider share its `rate_limit`. A provider with 50
  requests a minute and three models could send 150 before, 50 for each model.
  Now all three together send 50, and who asked first goes first. A model added
  while the runtime runs shares the limit too. A provider with one model works
  as before.
- `acton-ai session delete` names everything that could not be removed. It named only the first folder before.
- In an open chat, a turn is over once its tools have let go, or after ten seconds, so what waits does not start beside them.
- An open chat goes on without images that a provider refuses.
- `acton-ai chat -m`, and a message on standard input, run on the library's chat session. What the answer's tools did, and why a turn failed, is saved with the turn, so other applications show it when they open the chat.
- In an open chat that somebody attends, a question waits until the person has answered about a new or changed `AGENTS.md`. `View::asked_files` names the files. Before, the question went without them.
- `acton_ai::session::row::Question::content` puts the images before the words, as Anthropic advises for Claude. A question that was saved the other way round is still known again when it is retried.
- The interactive chat with the pinned input box runs on the library's chat session, so other applications can show the same chat.
- An interactive chat whose turn cannot be saved stays open. It says so for as long as something is not saved, and names what is lost when the person leaves. The program still ends with an error then.
- `/retry` works in a chat that was opened again. It sends nothing by itself, and the tools of the new try are asked about as in any turn.
- After a turn is stopped, the next message waits up to ten seconds for a tool that has not ended. The status row names the tool, and the message can be taken back meanwhile.
- A chat that was opened again shows an answer that was stopped, and the calls that the person declined.
- The pictures that a message names are read when it is entered, not when its turn comes.
- `/retry` of a question that was answered shows the question again.
- `MessageQueue::hold` holds what waits until `send_next`, also when an answer arrives before that. With nothing waiting it does nothing.
- The interactive chat at its line prompt, which a terminal gets that cannot show the pinned input box, runs on the library's chat session as well. What a turn does is the same in both.
- At the line prompt too, a chat whose turn cannot be saved stays open and says so, and names what is lost when the person leaves. The program still ends with an error then.
- `/retry` works at the line prompt in a chat that was opened again.
- After Ctrl+C at the line prompt, the prompt comes back once the tool that runs has ended, for up to ten seconds. It says which tool it waits for.
- What the model wrote before Ctrl+C at the line prompt is saved with the chat, and shown when the chat is opened again.
- The settings tool of an interactive chat is the library's. The model reads the settings under the library's names, such as "tool rounds", and a value given with a flag as "set by the program". What the ChatGPT sign-in and a found context window are is no longer in its list. `/settings` shows them as before.
- When the chat has a value of its own for a setting, a change that the model proposes to it can be kept to the chat, but not saved as the default, because the chat would go on using its own.
- What you said no to can be proposed again once you send a message. Commands such as `/again` don't count as one.
- In the pinned chat, Esc on an empty box with nothing to stop now says that a second Esc opens the list of `/back`.
- `acton-ai session list` shows a chat that a person went back in under the one that goes on from it, indented. The JSON output is as before.
- `NotChosen` has a new variant, `NoAnswer`, for a configuration that did not answer in time, and is now `#[non_exhaustive]`.
- `What::MemoryChanged`, `Noted::MemoryChanged` and `MemoryNews::changes` hold a `MemoryChanges` in place of a text. The text is in its `text`.
- The model is told when the person stopped a tool call that was running: `the person stopped this before it finished; it may have partly run`. Before, it only read that the call had stopped, and could take that for a time limit. A chat session does this when it is told to `Stop`. An application that runs a `Conversation` itself calls the new `Conversation::stop_for_the_person`. Every other stop reads as before.
- A call that still waited for an approval when its turn was stopped now reads `stopped before it began; it did not run`, or `the person stopped this before it began; it did not run`. Before, the model read that it may have partly run. A call that is approved after its turn is over is not run.
- The settings tool now tells the model when to propose a change, what each setting does and which values it takes. A model asked in plain words to work differently from now on, such as to think more, answer faster or vary less, proposes the setting where it used to promise and change nothing. The person is still always asked first.
- A default model saved with `/model NAME --save` counts for the next chat you open with `/new` or `/sessions` too, not only after a restart.
- `/settings approval MODE --session` ends with its chat: the next one is back to the mode from before, which its banner shows.
- `acton-ai chat` asks before a chat goes to somebody new. When the chat was last answered on this machine or by another service, and your default provider would now send all of it elsewhere, you are told both places and it opens on your yes. Until now it asked for a provider only when the chat's own was gone from the configuration.
- `chat -m` is refused in that case, with exit code 4 and nothing sent. `--provider NAME` counts as your yes. A script whose chat moves between providers has to name the provider the first time.
- `heartbeat`, also under `serve`, no longer sends what was said in a chat to a service that did not have it. When an entry's chat was last answered on this machine or by another service than your default provider, the entry is not run, its `error` in the report says why, and the other entries go on. `acton-ai --provider NAME heartbeat` counts as your yes for the run. So does opening the chat, agreeing there and sending a message.
- The built-in file tools no longer write in the person's own skills folder, `~/.agents/skills`, nor to a skill that is only linked there. Every later chat reads it. They can still read it, and in a run that starts inside the folder of one skill they can change that skill. This holds for every command of `acton-ai` that runs a model, for `ActonAIBuilder::safe_start`, and for the folder given to `SkillFolders::with_own_in`.
- After the person says no to a setting the model proposed, the model reads one plain text that asks it to say so, with their words when they wrote any. It was JSON, and a live model then sometimes told the person that something else had refused, or that the setting had been changed. The tool's result is still an object with `changed` and `answer`, live and in a chat that is opened again.
- In a `ChatSession`, words that the person writes with their no to a proposed setting are their next message in the running turn. They are shown and saved as theirs. They were part of the tool's result, where a live model didn't act on them.
- A no with words doesn't count toward the two noes that close a setting until the person has spoken, because the words may ask for another value. The value they said no to stays closed.
- The result of a declined proposal has the person's words under `words`, and one that the tool itself stopped has `"asked": false`. The model doesn't read either.
- A chat session saves a question as soon as its turn begins, and the turn's calls as each begins and ends. Before, a turn was saved when it was over.
- In a chat, `/cl` lists the skill `clear` too, as `/skill:clear` and below the command `/clear`. Before, you had to know to type `/skill:`. The names of skills fit in upper and lower case.
- `acton-ai chat`: under an answer that is a plan, Tab writes `/go` into the empty box, Tab again makes it `/go ask`, and Enter sends it.
- In `acton-ai chat`, the Up key and Ctrl+R also find what was sent in a chat that has no typed messages yet, such as one that was only used with `chat -m`.
- `OpenTyped::starting_with` also counts when the conversation's file is there with no message in it.
- A chat notices a skill that you add, change or remove in `~/.agents/skills` or the project's `.agents/skills` while it is open. It looks when you type `/`. A project's skill that changed asks you again before it is used. Skills from `[skills] paths` and `--skill-dir` still count from the next start.
- The model keeps `list_skills` and `activate_skill` when the last skill of a running chat goes, so that the provider's cache of the conversation stays good.
- The names of a chat's commands complete in upper and lower case.
- The record of a turn whose program ended while it ran gets the status `cut_off` when its chat is opened again. Before, it said `running` for good.
- A chat tells the model with your next question when a skill came, changed or went while the chat was open, and says so to you. Until now the model went by the list it had asked for first. It also hears of a project's skill after you say yes to it. The two skill folders are looked at before each question; a file that is as it was is not read again.

### Removed

- `session::rules::Event::HandedOver`, which nothing sent. `MessageQueue::hand_over` stays.

### Internal

- The rules for what a model may propose again after a no, and the texts it reads, are in `acton_ai::config::tool` once. The chat no longer has a copy of its own.
- The chat's `!` commands run on `acton_ai::shell`. A command also stops when the screen that shows it does.
- The writer of run records, with its removal of keys and tokens, and the actor that keeps the records within their size are part of the library and no longer of the CLI.
- The chat of the CLI keeps its records with `TurnRecords`.
- `acton-llm` and `acton-inference-accounting` are 0.6.0.
- `eval`, `case` and `/case` use `acton_ai::case`.
- `/case` uses `acton_ai::case::suggest`. A check it proposes is shown as the dataset will have it: a single text without a list around it.
- `/again` uses `acton_ai::again`, and `eval` shares its runner.
- The client for a ChatGPT plan is split into parts, so that the same code can serve the Responses API with an API key. What it sends and reads is unchanged.
- `run-job` and the repeated runs of a turn make their runs in one place, `job::once`.
- What a job runs with is worked out in the library, `job::rules`, as plain functions.
- A model of a provider with several models keeps the rate limit on its own
  when the actor that counts for all of them can't be reached, so no request
  waits for an answer that can't come.
- The CLI's settings keeper no longer writes to the session database. The open chat keeps what is chosen in it.
- Claiming a session tells somebody who has it from somebody who only looks whether it is open, so a list that is opened all the time keeps nobody from opening a chat.
- The tests no longer leave locks and agreements in the person's own folders, and `scripts/tests-leave-nothing.sh`, which the pull request check runs, fails when one does.
- What `acton-ai chat` makes for one conversation, such as its memory tools, settings, records and kept files, is made in one place, at the start and after going back.
- The place a person agreed to is held against the configuration once more as the chat is opened, and an error that also keeps the chat before it from opening again no longer hides the first one.
- The Quick check may take 45 minutes. A slow runner had met the limit of 30 with every test passed.
- When a tool's own check of its arguments panics before anybody is asked, the audit trail and the turn's record name the tool's check. They named the approval hook, which was not called.

## 0.42.0 - 2026-12-21

### Added

- [`acton-ai-core`](crates/acton-ai-core) lets a device own an agent turn
  without an allocator. The device approves or refuses tool proposals,
  chooses local or hosted execution and enforces call and round limits.
  `acton_ai::portable::RoundHost` keeps model access, full tool arguments
  and the transcript on a host.
- The [ESP32 example](devices/agent/README.md) uses Acton Reactive 11.1
  to recover a committed tool reply after both a device reset and a change
  of primary. Three independent voters can run locally or on separate
  Linux hosts over Tailscale. When the primary exits, its successor
  restores the actor at the same URI. The controller runs natively, on
  a classic ESP32 or in a C6 emulator.
- `ActorHost::launch()` starts the actor system with access to your Tokio
  runtime. `ActonAI::launch()` does this for you.
- `CancelRequest` stops a provider request that is queued or in progress.
- Agents answer. `UserPrompt` gets one `AgentAnswer`, so you can `ask` an agent
  or handle its answer as a message. `CancelPrompt` stops a prompt.
- Tools can run in parallel. Mark one with `ToolDefinition::parallel()` or
  `#[tool(parallel)]` and its calls overlap with neighbouring calls to other
  such tools, up to eight at a time. Approval is still asked for one call at a
  time, and results reach the model in the order it asked. The built-in tools
  that only read or compute are marked; every other tool runs alone. Under a
  strict audit trail nothing overlaps.
- `ToolDefinition::new()` describes a tool without naming every field.
- `tool_timeout()` on the builder or a prompt, or `tool_timeout_secs` under
  `[defaults]`, stops a tool that runs too long and tells the model. Waiting
  for approval does not count. There is no limit by default.

### Changed

- **Breaking:** Run on acton-reactive 11.1 and mti 2. Code that starts
  providers, agents or a memory store by hand must replace
  `ActonApp::launch_async()` with `ActorHost::launch()` and keep the host
  alive. Import `tokio` directly in place of `acton_reactive::prelude::tokio`.
- **Breaking:** `Agent::create` takes a launched `ActonAI` and an `AgentConfig`,
  and fails if the runtime lacks a tool the agent names. `InitAgent`,
  `RegisterToolActors` and `PendingLLMRequest` are gone, and the agent needs no
  stream subscriptions. Its turns now follow the runtime's approval policy,
  budgets, audit trail and sandbox. Its history keeps prompts and final answers,
  not tool calls.
- **Breaking:** The per-agent tool actors are gone: `ToolActor`,
  `ExecuteToolDirect`, `ToolActorResponse`, `ToolExecutorAsync`,
  `spawn_tool_actor`, `spawn_skill_tool_actors` and each built-in's `*ToolActor`.
  They ran tools outside the approval policy and the audit trail. Name the
  tools in `AgentConfig`, or register your own with `with_tool`.
- **Breaking:** `ToolDefinition` has a new field, `parallel`. Code that builds
  one field by field can add `parallel: false` or call `ToolDefinition::new()`.
- **Breaking:** Release `acton-llm` 0.4.0, `acton-inference-accounting` 0.4.0,
  `acton-audit` 0.2.0 and `acton-ai-macros` 0.32.0. `acton-audit` exposes
  identifiers from mti 2. See the
  [upgrade guide](https://govcraft.github.io/acton-ai/docs/upgrading-to-0-42).
- Each prompt runs in its own supervised actor. `collect()` is unchanged.
  Shutting down now stops a running tool instead of waiting for it.
- Each tool call runs in its own actor, supervised by its turn.
- Dropping a `Conversation::send()` stops its turn. It used to run to the end
  with nobody waiting. A send dropped while still in line is never sent.
- The `calculate` tool uses a built-in evaluator in place of the `fasteval`
  crate, last released in 2020. Results are unchanged. Errors now describe the
  problem in words, calling a variable as a function is an error, and the
  undocumented `print` function is gone.
- Drop the unused `blocking` feature of `reqwest` and use a single version
  of `nix`.

### Fixed

- Tool calls streamed by an OpenAI-compatible provider run in the order the
  model made them. Several calls in one answer used to run in random order.
- Dropping a prompt closes its connection to the provider. The request
  used to keep running, and billing, until it finished.
- Usage is counted before `collect()` returns, so asking for it straight
  away includes the request that just finished.
- An agent no longer waits forever when the model calls a tool that does not
  exist.
- Prompts on a provider configured with `without_streaming()` finish. They
  used to wait forever.
- A conversation's answer is in `history()` by the time `send()` returns. It
  could arrive just after. A tool that panics fails the send with the panic's
  message, where it used to say only that the conversation was gone.
- A tool or approval hook that panics is written to the audit trail and
  announced with `ToolFinished` before the panic reaches the caller. It used
  to leave no trace. A hook that panics refuses the call.
- An MCP tool called while its server reconnects, or straight after an event
  from the new connection, waits for the connection. It used to fail with "not
  connected".
- A turn that crashes a second time, while settling the calls its first crash
  interrupted, can no longer run a tool twice that is unsafe to repeat.

## 0.41.0 - 2026-12-20

### Added

- Offer native tools with `proposal_tools` or `run-job --tools FILE`.
  Acton returns one validated `tool_call` without executing any tools.
  [#31](https://github.com/Govcraft/acton-ai/issues/31)
- Set `seed`, `max_tokens`, sampling settings and reasoning effort on jobs
  or pass them directly to `chat` and `run-job`. Each flag overrides the
  corresponding job and provider setting for the current invocation.
  [#32](https://github.com/Govcraft/acton-ai/issues/32)
- Use `--set PATH=VALUE` and `--unset PATH` to change TOML settings in
  memory for one invocation. Preview the result with `config --json`.

### Changed

- Job and provider tables reject unknown fields. Correct misspelled keys
  or place model-specific request fields under `extra_body`.
- `run-job --provider` overrides a job's configured provider. Chat honors
  `cli.default_session` and `cli.default_system_prompt`. Sessions use
  `persistence.db_path` when set, resolving relative paths beside the TOML.
- Update exhaustive Rust literals for `Cli`, `ChatArgs`, `RunJobArgs` and
  `JobConfig`. See the [job and configuration guide](https://govcraft.github.io/acton-ai/docs/running-jobs#migrate-from-0-40)
  for examples and migration details.

## 0.40.0 - 2026-12-20

### Added

- Send provider-specific JSON fields through `extra_body` on a provider,
  a job or a request. `chat` and `run-job` accept `--extra-body`. More
  specific settings replace whole values by key. Acton rejects collisions
  with typed fields before dispatch. [#27](https://github.com/Govcraft/acton-ai/issues/27)
- Set `output_schema` on a job or pass `run-job --schema FILE`. The runtime
  validates the final tool arguments offline and can ask for two repairs.
  A checked answer appears under `value` in JSON mode.
  [#28](https://github.com/Govcraft/acton-ai/issues/28)
- A job can read its system prompt from `system_prompt_file` on each run.
  Both file settings resolve relative to the loaded TOML.
  [#30](https://github.com/Govcraft/acton-ai/issues/30)
- Platform archives and the source package include the
  [Acton AI CLI skill](skills/acton-ai/SKILL.md), example jobs and a scoring schema.

### Upgrading

- Single-shot `chat` and `run-job` now return `schemaVersion: 2` in JSON
  mode, with `stop_reason` and input, output and reasoning counts across
  rounds. Treat `max_tokens` as a truncated answer.
  [#29](https://github.com/Govcraft/acton-ai/issues/29)
- Use `acton-llm` 0.3.0 and `acton-inference-accounting` 0.3.0 together.
  See the [0.40 upgrade guide](https://govcraft.github.io/acton-ai/docs/upgrading-to-0-40)
  for the new public Rust fields and JSON examples.

## 0.39.0 - 2026-12-20

### Added

- `acton-llm` 0.2.0 separates provider reasoning from answer text in
  `LLMClientResponse::reasoning` and `LLMStreamEvent::Reasoning`.
  `Usage::reasoning_tokens` reports the part of output used for reasoning
  when the provider supplies it. `acton-inference-accounting` 0.2.0
  counts those tokens once. CLI answers and conversation history still
  contain only the answer. [#22](https://github.com/Govcraft/acton-ai/issues/22)
- Set `reasoning_effort` under `[providers.<name>]` for each role. Omitting
  it preserves the model default. Setting `"none"` sends an explicit
  request to disable reasoning. [#26](https://github.com/Govcraft/acton-ai/issues/26)

### Fixed

- An OpenAI-compatible stream with repeated finish markers now delivers
  each tool call once and still captures trailing usage.
  [#20](https://github.com/Govcraft/acton-ai/issues/20)
- Configured `top_k` reaches Ollama and OpenAI-compatible endpoints for
  both streaming and complete responses. The OpenAI provider omits it.
  [#21](https://github.com/Govcraft/acton-ai/issues/21)
- `run-job` honors each job's `tools` list. Omit it for the existing
  defaults, use `[]` to disable tools or `["*"]` for all built-ins.
  Unknown names fail before the first model request.
  [#23](https://github.com/Govcraft/acton-ai/issues/23)
- Static allow and deny rules hide unavailable tools from the model.
  Execution still checks policy, including per-turn caps and approval
  hooks. [#24](https://github.com/Govcraft/acton-ai/issues/24)
- Ollama and OpenAI-compatible providers default to unlimited local
  requests. Set `requests_per_minute = 0` to disable an explicit client
  limit. The runtime still respects provider backoff.
  [#25](https://github.com/Govcraft/acton-ai/issues/25)

### Upgrading

- The runtime now uses Acton Reactive 10.0.0. Each runtime shares one
  stream collector across prompts, keeps concurrent responses separate
  and cancels outstanding provider I/O at shutdown.
- Update exhaustive Rust matches and literals for `LLMStreamEvent`,
  `LLMClientResponse`, `Usage` and `NamedProviderConfig`. See the
  [0.39 migration guide](https://govcraft.github.io/acton-ai/docs/upgrading-to-0-39).

## 0.38.0 - 2026-12-16

### Added

- Subscribe to [MCP events](docs/reference/mcp.md#receive-mcp-events) by polling, push
  stream or signed webhook. Register `ActonAIBuilder::on_mcp_event` before
  launch to receive the first batch, replay gaps and errors. Tool-only
  connections keep their existing handshake.
- The standalone `acton-mcp` 0.1.1 client discovers event types, resumes
  from accepted cursors and verifies signed callbacks behind an HTTPS proxy.
- Five independently versioned libraries now supply the runtime's provider clients
  (`acton-llm`), pricing and budget checks (`acton-inference-accounting`), MCP
  connections (`acton-mcp`), subprocess isolation (`acton-sandbox`) and
  tamper-evident trails (`acton-audit`). Existing Acton-AI imports remain available.

### Changed

- OpenAI-compatible requests support typed reasoning effort and schema-constrained
  responses. Callers constructing `SamplingParams` with a struct literal should
  supply the new fields or use `..Default::default()`.
- Local persistence uses libSQL 0.9's core feature. Applications using remote
  libSQL connections should enable the features they need in their own dependency.
- The crate includes the examples and integration tests alongside the library.
  The AUR release step validates the Linux checksum before signing its commit.

## 0.37.0 - 2026-08-30

### Added

- **Host-owned turn refusals reach the audit chain.**
  `ActonAI::record_refused_turn` gives embedders a public path through the
  runtime's single audit writer for turns rejected before `run_prompt_loop`,
  including entitlement, policy, control-plane, and audit-backlog decisions.
  It returns an `AppendReceipt` after the configured durability guarantee is
  met and never calls a model provider.

- **Instruction provenance is sealed with each turn.** `ContextSource`
  records an instruction layer's scope, resolved path, and BLAKE3 content
  hash without recording its content. `AgentInstructions::context_sources`
  derives those fingerprints and `PromptBuilder::context_sources` attaches
  them to the terminal turn entry. Empty source lists remain absent from both
  serialized entries and hash preimages, so existing trails still verify.

### Fixed

- **The single-writer audit claim works on Windows.** Windows now locks a
  sibling `<trail>.lock` file because locking the trail itself prevents the
  writer from reopening that file for appends on that platform. The lock is
  acquired through a non-truncating read/write handle because Windows rejects
  append-only handles for locking. It is still kernel-released on shutdown or
  process death, and Unix continues to lock the trail directly.

## 0.36.0 - 2026-08-30

### Added

- **Every attempted turn reaches the audit chain.** An armed audit trail now
  appends one metadata-only terminal entry for completed, failed, interrupted,
  and admission-refused turns, including turns where the model answered with
  text and called no tool. Turn entries carry the existing user/timestamp and
  correlation/conversation/turn identities plus prompt and response byte
  counts, configured provider/model, and aggregate input/output tokens. They
  deliberately contain no prompt or response content. `TurnRefused` now
  carries the attempted `TurnId` and rendered reason. Strict durability waits
  for the terminal entry before returning; the existing finish guard records
  cancellation from its `Drop` path. `AuditEntryKind`, `TurnRecord`, and
  `TurnAuditOutcome` expose the structured form. Existing invocation JSON and
  hash preimages remain byte-identical: their discriminator and turn-only
  fields are absent, and legacy v0.33 fixtures still verify.

- **Hierarchical `AGENTS.md` discovery.** `AgentInstructions::discover`
  finds the nearest checkout boundary, walks from that workspace root to the
  session working directory, and loads each exact-name `AGENTS.md` in
  increasing precedence order. A nested checkout is its own boundary and
  never inherits instructions from an outer checkout. The canonical
  user-level `~/.agents/AGENTS.md` is layered last. Hosts that already own
  workspace and trust boundaries can use `discover_with_root`, including an
  explicit user file or no user layer at all. The structured result exposes
  every `InstructionLayer` with its scope, source path, content, and
  precedence for auditing or filtering; `context_fragment()` renders the
  approved stack for injection at turn start. Vendor-specific and similarly
  named files are intentionally ignored.

## 0.35.0 - 2026-08-29

The embedder release: everything an agent host needs to run one governed
daemon over one audit trail and to own its sessions. One trail has one
writer, one identity, and a health it can report; a session survives the
process; a compaction can be replayed by whoever keeps the history.

### Added

- **Audit durability and writer health.** `[audit] durability = "strict"`
  (or `AuditConfig::with_durability(AuditDurability::Strict)`) makes every
  entry fsync and be acknowledged before the prompt loop considers the next
  tool call, and once an append has failed the loop refuses every tool not
  declared idempotent — through the ordinary refusal path, so the attempt is
  recorded as denied by the new `Decider::AuditGuard` with
  `DenialReason::AuditDegraded`, and the model is told mutating tools stay
  refused for the session. An audit actor that does not answer the guard is
  refused the same way (`DenialReason::AuditUnreachable`): the guard fails
  closed. The default stays `best_effort`, so nothing changes for an
  existing embedder. The writer's state is readable as `AuditHealth`
  (`healthy`, `degraded`, or `disabled`; appended and failed counts; the
  first failed sequence; the last error; when it degraded) through
  `ActonAI::audit_health()` and the `GetAuditHealth` request, and the
  healthy-to-degraded transition is broadcast once as `AuditHealthChanged`.
  `RecordInvocationDurably` is the acknowledged form of `RecordInvocation`,
  answering with an `AppendReceipt`; `ActonAI::audit_durability()` reports
  what the trail promises.

- **Compaction as a strict prefix elision.** The prompt loop has always
  compacted from the front — a leading system message held aside, the
  oldest exchanges replaced by the summary — but an embedder that keeps its
  own copy of the history had to infer how much of it the summary stood for.
  `CompactionRecord.elided_prefix_len` now states it: the number of leading
  non-system messages the summary replaced, and `CompactionRecord::adopt`
  replays that onto the embedder's copy so the next turn sends the summary
  instead of the elided span and does not pay for the same summary twice.
  `CompactionPlan::elided_prefix_len()` is where the number comes from.

- **Session persistence for embedders.** The `MemoryStore` actor now answers
  the named-session messages the CLI used to reach only through free
  functions: `CreateSession` (-> `SessionCreated`), `ResolveSession`
  (-> `SessionResolved`), `ListSessions` (-> `SessionList`), `TouchSession`,
  `UpdateSessionMetadata` and `DeleteSession` (-> `OperationCompleted`).
  Sessions carry an opaque `metadata` column (`SessionInfo::metadata`,
  `update_session_metadata`) for the embedder's own per-session state;
  the database schema is version 3 and a version-2 file gains the column in
  place on its next open. `ActonAI::checkpoint_policy()` reports the
  `ResumePolicy` a runtime launched under, so an embedder can refuse
  `resume_auto`. A turn whose future is dropped mid-flight — an embedder's
  cancel — now releases its checkpoint claim from `Drop`, so the record it
  left is listed by `interrupted_turns()` and can be resumed or abandoned
  by id instead of staying claimed until the process dies. A turn driven by
  `continue_with` fingerprints its checkpoint over the history's last user
  message rather than the empty placeholder, so the turns of one session no
  longer all look like the same turn; `continue_with` still attaches no
  sink of its own, which is now documented on both it and
  `PromptBuilder::checkpoint`.

- **Trail identity bound into the chain.** Every audit trail now has a
  `TrailId` (TypeID, prefix `trail`), minted the first time an audit log
  opens it, kept in a sidecar beside the file (`audit.jsonl.trail`,
  `AuditConfig::trail_id_path()`), and sealed into every entry's hash as
  `AuditEntry.trail_id`. An entry can no longer be relabelled as another
  trail's, and a chain cannot change identity part-way: `verify_chain`
  reports the new `ChainBreakKind::TrailMismatch`. The per-link rule is
  exposed as `verify_next(head, entry, line)` so a verifier holding the head
  elsewhere applies exactly the file walk's rule. `ChainHead.trail_id`
  carries the identity through `ActonAI::audit_head()` and `audit verify`
  (`trail:` line, `trail_id` in the JSON report). Trails written before
  identities keep verifying — the unidentified prefix is allowed — and gain
  an identity on their next spawn; a sidecar that disagrees with the chain
  refuses the spawn. `ActonAI::audit_config()` exposes the resolved audit
  settings so an embedder can find the trail and its sidecar. The sidecar
  helpers `read_trail_id`, `write_trail_id` and the pure `resolve_trail_id`
  (with `TrailIdConflict`) are public under `audit`.

### Changed

- **`create_session` takes the session metadata.** The persistence function
  is now `create_session(conn, name, agent_id, system_prompt, metadata:
  Option<&str>)`; pass `None` to keep the old behaviour.

- **`AuditEntry::seal` takes the trail identity.** The signature is now
  `seal(record, sequence, prev_hash, trail_id: Option<&TrailId>)`; `None`
  reproduces the legacy pre-identity form. Any embedder sealing entries
  itself must adapt.

- **One writer per audit trail, enforced.** `AuditLog::spawn` now claims the
  trail with an exclusive advisory lock (`std::fs::File::try_lock`) before it
  reads the chain head, and holds it for the actor's lifetime; the kernel
  releases it on shutdown or on `SIGKILL`, so there is no pid file to go
  stale. A second process opening the same trail fails to launch with a
  configuration error instead of forking the chain. The claim is exposed as
  `audit::claim_trail` and its typed refusal as `audit::TrailClaimError`,
  whose `Busy` variant names the holder's pid where the platform can tell
  (`/proc/locks` on Linux). Read-only verification of a live trail is
  unaffected (Govcraft/acton-ai#14).

- **`CompactionRecord` carries `elided_prefix_len`.** The struct gained a
  public field, so an embedder that builds records itself must set it;
  the prompt loop is the only in-tree constructor.

- **Minimum supported Rust is 1.89.** The trail lock uses
  `std::fs::File::try_lock`, stabilized in 1.89; `rust-version` now says
  so, so an older toolchain fails at resolution rather than mid-build.

## 0.34.0 - 2026-08-28

### Added

- **Audit attribution and response sizing.** `[audit] user` (or
  `AuditConfig::with_user`) stamps the acting principal onto every tool entry,
  and successful calls record the byte size of the complete serialized result
  before its audit summary is bounded and redacted.
- **Declared paths for the hardened sandbox.** The landlock ruleset granted
  the system directories, `$TMPDIR` and the session root, and nothing else,
  which left out every toolchain installed under a home directory. A `uv` at
  `~/.local/bin` was found by the shell on `PATH` and then refused by the
  kernel — reported as a bare `Permission denied`, exit code 126, with no
  mention of landlock in it, and no configuration short of turning hardening
  off entirely to resolve it. `[sandbox.paths]` now declares what the child
  may additionally reach: `read_exec` for directories it may read and run
  binaries from, `read_write` for the caches those binaries must write to. A
  leading `~/` expands against `HOME`; the same lists exist on
  `ProcessSandboxConfig` as `with_read_exec_paths` / `with_read_write_paths`.
  Both are empty by default, so nothing widens unless a deployment says so.
- **`env_allowlist` in `[sandbox]`.** The set of variables forwarded into the
  sandbox child was reachable from Rust and not from a config file, so a tool
  needing `UV_CACHE_DIR` or `CARGO_HOME` had no way to be given it. The key
  replaces the default list rather than extending it — name every variable the
  child still needs, `PATH` and `HOME` included.

### Changed

- **Declared sandbox paths are validated up front.** `validate()` refuses a
  relative entry, which would otherwise resolve against whichever directory
  the child happened to start in and fail later as an unexplained denial. An
  entry that simply does not exist is warned about and skipped in every
  hardening mode, `enforce` included: it narrows the ruleset rather than
  widening it, and a cache directory a tool has not created yet must not abort
  a deployment.

## 0.33.0 - 2026-08-20

### Added

- **Tool-approval policy gate.** One choke point between "the model asked for
  a tool" and "the tool ran", covering built-ins, `#[tool]` functions and MCP
  tools uniformly. Rules — allowlist, denylist, per-turn invocation caps —
  come from `ToolPolicy` or a `[tool_policy]` section; an async
  `.on_tool_approval(..)` hook can approve, refuse with a reason, or rewrite
  the arguments, which makes a human in the loop possible. Patterns are exact
  names or a single trailing `*`, enough to name a whole MCP server. A refusal
  is an outcome, not an error: the tool does not run, the reason goes back to
  the model as that call's tool result, and the turn continues. Nothing is
  configured by default and an unconfigured runtime behaves exactly as before.
- **Tamper-evident audit trail.** Every tool invocation — allowed, refused, or
  failed — is appended to a JSONL file as one BLAKE3 hash-chained entry
  carrying the timestamp, correlation / conversation / turn IDs, tool name,
  redacted arguments, a bounded result summary, the approval decision and who
  made it, and the duration. One actor owns the chain and is the only writer.
  Secrets are redacted by key before an entry ever leaves the prompt loop, and
  the result summary is redacted too, so a tool that echoes its input cannot
  launder a secret past the argument redaction. A restarted process resumes
  the chain it already has, and refuses to start on a file that does not
  verify. An armed trail exists on disk from launch — empty, verifying as
  the genesis head — so a missing file always means somebody removed it.
  Configured with `[audit]` or `.audit_to(..)`; off by default.
- **`acton-ai audit verify`.** Walks the chain and reports the first broken
  link, with `--file` and the global `--json`. Exit code 3 when the chain does
  not hold, distinct from the generic runtime error, so a monitoring check can
  tell "the evidence has been altered" from "the check could not run".
- **`ConversationId` on the wire.** `Conversation::id()` names a conversation
  and every audit entry its turns produce carries it, so the tool calls of one
  exchange can be grouped out of a shared trail.
- **Embedder access to the sandbox execution path.** A downstream crate
  wrapping builtin execution — an approval flow, a protocol adapter — could
  not keep the sandbox while doing it: the factory getter and the executor
  adapter were crate-private. `SandboxedExecution` is now the public handle
  over the configured factory, returned by `ActonAI::sandboxed_execution()`,
  and it owns the one-shot create → execute → destroy lifecycle so nobody
  re-derives it. `ActonAI::builtin_executor(name)` returns the named
  builtin's `BuiltinExecutor` with the sandbox-or-in-process decision
  already made; it is the very value `.use_builtins()` registers, so what an
  embedder wraps is literally what the prompt loop runs. Because the process
  sandbox re-execs the current binary, an embedder's `main` installs
  `runner::run_if_sandbox_child()` first thing — the same guard `acton-ai`'s
  own entry point now uses — and `runner::supports(name)` says which tools
  can cross the process boundary at all.
- **Caller-supplied turn identity.** `PromptBuilder::turn_id(..)` lets an
  embedder that already answered a session (an ACP daemon, say) name the turn
  before the loop starts, and `CollectedResponse::turn_id` reports the turn's
  ID back either way — supplied or minted — so no claim/bind side table is
  needed to attribute a response.
- **`StreamContext` on the stream callbacks.** `.on_start(..)` and
  `.on_end(..)` now receive a `&StreamContext` carrying the turn ID and the
  round's correlation ID, so a streaming consumer can attribute every round
  to its turn without out-of-band bookkeeping. Exported from the prelude.
- **Enriched tool lifecycle events.** `TurnLifecycle::ToolStarted` carries the
  arguments the model proposed, verbatim; `ToolFinished` carries `success` and
  a bounded `summary`; `LLMStreamToolResult` carries the `turn_id`. The enum
  and its variants are now `#[non_exhaustive]`.
- **The tool bracket is total.** `ToolStarted` is broadcast *before* the
  policy gate deliberates, so every `ToolFinished` and `LLMStreamToolResult`
  — including a call the policy refused — is preceded by exactly one
  `ToolStarted` with the same `tool_call_id`, and a human approval hook
  deliberates on a call the client has already been shown.
- **`tool_call_id` end to end.** `policy::ToolInvocation` and every audit
  entry now carry the provider's own ID for the call — the same ID the
  lifecycle events broadcast — so an approval prompt and a trail read after
  the fact both join cleanly against a session watched live.
- **`fips` cargo feature.** Routes every TLS connection the framework opens
  through the FIPS 140-3 validated AWS-LC module instead of *ring*, installed
  as the process-wide rustls default before anything can connect. Off by
  default and not gated in CI: it builds AWS-LC from source and needs CMake
  and Go, and it must be a release build because the module's power-on
  integrity self-test does not survive a debug build's relocations.
- **Runtime-wide custom tool registration.** `ActonAIBuilder::with_tool`
  (definition + async closure), `with_tool_executor` (a `ToolExecutorTrait`
  object; its `validate_args` runs before every execution), and `add_tool`
  (a `Tool` value, the shape `#[tool]` generates) register a tool once and
  inject it into every prompt and every conversation turn, alongside the
  built-ins, skill tools, and MCP tools. Custom tools execute on the same
  path as the built-ins — behind the tool-approval policy gate and onto the
  audit trail when those are configured. Names are validated at `launch()`:
  a custom tool that collides with an enabled built-in, a skill tool, an MCP
  tool, or another custom tool fails the launch instead of silently
  shadowing anything. Downstream embedders (an agent daemon installing an
  `apply_patch` tool, say) previously had to re-register such tools on every
  `PromptBuilder` — and could not reach `Conversation::send` at all.
- **Per-conversation tools.** `ConversationBuilder::with_tool` /
  `with_tool_executor` / `add_tool` register a tool for every turn one
  conversation runs, closing the gap where `Conversation` rebuilt its prompt
  internally and per-prompt registration could never reach it. Collisions —
  with an injected runtime tool, another conversation tool, or the reserved
  `exit_conversation` name — are refused at registration time with a
  configuration error, never discovered mid-conversation.

- **An interrupted turn now finishes its lifecycle.** Dropping the
  `collect()` / `extract()` future mid-turn — a user pressing cancel, a
  `select!` taking the other arm — used to leave its `TurnStarted` broadcast
  unmatched forever, so the in-flight count never returned to zero and a
  drain waiting on it never completed. A drop guard in the prompt loop now
  publishes the balancing `TurnFinished` from cancellation, carrying the new
  `TurnOutcome::Interrupted` so observers can tell a cancelled turn from a
  completed or failed one. `TurnLifecycle::TurnFinished` now carries a
  `TurnOutcome` (`completed` / `failed` / `interrupted`).
- **`ToolPolicy::classify`.** A pure, public query answering what the gate
  would do with a tool call — `AutoAllow`, `NeedsApproval`, or `Deny` with
  the refusing rule and reason — so an embedder can render "this tool will
  ask" UI without reimplementing the allowlist/denylist/cap rules. It is not
  a parallel implementation: the gate's own `decide` is built on the same
  classification, so the two cannot drift.
- **`PromptBuilder` (and its turn future) is `Send + Sync`.** acton-reactive
  handler futures must be `Send + Sync`, so an embedder driving turns from
  inside its own actors previously had to spawn a detached task per turn.
  Callback setters are unchanged (`FnMut + Send` still suffices); the
  callbacks are stored pre-wrapped and the loop's `dyn Future + Send` awaits
  go through `sync_wrapper::SyncFuture`. `tests/prompt_builder_sync.rs`
  makes a regression a compile error.
- **`api_key_file` as a provider key source.** A named provider can point at a
  file holding its key: `api_key_file = "~/.config/app/anthropic-key"`.
  Resolution slots between the environment variables and the inline
  `api_key` — env stays authoritative, a file beats a value baked into the
  config. Contents are trimmed, `~/` expands, and an unreadable or blank file
  warns and falls through. This suits keys provisioned as secret files
  (systemd credentials, a login command writing an 0600 file), where an
  environment variable would leak into every child process.
- **One filesystem boundary per caller.** Every filesystem-capable builtin can
  now be built for exactly one directory: `ActonAI::builtin_executor_in(name,
  root)` and `PromptBuilder::use_builtins_in(root)` hand back tools that reach
  `root` and nothing else — not the process working directory, not the system
  temp directory, both of which the unconfined defaults allow. This is what a
  host serving several workspaces from one runtime needs, and it could not be
  expressed before: `ToolExecutorTrait::execute` takes no per-call context, so
  confinement is a property of construction. `glob` and `grep` default their
  base path to the root instead of the process cwd, and `bash` starts there
  and validates any `cwd` it is handed. The boundary crosses the process edge
  too — `Sandbox::execute_in` carries the root, the process sandbox makes it
  the child's working directory and passes it as `ACTON_AI_SANDBOX_ROOT`, and
  the child rebuilds its tools around it — so the in-process and sandboxed
  paths cannot enforce different rules. The default `execute_in` fails closed:
  a sandbox that cannot confine says so rather than silently running
  unconfined.
- **The sandbox says what it is enforcing.** `ActonAI::sandbox_config()`
  returns the `ProcessSandboxConfig` in force — limits and
  [`HardeningMode`] — `Some` exactly when `sandboxed_execution()` is. A
  governed deployment is usually required to report whether isolation and OS
  hardening are active, and an operator who has to infer that from a config
  file is reading an intention rather than a fact.

### Fixed

- Launch-time custom tool validation now reserves the prompt loop's own tool
  names. A runtime-wide custom tool named `structured_output` or
  `exit_conversation` used to launch fine and misbehave later — every
  `.extract::<T>()` failed at call time, and a conversation's exit tool was
  silently shadowed so a chat could never end through it. Both names now fail
  `launch()` like any other collision, and they are published as
  `extract::STRUCTURED_OUTPUT_TOOL` and `conversation::EXIT_CONVERSATION_TOOL`
  so an embedder can avoid them without hardcoding strings.
- `TurnLifecycle::ToolStarted` no longer broadcasts secret-bearing arguments
  past the audit redactor. Trail entries were redacted at the boundary, but
  the lifecycle broadcast carried the model's arguments raw into every
  subscriber's mailbox — an embedder forwarding lifecycle events to a UI or a
  log received exactly what the redaction config promised to withhold. With a
  trail configured, `ToolStarted` arguments now pass through the same
  redactor; without one they are unchanged.
- A turn future dropped from a thread outside any Tokio context now still
  publishes its balancing `TurnFinished`. The drop guard used to look up the
  ambient runtime at drop time and silently give up without one, so an
  embedder storing the `Send + Sync` `collect()` future in a session table
  and dropping it from a UI thread, C-FFI callback, or watchdog thread left
  the turn counted in-flight forever and wedged `acton-ai drain --wait`. The
  guard now captures the runtime handle at construction and spawns the
  broadcast on it, falling back to the ambient handle as before.
- Reused caller-supplied turn ids no longer corrupt the in-flight accounting.
  The introspection actor kept live turns in a set, so two concurrent turns
  sharing a `PromptBuilder::turn_id` — or a cancel-and-retry whose
  interrupted finish landed after the retry started — let one finish erase
  the other's live turn and sweep its in-flight tools, and a drain could
  report drained mid-turn. Starts and finishes are now counted per id, an
  unmatched finish is a no-op, and the tool sweep runs only when an id goes
  fully dead.
- A dropped sandbox execution no longer leaks the child process. Cancelling
  the execute future mid-flight — a caller-side timeout, an aborted turn —
  left the re-exec'd child running detached until its own resource limits
  bit: the destroy step lives after the await, and a dropped future never
  reaches it. The child is now killed when the future is dropped.
  Grandchildren in the child's process group can still outlive it on this
  path, exactly as on the non-unix timeout path.
- A hardened sandbox child could not spawn a process at all. Every `bash` call
  under landlock failed with "Permission denied" before the command was
  parsed: `Stdio::null()` opens `/dev/null`, and `/dev` was in no rule. The
  ruleset now grants file-level read+write on `/dev/null`, `/dev/zero`,
  `/dev/full`, `/dev/random` and `/dev/urandom`, plus read-only `/proc`, which
  shells and the tools they run read routinely. Confinement is unchanged, and
  a test now pins it: a hardened child runs a command inside its root and is
  refused the sibling directory by the kernel, with no tool argument naming
  it.
- `hardening = "best-effort"` (and `best_effort`) are accepted in TOML. The
  serde rename made `besteffort` the only spelling, which is the one nobody
  writes by hand.
- SSE lines split across network chunks are reassembled. Both streaming
  clients split each chunk into lines in isolation, so a `data:` line
  straddling a boundary parsed as truncated JSON in the OpenAI client
  (failing the turn) and was silently dropped by the Anthropic client (losing
  tokens); a UTF-8 character split across chunks was corrupted by per-chunk
  lossy decoding. Localhost streams deliver one event per chunk and never
  exposed this; fast TLS streams split lines constantly. A new
  `llm::sse::LineAssembler` carries the unterminated tail between chunks and
  reassembles at the byte level.
- An in-band stream error from an OpenAI-compatible provider now surfaces as
  the provider's message. Providers that hit trouble after the 200 header
  report it as a `data: {"error": ...}` event, which failed to deserialize as
  a chunk, so the turn died on our parse error instead. The error shape is
  detected before the chunk parse, whose defaulted fields would otherwise
  absorb it as an empty chunk. Chunks without an `id` now parse instead of
  failing.
- A round whose stream died after it started is retried instead of killing the
  turn. The provider actor classifies the failure where the error kind is
  still known (`LLMError::is_transient`), `LLMStreamEnd` carries a transient
  note when re-dispatch may succeed, and the prompt loop re-dispatches with a
  fresh correlation ID, linear backoff, and at most two retries per candidate.
  Failures *before* any stream started are deliberately untouched: those
  already belong to retry-after, the circuit breaker, and the failover chain.
- A hallucinated tool call is now corrected on the retry. Hosts that validate
  tool calls server-side kill the stream with an in-band error when the model
  calls a tool that is not in `request.tools`, so the call never reaches the
  tool loop where an unknown tool would be answered with an error result the
  model can read. The blind retry re-sent identical context and the model
  hallucinated identically until the budget ran out. The retry now carries the
  feedback the tool result would have carried — a user message naming the
  invented tool and pointing at the real list, appended once.
- A provider-rejected tool call no longer counts against the host. Every
  server-side rejection was recorded as a provider failure, walking the
  circuit breaker open after five of the model's own mistakes on a perfectly
  healthy host. A shared classifier now gates both the correction and the
  breaker outcome, so a round the provider killed over what the model wrote
  reports as succeeded. Corrected retries also draw from their own budget
  rather than the transient-retry budget a model needing two nudges exhausts,
  and the `bash` schema no longer declares a `maximum` for `timeout` that a
  validating host rejects while the executor clamps it anyway.
- An oversized tool result no longer ends the turn. The fit budget reserved a
  fixed 1024 tokens for the response while the request asked for the
  provider's full `max_tokens`, so any prompt in the gap was rejected as too
  long; `reserved_for_response` now defaults to the default provider's
  `max_tokens`, clamped to half the window. Truncation also dropped whole
  exchanges, so a newest exchange that alone exceeded the window emptied the
  history: an exchange too large to fit now sheds its tool results
  largest-first, replacing each with a placeholder telling the model to re-run
  the tool with a narrower query, and call/result pairing stays intact.
- Every request is now bounded by the context window. The prompt loop resolved
  a window and reported it to tools through `get_context_remaining` but never
  enforced it — only the `Conversation` API called `fit_messages` — so one
  oversized round left the loop sending a raw over-window request the provider
  rejected. The loop now fits the history right before each request is built,
  after the compaction gate so a configured summarizer still runs first, and
  only on estimated overflow.

### Changed

- **The stream callbacks take an identity.** `.on_start(..)` now receives
  `&StreamContext` where it previously took no arguments, and `.on_end(..)`
  receives `(&StreamContext, StopReason)` where it previously took only the
  stop reason. **Existing callers must add the parameter**, typically
  `.on_start(|_ctx| ..)` and `.on_end(|_ctx, reason| ..)`. `.on_token(..)` is
  deliberately unchanged and still takes `&str`: it fires per token, where an
  identity that is constant for the whole round would be repeated noise.
- `TurnLifecycle` and its struct variants are now `#[non_exhaustive]`, so a
  downstream `match` needs a wildcard arm. These are observation events and
  later additions should not be breaking changes.
- TLS backend selection moved behind features. The ordinary *ring* stack is
  now the `tls-ring` feature and is part of the default set, so a default
  build is unchanged. **A `--no-default-features` build that relied on TLS
  must now name `tls-ring` (or `fips`) explicitly**, where it previously got
  the *ring* stack implicitly.
- `TurnLifecycle::TurnFinished` gained an `outcome` field. A subscriber
  matching the variant by its full field list must add `outcome` (or `..`);
  a subscriber only balancing starts against finishes can ignore it.

### Removed

- **The orphaned `ToolRegistry` path.** `ToolRegistry`, `RegisterTool`,
  `UnregisterTool`, `ListTools`, `ToolListResponse`, `RegisteredTool`,
  `InitToolRegistry`, `RegistryMetrics`, `RegistryMetricsSnapshot`, the
  one-shot `ToolExecutor` actor (`Execute`, `InitExecutor`), and the
  `ExecuteTool` / `ToolResponse` messages are gone. Nothing in the facade,
  the prompt loop, or the agents ever routed through them — the registry was
  a dead end that *looked* like the way to register a global tool while the
  real path did not exist. It is replaced, not merely deleted:
  `ActonAIBuilder::with_tool` and `ConversationBuilder::with_tool` (above)
  are the supported global and per-conversation registration paths, and both
  actually reach every prompt. Per-agent tool actors (`ToolActor`,
  `ExecuteToolDirect`, `ToolActorResponse`) are unchanged.

## 0.32.0 - 2026-08-19

### Added

- **Auto-compaction.** A turn that works through tools appends an assistant
  turn and every tool result on each round, and nothing bounded that growth:
  the per-turn truncation a `Conversation` applies runs *between* turns, not
  inside one, so a long tool loop eventually exceeded the provider's context
  window and failed mid-turn, after the earlier rounds were already paid for.
  When the history reaches a configurable fraction of the available budget the
  prompt loop now — between rounds, never mid-exchange — sends the older
  history back to the **same provider** with a fixed summarization prompt and
  splices the model's own summary in where the elided messages were, keeping
  the last few exchanges verbatim. This is deliberately not truncation:
  dropping the oldest exchanges silently erases the user's original request
  and the model has no way to know, whereas the summary tells it what it
  forgot. Configured with `auto_compact = true` (plus optional
  `compact_threshold` and `keep_recent_turns`) under `[context]`, or
  `.compaction(..)` on the builder; **off by default**, so an unconfigured
  runtime behaves exactly as before. A summarization that fails or is refused
  by the budget stalls compaction for the turn, which proceeds with its full
  history rather than a hole where its history used to be.
- **`acton_ai::memory::compaction`.** The policy as pure functions —
  `plan_compaction`, `summarization_messages`, `finish_compaction` — over
  validated newtypes (`CompactionThreshold`, `KeepRecentTurns`), so every
  decision is testable without a provider. Compaction never splits an
  exchange: an assistant turn carrying tool calls travels with the tool
  results answering it, because a `tool_use` with no matching `tool_result` is
  rejected by every provider for the rest of the conversation. It also
  declines whenever the summary would be no smaller than the text it replaces,
  which is what stops an already-compacted history from being rewritten — and
  paid for — on every round.
- **Compaction is transparent, everywhere it can be seen.**
  `TurnLifecycle::ContextCompacted` is broadcast on every pass with the token
  counts and the number of messages elided, alongside an `info` log;
  `CollectedResponse` gained `compactions` carrying a `CompactionRecord` per
  pass; the CLI's session store persists each record as a clearly marked
  summary message, so a stored session records that — and what — the model was
  told it forgot; and `acton-ai status` reports the running total once it is
  nonzero.

- **Checkpoint and resume.** A turn that dies with the process no longer
  loses its work. With a `[checkpoint]` section (or `.checkpoint(..)` on the
  builder) every prompt records its progress into a Turso/libSQL database:
  the conversation as the next round would send it, the rounds spent, the
  tools already executed — and, mid-round, a per-call ledger written before
  each tool starts and rewritten when it completes, one single-row upsert per
  change so the state and the record of it can never disagree. On restart the
  configured `ResumePolicy` decides what happens to interrupted turns:
  `abandon` (the default) marks them as a recorded outcome and runs nothing,
  `resume_on_request` leaves them for `interrupted_turns()` /
  `resume_turn(..)`, and `resume_auto` picks them back up in the background.
  A resume settles the interrupted round first — completed calls keep their
  stored results, unstarted calls execute — and then re-prompts with the
  accumulated results. Without the section nothing is recorded, no store is
  opened, and behavior is exactly what it was.
- **Per-tool idempotency declarations.** `ToolDefinition` carries an
  `idempotent` flag (default `false`; the pure and read-only built-ins —
  `read_file`, `glob`, `grep`, `list_directory`, `calculate`,
  `get_context_remaining`, `update_plan` — declare `true`). Crash
  recovery turns on it: a call that was mid-execution when the process died
  re-runs only if its tool is idempotent; otherwise it is NOT re-run, and the
  model is told its outcome is uncertain as that call's tool result.
- **`resumed` marker in the audit trail.** Every tool call executed by a
  resumed turn is stamped `resumed: true` in its audit entry, covered by the
  entry's hash. First-run entries keep their exact pre-existing byte shape,
  so trails written before the field existed still verify.
- **Tool-approval policy gate.** One choke point between "the model asked for
  a tool" and "the tool ran", covering built-ins, `#[tool]` functions and MCP
  tools uniformly. Rules — allowlist, denylist, per-turn invocation caps —
  come from `ToolPolicy` or a `[tool_policy]` section; an async
  `.on_tool_approval(..)` hook can approve, refuse with a reason, or rewrite
  the arguments, which makes a human in the loop possible. Patterns are exact
  names or a single trailing `*`, enough to name a whole MCP server. A refusal
  is an outcome, not an error: the tool does not run, the reason goes back to
  the model as that call's tool result, and the turn continues. Nothing is
  configured by default and an unconfigured runtime behaves exactly as before.
- **Tamper-evident audit trail.** Every tool invocation — allowed, refused, or
  failed — is appended to a JSONL file as one BLAKE3 hash-chained entry
  carrying the timestamp, correlation / conversation / turn IDs, tool name,
  redacted arguments, a bounded result summary, the approval decision and who
  made it, and the duration. One actor owns the chain and is the only writer.
  Secrets are redacted by key before an entry ever leaves the prompt loop, and
  the result summary is redacted too, so a tool that echoes its input cannot
  launder a secret past the argument redaction. A restarted process resumes
  the chain it already has, and refuses to start on a file that does not
  verify. Configured with `[audit]` or `.audit_to(..)`; off by default.
- **`acton-ai audit verify`.** Walks the chain and reports the first broken
  link, with `--file` and the global `--json`. Exit code 3 when the chain does
  not hold, distinct from the generic runtime error, so a monitoring check can
  tell "the evidence has been altered" from "the check could not run".
- **`ConversationId` on the wire.** `Conversation::id()` names a conversation
  and every audit entry its turns produce carries it, so the tool calls of one
  exchange can be grouped out of a shared trail.
- **`fips` cargo feature.** Routes every TLS connection the framework opens
  through the FIPS 140-3 validated AWS-LC module instead of *ring*, installed
  as the process-wide rustls default before anything can connect. Off by
  default and not gated in CI: it builds AWS-LC from source and needs CMake
  and Go, and it must be a release build because the module's power-on
  integrity self-test does not survive a debug build's relocations.
- **`get_context_remaining` built-in tool.** Lets the model ask how much of
  the context window is spent before it commits to something large.
  Registered with the other builtins, so `with_builtins()` offers it, and it
  answers `{total_tokens, used_tokens, remaining_tokens, percent_used}` —
  measured by the same estimator that decides truncation, against the window
  resolved at launch from per-provider `context_window_tokens`, then
  `[context] max_tokens`, then the built-in default. The live message state
  has exactly one owner, the prompt loop, so the loop measures at call time
  and injects the two numbers into the call's arguments; the tool itself is
  pure arithmetic, and the injected state never enters the conversation
  history.
- **`update_plan` built-in tool.** The model maintains a structured plan for
  the current task — `{steps: [{title, status}], note?}` with statuses
  `pending`/`in_progress`/`completed` — and every accepted update is broadcast
  on the broker as `PlanUpdated` (in `acton_ai::messages`, alongside the other
  stream and lifecycle events), carrying the turn ID, the round's correlation
  ID, the tool call ID, and the validated `Plan`. Subscribe an actor to it (on
  the builder, before `start()`) to render the model's progress; the chat REPL
  already does, drawing each update as an inline checklist. The prompt round
  loop owns the turn's current plan: it carries across every round of the tool
  loop and the turn's final plan is returned on `CollectedResponse::plan`. The
  tool runs no code and touches nothing: 2–32 steps, each title trimmed,
  non-empty, at most 200 characters, and distinct; at most one step
  `in_progress`. A single-step plan is refused outright — the tool's
  description tells the model to skip planning for trivial tasks, and the
  refusal tells it to split the work or not plan at all. Any refused plan goes
  back to the model as that call's tool result so it can correct itself on the
  next round; nothing is broadcast and the recorded plan stands. Included in
  `with_builtins()`, or named on its own with
  `.with_builtin_tools(&["update_plan"])`. The plan types and validation live
  in the new public `acton_ai::tools::plan` module.

### Changed

- `StatusReport` gained `turns_compacted`. Additive and `#[serde(default)]`,
  so an older client still deserializes a newer server's reply and
  `SCHEMA_VERSION` is unchanged.
- TLS backend selection moved behind features. The ordinary *ring* stack is
  now the `tls-ring` feature and is part of the default set, so a default
  build is unchanged. **A `--no-default-features` build that relied on TLS
  must now name `tls-ring` (or `fips`) explicitly**, where it previously got
  the *ring* stack implicitly.

### Fixed

- **Windows builds no longer break on the default feature set.** The `ipc`
  feature (the Unix-socket introspection transport) is now a no-op on
  non-Unix targets instead of a hard compile error from acton-reactive:
  the upstream `ipc` feature is enabled through a `cfg(unix)` dependency
  entry, and every `ipc`-gated code site now gates on
  `all(feature = "ipc", unix)`. Same philosophy as `sandbox-hardening`,
  which has always been a no-op off Linux. Relatedly, socket-path validation
  now accepts Unix-style absolute paths on Windows (`Path::is_absolute`
  demands a drive prefix there), so a config file shared across platforms
  still parses on a Windows build.
- **A refused resume can no longer reopen a finished turn.** Marking a failed
  turn's checkpoint now leaves terminal records — `Completed`, `Abandoned` —
  exactly as they are, so a pre-flight refusal (changed inputs, an abandoned
  record) no longer downgrades them to `Failed`, which would have made a
  finished answer re-executable and an operator's abandonment resumable.
- **A seeded resume keeps the record's original fingerprint.** Progress
  written by `resume_turn(..)` / `resume_auto` no longer stamps a fingerprint
  computed from the resumed builder's synthetic inputs, so the documented
  retry — re-issuing `.prompt(P).checkpoint(store, id)` after a crash-resume —
  still matches and replays instead of being refused as changed inputs.
- **One live owner per checkpoint.** The prompt loop claims its checkpoint ID
  (an in-process registry owned by the `MemoryStore` actor) before reading
  the record and releases it when the turn ends; a concurrent resume of the
  same ID — an operator's `resume_turn` against a live turn, a retry racing
  the `resume_auto` background task — is refused with `AlreadyRunning`
  instead of double-executing pending tool calls, and `interrupted_turns()`
  filters out records claimed by turns still running in this process.
- **The unattended resume sweep is bounded.** Each failed attempt increments
  the record's `resume_attempts`; once a `Failed` record reaches
  `max_resume_attempts` (default 3, settable on `CheckpointConfig` or as
  `max_resume_attempts` under `[checkpoint]`), `resume_interrupted()` — and
  therefore `resume_auto` — marks it `Abandoned` instead of re-dispatching,
  and re-paying for, the same failure on every process start. A deliberate
  per-turn `resume_turn(..)` is never subject to the ceiling.
- **Uncertain calls reach the audit trail.** A started, non-idempotent call
  the resume settlement declines to re-run is now recorded as an
  `AuditOutcome::Uncertain` entry (decider `settlement`), so the trail
  accounts for the one call whose first attempt died before it could write —
  previously the response's `tool_calls` showed a call the chain had no
  entry for.
- **Settlement re-execution matches the main loop.** A `Pending`
  `get_context_remaining` settled on resume now gets the loop-injected
  context state instead of erroring with "live conversation state is
  unavailable", and a settled `update_plan` updates the turn's plan and
  broadcasts `PlanUpdated`, exactly as the main round loop does.
- Removed the two `#[allow(clippy::cast_possible_truncation)]` suppressions
  in `memory::compaction`: `CompactionThreshold` now stores `f64` (so the
  TOML fraction is never narrowed at all — `get()` returns `f64`), and
  `trigger_tokens` clamps to the budget before a cast that is exact by
  construction.
- `PlanError` and `PlanTextError` are now `#[non_exhaustive]`, like every
  other error enum in the crate, so adding a validation rule stays a
  semver-compatible change.

## 0.31.0 - 2026-08-16

### Fixed

- **A malformed model response no longer wedges a conversation.** Several
  shapes a response can produce were rejected by the provider on *every*
  later turn rather than only the one that introduced them, because the bad
  message was replayed each round: a `tool_use` with no matching
  `tool_result`, a tool result answering no call, an empty assistant turn, a
  history that no longer opened on a user turn. A new provider-agnostic
  repair pass runs before serialization and returns a well-formed history
  unchanged. Recovering previously meant discarding the whole history.
- **Streaming tool calls work on the Anthropic client.** `content_block_start`
  and `content_block_stop` were discarded and `input_json_delta` ignored, so
  the streaming path — the default — dropped every tool call the model made
  and ended the turn as though it had chosen to answer instead. Fragments are
  now reassembled and the call is emitted when its block closes.
- Parallel tool calls no longer fail against Anthropic. Each result was sent
  as its own user message, but every result answering one assistant turn must
  ride in a single message, so any multi-tool round was refused.
- The empty text block emitted beside a `tool_use` is gone. Anthropic rejects
  it, and a tool call with no preamble text is the ordinary case.
- **A broken stream is reported as a failed round.** A stream dying mid-flight
  set `StopReason::EndTurn` and reported success, presenting a partial answer
  as a finished turn and leaving the failover chain and circuit breaker with
  nothing to act on. It now sets `StopReason::Error` and fails the round, so
  failover engages.
- A tool call whose arguments will not parse is an error on the OpenAI client
  rather than being dropped or defaulted to `{}`. A stream cut mid-JSON ran
  the tool against inputs the model never sent.
- Context-window truncation keeps tool exchanges intact. It could previously
  separate an assistant turn from the results answering it, or keep results
  whose call was gone — both refused by the providers, and again for the rest
  of the conversation.

### Behavior changes

- `ContextWindow::fit_messages` returns a repaired history: consecutive
  same-role turns are coalesced (their content joined), and structurally
  unsendable messages are dropped. It can therefore return fewer messages
  than before.
- `web_fetch` returns extracted text rather than raw markup for HTML
  responses, capped at 120k characters independently of the 5 MB download
  limit, and reports `extracted_as_text`. A tool result is replayed on every
  later round of a turn, so an unbounded one grew each request until the
  provider refused it or dropped the connection — the failure that motivated
  most of this release.
- **The circuit breaker is on by default.** Five consecutive failures on a
  provider open its circuit for thirty seconds, during which requests to it
  are refused with `LLMErrorKind::CircuitOpen` instead of being sent. A
  provider failing five times in a row should fail fast rather than be
  hammered, but this is new behavior for existing configurations: opt out per
  provider with `ProviderConfig::without_circuit_breaker()` or
  `enabled = false` under `[providers.<name>.circuit_breaker]`. Failover
  chains and `fallback_model` change routing and stay opt-in.

### Breaking changes

- `LLMStreamEnd` gains a `model` field carrying the model that actually served
  the round, which is not the configured one when a rate limit degraded it.
  Struct literals of it need updating; field access is unchanged.
- `ActonAIErrorKind` gains an `AllProvidersFailed` variant, so exhaustive
  matches on it need a new arm.
- `CostAccountant::spawn` takes a third argument: the optional `BudgetConfig`
  to enforce. Facade users are unaffected.
- `UsageSnapshot` gains a `budget` field, so struct literals of it need
  updating. Field access and the accessor methods are unchanged.

### Added

- `WebFetchTool::with_max_body_chars` to tune how much extracted text reaches
  the model, separately from the download cap.
- **Live introspection** over a Unix control socket, behind the new `ipc`
  feature, which joins the default set. `acton-ai status` asks a running
  process what it is doing — uptime, PID, each provider's model, health,
  circuit and failover chain, each MCP server's incarnation and restart count,
  turns started, turns refused, turns and tool calls in flight, spend against
  budget, and the current admission state — and `acton-ai pause`, `resume`,
  and `drain`
  change whether it takes new turns. Answering never goes through the prompt
  loop, so a wedged provider or an exhausted budget does not stop you finding
  out what is wrong.
- Admission control is compiled in whether or not `ipc` is: `ActonAI::pause`,
  `resume`, `drain`, and `admission_state()` are ordinary in-process state.
  A refused turn fails with `ActonAIErrorKind::TurnsNotAdmitted`, distinct from
  a provider failure, so a caller can tell "you paused me" from "it broke".
  Closing admission never interrupts a turn already running.
- `ActonAIBuilder::introspection()` / `introspection_at(path)` and an
  `[introspection]` TOML section arm the listener. Compile-time on is not
  runtime on: a control socket is a security surface, so nothing binds until
  one of these says so. The socket is created `0o600` under a `0700`
  directory, and a `socket_mode` granting anything beyond the owner is refused
  at launch.
- `ActonAIBuilder::drain_on_sigterm()` closes admission on `SIGTERM` and lets
  the turn in flight finish, and `introspection::sd_notify::notify_ready()`
  reports readiness to systemd under `Type=notify` — a hand-rolled datagram,
  no new dependency. `acton-ai heartbeat` reports how many due entries it left
  untouched in a new `entries_deferred` field rather than failing them.
- Named **failover chains**: `ProviderConfig::with_failover(["backup", "local"])`
  and `failover = [...]` in TOML. When a provider cannot serve a round the
  prompt loop re-dispatches the same round to the next candidate — new
  correlation ID, its own budget check, its own round span and latency sample.
  Only the entry provider's chain is consulted, so there are no transitive
  chains and no cycles to reason about. When every candidate is exhausted the
  turn fails with `ActonAIError::all_providers_failed`, whose message names
  each candidate and why it was skipped or how it failed.
- A **per-provider circuit breaker**, held as pure state inside each
  `LLMProvider` actor rather than in a shared registry. Configure it with
  `ProviderConfig::with_circuit_breaker(CircuitBreakerConfig::new(5,
  Duration::from_secs(30)))` or `[providers.<name>.circuit_breaker]`. Open →
  half-open is computed lazily from the clock, never timed, and the half-open
  probe is the next real request — no synthetic traffic is ever sent.
- **Model degradation on rate limits**: `ProviderConfig::with_fallback_model`
  / `fallback_model` re-dispatches to a cheaper model on the *same* provider
  while an API-reported rate limit is in force, and returns to the primary
  model on its own once the limit clears. `UsageReport.model` and the round
  span both carry the model that actually served.
- `FailoverEvent` broadcasts — `CircuitOpened`, `CircuitClosed`, `FailedOver`,
  `ModelDegraded` — surfaced through `ActonAIBuilder::on_failover_event` and
  counted by the telemetry actor as `acton_ai.failover.events` with `kind` and
  `provider` attributes.
- `CheckHealth` asks a provider for its `ProviderHealth`. The prompt loop only
  asks when a chain is configured, so a runtime without one performs no extra
  round trips.
- Launch-time validation for chains: unknown or self-referencing members,
  duplicates, a zero failure threshold or cooldown on an enabled breaker, and
  a `fallback_model` identical to the provider's own model are all refused
  before anything is spawned.
- `ActonAI::provider_failover(name)` exposes the chain configured for a
  provider, and `acton-ai config` renders the resolved failover, breaker, and
  fallback-model settings.
- OpenTelemetry export behind the new `otel` feature, which joins the default
  set. Every prompt loop run becomes an `acton_ai.turn` span with an
  `acton_ai.llm_round` child per provider dispatch and an `acton_ai.tool`
  child per tool execution, parented explicitly rather than through ambient
  context. Metrics cover tokens (`acton_ai.tokens`, split by kind), requests,
  rate limits, budget events, round latency, time to first token, and tool
  duration.
- `ActonAIBuilder::telemetry_otlp("http://localhost:4318")` for the common
  case, `ActonAIBuilder::telemetry(Telemetry::otlp(..).service_name(..)
  .metrics_interval_secs(..).header(..))` for the rest, and a `[telemetry]`
  TOML section with the same shape. A builder-set telemetry replaces the TOML
  section wholesale.
- `ActonAIBuilder::telemetry_from_globals()` emits into OpenTelemetry
  providers the surrounding application already installed, instead of
  installing competing ones. That application keeps the lifecycle, so
  `shutdown()` deliberately neither flushes nor shuts those providers down.
- `ActonAIBuilder::telemetry_guard(guard)` plus the public
  `telemetry::install_with_exporters` assemble the providers around any
  exporters you supply — a different protocol, a file, an in-memory recorder —
  with this runtime owning their lifecycle.
- `ActonAI::shutdown` flushes telemetry **after** the actors stop, so the
  final broadcasts are recorded rather than dropped with the last batch.
- `ActonAI::provider_model(name)` exposes the model a configured provider
  serves.
- Tool arguments and results are never recorded on spans, and correlation and
  agent IDs are recorded on spans only, never as metric attributes. Both are
  deliberate: the first is unbounded user data, the second would create one
  time series per request.
- The OTLP transport is HTTP/protobuf over reqwest's blocking client. No gRPC
  or tonic stack is pulled in, and the blocking client is required rather than
  incidental — `BatchSpanProcessor` and `PeriodicReader` export from a plain
  `std::thread` where an async client would have no reactor.
- A `[telemetry]` section parses in builds without the `otel` feature and
  fails the launch naming the missing feature, rather than being silently
  ignored.
- Spending budgets. `Budget` sets a process-wide cap and/or per-provider caps;
  the prompt loop asks the accountant before every provider dispatch and fails
  with `ActonAIErrorKind::BudgetExceeded` once a ceiling is reached. The check
  is pre-flight, so a refused request costs nothing — but a request already in
  flight when the ceiling is crossed still completes. A cap is a circuit
  breaker, not an exact meter.
- `ActonAIBuilder::budget_usd(5.00)` for the common case,
  `ActonAIBuilder::budget(Budget::usd(5.00).provider("claude", 2.00)
  .warn_at_percent(50).allow_unpriced())` for the rest, and a `[budget]` TOML
  section with the same shape. A builder-set budget replaces the TOML section
  wholesale.
- `ActonAIBuilder::on_budget_event` runs a callback for every `BudgetEvent`;
  `ThresholdCrossed` (default 80%, configurable, 0 disables) and `Exceeded`
  are broadcast on the broker, so low-level users can subscribe directly. Each
  fires once per scope.
- `UsageSnapshot::budget` carries a `BudgetStatus`: limit, spend, remaining
  and percent used per scope, with `*_usd()` display helpers. `None` when no
  budget is configured, never a budget with nothing spent against it.
- `ActonAIBuilder::pricing(name, ModelPricing)` — the programmatic twin of
  `[providers.<name>.pricing]`, and what makes a budget possible without a
  config file.
- `accounting::dollars_to_microusd`, the shared dollar boundary;
  `dollars_per_mtok_to_microusd` now delegates to it so caps and prices round
  identically.
- `ActonAIError::budget_exceeded` and `ActonAIError::is_budget_exceeded`.

### Changed

- Budgets fail closed. A budget with `usage_tracking(false)`, a budget
  alongside a configured provider with no pricing, or a cap naming a provider
  that was never configured all fail the launch, naming the exact knob to
  change. `Budget::allow_unpriced()` accepts the pricing blind spot
  explicitly, counting that usage as $0. Unpriced usage that reaches the
  accountant at runtime refuses the next request.

## 0.30.0 - 2026-08-12

### Breaking changes

- Removed the Hyperlight sandbox. The sandbox abstraction is now backed by
  `ProcessSandbox`, a portable subprocess-based sandbox with OS-level
  hardening where available (landlock + seccomp on Linux kernels 5.13+).
- Removed builder methods `with_hyperlight_sandbox`,
  `with_hyperlight_sandbox_config`, `with_sandbox_pool`, and
  `with_sandbox_pool_config`. Use `with_process_sandbox` or
  `with_process_sandbox_config` instead.
- Removed the `rust_code` builtin tool. It relied on Hyperlight's hardware
  isolation to execute user-generated compiled Rust; no coherent portable
  replacement exists yet. Track the follow-up issue if you need it.
- Sandboxed builtin tools now actually execute through the sandbox factory
  when one is configured. Previously the sandbox plumbing existed but was
  never reached through the facade API — `.with_hyperlight_sandbox()`
  silently ran tools in-process.
- Replaced `SandboxFileConfig` TOML keys `pool_warmup`, `pool_max_per_type`,
  and `max_executions_before_recycle` with `hardening` (values: `"off"`,
  `"besteffort"`, `"enforce"`). Old keys are ignored rather than rejected,
  so existing TOMLs still parse.
- Removed the `ConfigureSandbox` message and the `sandbox_factory` field on
  `ToolRegistry`. The registry-routed sandbox wiring was never reachable —
  nothing sent `ConfigureSandbox` and the factory was always `None`. The
  facade drives sandboxing directly through `PromptBuilder::use_builtins()`
  now. `ToolRegistry::ExecuteTool` runs tools inline; the `ToolConfig::sandboxed`
  flag is advisory metadata for the facade and is ignored by the registry.

### Added

- `#[tool]` attribute macro: annotate an `async fn` and get a `Tool`
  implementation derived from its signature. The tool's name is the function
  name, its description is the doc comment, and its JSON Schema has one
  property per parameter, with `Option<T>` parameters left out of `required`.
  Register with `PromptBuilder::add_tool`. The annotated function is emitted
  unchanged, so it stays independently callable and testable. Available under
  the new `derive` feature, which is on by default and independent of
  `sandbox-hardening`. A missing doc comment is a compile error.
- `Tool` trait (`acton_ai::tools::Tool`) and `PromptBuilder::add_tool`, for
  registering a tool that carries its own name, description, schema, and
  executor. `add_tool` rather than `with_tool` because the latter already
  means "a `ToolDefinition` plus a closure" and Rust cannot overload on arity.
- `acton-ai-macros` companion crate, backing the `#[tool]` macro. The
  repository is now a two-member workspace. **Release order: `acton-ai-macros`
  must be published before `acton-ai`.**
- Crate-root re-export of `serde_json`, so code generated by `#[tool]` resolves
  it without the downstream crate needing its own dependency.

- `ProcessSandbox` implementation under `src/tools/sandbox/process/`. The
  parent re-execs the current binary as a child with `ACTON_AI_SANDBOX_RUNNER=1`,
  exchanges length-prefixed JSON over stdin/stdout, enforces a wall-clock
  timeout, and kills the child's process group on overrun. The child
  applies `setrlimit` ceilings (address space, CPU, file size) before
  dispatching the requested tool.
- New `sandbox-hardening` Cargo feature (default-enabled on Linux,
  compiled out elsewhere). When active, the child additionally applies a
  best-effort `landlock` ruleset and a `seccompiler` filter before running
  user-provided tool arguments. On kernels without landlock/seccomp
  support the feature logs a warning and falls back to rlimits-only.
- Builder methods `with_process_sandbox()` and
  `with_process_sandbox_config(ProcessSandboxConfig)` on `ActonAIBuilder`.
- `examples/process_sandbox.rs` replaces the retired `bash_sandbox`
  example and demonstrates sandboxed bash tool calls end-to-end.
- `[defaults]` TOML block and `ActonAIDefaults` type, currently carrying
  `max_tool_rounds`. Framework-wide default for the agentic tool-call
  loop now cascades through `DEFAULT_MAX_TOOL_ROUNDS` (10) → `[defaults]`
  → `ActonAIBuilder::max_tool_rounds(n)` → per-prompt
  `PromptBuilder::max_tool_rounds(n)`. Previously the cap was hardcoded
  at 10 with no way to raise it for chat/conversation flows.
- `ActonAI::default_max_tool_rounds()` getter exposes the resolved value
  for introspection. `PromptBuilder::current_max_tool_rounds()` returns
  the value that will actually be enforced for this request.

### Changed

- Release and CI workflows now target Linux (x86_64 + aarch64), macOS
  (Intel + Apple Silicon), and Windows x86_64. The previous `x86_64-linux`
  hard-scoping (required by Hyperlight's KVM dependency) is gone.
- Minimum `acton-reactive` is now 9.1 (was 9.0), for the scheduled-send
  facility (`send_after` / `send_at` / `send_every`).

### Internal

- The LLM provider's rate-limit drain timer now uses acton-reactive 9.1's
  `send_at` instead of a detached `tokio::spawn` + `sleep`. The schedule is
  owned by the runtime, ends with the provider actor, and the
  `drain_scheduled` guard flag became the held `ScheduledSend` itself.
- `Cargo.toml` declares an explicit single-package `[workspace]`, so a
  checkout nested under another checkout (e.g. a git worktree in
  `.claude/worktrees/`) resolves as its own workspace root.

- Deleted `guests/` workspace (hyperlight no_std guest binaries:
  `shell_guest`, `http_guest`).
- Deleted `src/tools/sandbox/hyperlight/` and `src/tools/compiler/`.
- Collapsed `build.rs` to a no-op; guest compilation is no longer part of
  the build.
- Dropped the `hyperlight-host = "0.12"` dependency.
