# Providers and budgets

Configure a provider in `./acton-ai.toml` or `~/.config/acton-ai/config.toml`. The CLI and Rust builder can read the same file. Use `acton-ai config --json` to see which settings apply. See [provider setup](https://govcraft.github.io/acton-ai/docs/providers-and-configuration) for OpenAI and Anthropic credentials.

## Load a configuration

This example uses Ollama by default. It also defines a second provider named `claude`. Set `ANTHROPIC_API_KEY` in the environment if you include that entry.

```toml
default_provider = "ollama"

[providers.ollama]
type = "ollama"
model = "qwen3:4b-instruct"
base_url = "http://127.0.0.1:11434"
timeout_secs = 300
top_k = 40

# Optional. Ollama and OpenAI-compatible providers have no client-side cap by default.
# [providers.ollama.rate_limit]
# requests_per_minute = 100
# tokens_per_minute = 0

[providers.claude]
type = "anthropic"
model = "claude-sonnet-4-20250514"
api_key_env = "ANTHROPIC_API_KEY"

# Uncomment to route failed requests to the configured local provider
# or to try a cheaper model when the current one is rate limited.
# failover = ["ollama"]
# fallback_model = "claude-haiku-4-5"
```

In a Rust application, import `use acton_ai::prelude::*;` and call `from_config()` on the builder.

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .from_config()?
    .launch()
    .await?;
```

To choose providers in code, register them by name. The prompt's `provider` selection overrides the default for that request.

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .provider_named("local", ProviderConfig::ollama("qwen3:4b-instruct"))
    .provider_named("cloud", ProviderConfig::anthropic(std::env::var("ANTHROPIC_API_KEY")?))
    .default_provider("local")
    .launch()
    .await?;

// Use the default provider.
runtime.prompt("Summarize this").collect().await?;

// Use the named provider for this turn.
runtime.prompt("Analyze this code").provider("cloud").collect().await?;
```

## Use your ChatGPT plan

A provider of `type = "chatgpt"` sends its requests on your ChatGPT plan. It needs no API key. You sign in once:

```sh
acton-ai login chatgpt
```

Your browser opens OpenAI's sign-in page, where you approve acton-ai by name. The command waits, then prints the account that signed in and the models on your plan. Pass `--no-browser` to get the address to open yourself. The browser has to run on the same machine, because OpenAI sends it back to an address on `127.0.0.1`.

At a terminal it then asks which of those models to use and adds the provider to your config file: the one this run read, or your own under the user configuration folder when there is none. Press Enter to leave the file as it is. If other providers are configured it asks whether the plan should be the one used when none is named. The file gets a type and a model, never a token.

```sh
acton-ai login chatgpt --model gpt-5.2                  # add it without being asked
acton-ai login chatgpt --model gpt-5.2 --make-default   # and use it when no provider is named
acton-ai login chatgpt --model gpt-5.2 --token-cap 2000000   # with a cap in tokens
acton-ai login chatgpt --no-setup                       # sign in only
```

A config with a dollar budget cannot cover a plan, which has no price, and acton-ai does not start with a provider its budget cannot see. So where your file has a dollar budget and no `allow_unpriced = true`, `login` does not add the provider without a [cap in tokens](#capping-a-provider-in-tokens). At a terminal it asks for one and writes it as `chatgpt_tokens` under `[budget]`; press Enter and the file stays as it is. Without a terminal, `--model` alone leaves the file alone and prints the lines to add, and `--token-cap <TOKENS>` writes the provider and the cap together. The cap counts every provider on your plan. When it replaces another, `login` says both numbers, and it names each provider that a lower cap of its own still stops sooner.

Without a terminal and without `--model`, no file is changed. A model that is not on your plan is refused with the list of those that are; the sign-in stands. When a provider already uses the plan, `--model` changes its model and nothing is added. This is what ends up in the file:

```toml
[providers.chatgpt]
type = "chatgpt"
model = "gpt-5.2"   # one of the models `login` listed
```

- **Who can use it.** This is OpenAI's [Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source) for open-source apps that run on your own machine. It is a preview, and OpenAI names ChatGPT Plus and Pro as the plans that qualify. A paid or remotely hosted product built on acton-ai is not covered and needs its own agreement with OpenAI.
- **What it uses.** Requests count against your plan's limits, which you can see at <https://chatgpt.com/settings/usage>. When the limit is reached the run fails and says so. A chat on the plan says so when it starts, and the row under its box reads `ChatGPT plan` with the tokens used, against your token cap when you set one, where another provider shows dollars. `/receipt` says the same for a turn.
- **Where the sign-in is kept.** In `chatgpt` under the user configuration folder (`~/.config/acton-ai` on Linux), in files only you can read. It is never written to a config file, a log, a run record or a receipt. Every copy of the CLI on the machine shares it.
- **Kept from the agent.** No built-in tool may read or change that folder, on any run, whichever model the run uses and whether or not you are signed in. The file tools (`read_file`, `write_file`, `edit_file`, `grep`, `glob`, `list_directory`) refuse it, also through a link, on every system.
  - *The shell, with the sandbox (Linux).* A command is given everything around the folder and not the folder. If you start `acton-ai` in a folder that contains it, such as your home folder, the sandbox has to give the folders on the way down entry by entry: a command can read and change what is already in `~`, `~/.config` and `~/.config/acton-ai`, but cannot list those three folders or create, replace or delete an entry directly in them, and does not see an entry made there after the command started. The run says so when it starts, and a refused command is told why. Each command then starts a little slower, by about 4 ms for every thousand entries in those folders (measured: 18 ms for 5,000). A project folder has none of these limits.
  - *The shell, without a working sandbox* (`[sandbox] enabled = false`, macOS, Windows, an old kernel). A shell command can read any file you can. Started in a folder that contains the sign-in, every shell command is asked about, with no "always", and a run that asks nobody (`--approval auto`, a job's own list of tools) does not start there. Started anywhere else, the run starts and says once that nothing keeps a command from your files. A person reading each command is not a guarantee.
  - *Not covered.* An MCP server, a tool of your own and a command you type yourself with `!` run outside the sandbox, with your own access.
  - *The desktop app's sign-in.* It is a separate one, in `acton-ai-desktop/chatgpt` of your configuration folder. The command's tools are kept out of it in the same way, whether or not you use the desktop app.
  - `ACTON_AI_CHATGPT_DIR` names another folder to keep the sign-in in.
- **Signing out.** `acton-ai logout chatgpt` ends the session at OpenAI and removes it from the machine. In a chat, `/logout` does the same.
- **Signing in from a chat.** A chat you type into starts even when nobody is signed in, and says so. `/login` opens the browser, shows the address on a line of its own so that it can be copied whole, and waits; Esc gives the sign-in up and the chat goes on. `/settings` lists whether someone is signed in, without naming the account, and follows `/login` and `/logout`. The same chat can answer as soon as you are signed in, and a message that failed for want of a sign-in is sent again with `/retry`. Over SSH, set `ACTON_AI_NO_BROWSER=1` so that no browser is tried on the far machine; the page still has to be opened on the machine the chat runs on, as with `login --no-browser`.
- **Runs without a person.** Only `login` opens a browser. A job, an eval or a one-shot `chat -m` that needs the sign-in and finds none stops with exit code 10, `sign_in_required`. So does one whose sign-in ends while it runs, when no other provider is in its chain to take over.
- **Limiting use.** A plan has no price, so a dollar budget does not cover it. Set a token cap on the sign-in, which holds every provider that uses it: see [Capping a provider in tokens](#capping-a-provider-in-tokens).
- **Settings it does not take.** `temperature`, `top_p`, `top_k`, the penalties, `seed` and `stop_sequences` are refused by name, and `max_tokens` is not sent. Set `reasoning_effort` to steer the model.
- **`base_url` is refused.** The token goes to OpenAI's API and nowhere else. A config file is not always written by the person who runs the program: a cloned repository can carry one.

## Sampling and rate limits

For llama-server, vLLM or a similar endpoint, choose `type = "openai-compatible"`.
That provider, Ollama and Anthropic receive `top_k` when set. The OpenAI
provider omits it even if you override the URL.

```toml
[providers.judge]
type = "openai-compatible"
base_url = "http://localhost:8080/v1"
model = "thinking-model"
top_k = 64
reasoning_effort = "high"
```

Both `chat` and `run-job` use the selected provider's settings.

### Responses or Chat Completions

OpenAI answers prompts on two APIs. Its newest models take tool calls only on
the Responses API, or on Chat Completions only with reasoning turned off. So a
`type = "openai"` provider at OpenAI's own address, regional addresses such as
`eu.api.openai.com` included, is sent Responses requests. At any other
`base_url` it is sent Chat Completions requests. `api` chooses. An
`openai-compatible` server that has a Responses API can be given it too. If a
model on such a server reasons and its reasoning does not come back sealed, add
`extra_body = { include = ["reasoning.encrypted_content"] }`. OpenAI needs no
such line.

```toml
[providers.openai]
type = "openai"
model = "gpt-4o"
api_key_env = "OPENAI_API_KEY"
api = "chat-completions"    # or "responses"
```

What to know about Responses:

- **`seed`, `stop_sequences`, `frequency_penalty` and `presence_penalty` have
  no field there.** Setting one is an error that names it and the line above,
  given before any request: when the program starts, when `run-job`, `eval`
  or `/again` begins, or when a prompt sets it. An evaluation that needs a
  seed needs `api = "chat-completions"`.
- **OpenAI is asked not to keep the conversation** (`store: false`). The
  history travels with each request, so a saved chat can go on over the other
  API after a change.
- **A model that reasons gets its reasoning back** with the results of its
  tool calls, for the rest of the turn, in a form only OpenAI reads. It is
  written nowhere.
- **`extra_body` holds the fields of a Responses request.** `reasoning` and
  `text` are merged with what Acton AI puts there. `input`, `instructions`,
  `max_output_tokens`, `store`, `previous_response_id`, `conversation` and
  `background` are refused. When OpenAI refuses a key that you set there, the
  error reminds you of `api`, since the key may belong to Chat Completions.
- **`max_tokens` is sent as `max_output_tokens`**, which covers the reasoning
  as well as the answer.

A [run record](cli.md) names the API of each request, as `api` on the round
and on each of its attempts. In Rust, use
`ProviderConfig::with_api(OpenAiApi::ChatCompletions)`, and
`ActonAI::check_sampling` to check settings before you start a run.

### Reasoning effort

`reasoning_effort` is one of `"none"`, `"minimal"`, `"low"`, `"medium"`,
`"high"`, `"xhigh"` or `"max"`. Omit it to keep the model's own default.

Which levels there are depends on the model:

| Provider | Levels |
|---|---|
| `anthropic`, Claude 4.7 and later | `low`, `medium`, `high`, `xhigh`, `max`. Several also take `none`. |
| `anthropic`, Claude Opus 4.6 and Sonnet 4.6 | `none`, `low`, `medium`, `high`, `max` |
| `anthropic`, Claude Opus 4.5 | `none`, `low`, `medium`, `high` |
| `anthropic`, older models, Haiku 4.5 and Sonnet 4.5 | none of them |
| `openai` and `chatgpt` | the levels on the model's own page, such as `none` to `xhigh` for GPT-5.5 and `low` to `max` for GPT-6 Astra |
| `ollama` | what the server names for the model. Where it names none, every level but `none` means thinking on. |
| `openai-compatible` | all seven are passed on, and the server decides |

What happens with a level that the model is known to lack:

- **On the provider, and the model has other levels:** the program does not
  start, and the error names the levels there are.
- **On the provider, and the model takes none:** the program starts, says so,
  and sends none.
- **With a `fallback_model` that lacks it:** the fallback gets the highest
  level it has below yours, or none. The program says which when it starts.
- **For one prompt or one chat:** the request is refused before it is sent,
  with the levels there are.

The lists for Anthropic and OpenAI are kept in this library, so a model newer than
your version is offered every level its family could have, and the service has
the last word.

For Claude the level is sent as `output_config.effort`, and a model that has
adaptive thinking is asked to think. `max_tokens` covers the thinking as well
as the answer, so leave room for both. While one turn runs its tools, Claude's
thinking blocks go back to it with their signatures, each where it stood. They
are kept in memory for that turn only, and written nowhere. If Anthropic
refuses one, the request is sent once more without any and the log has a
warning. Reasoning is billed as output.

### A fixed answer format

`SamplingParams::with_response_format` holds the answer to a JSON Schema. For a
Claude model it is sent as `output_config.format`, on Opus and Haiku 4.5 and
later, Sonnet 4.6 and later, and every Fable. Older Claude models have no such
setting, and it is left out. Anthropic takes only a part of JSON Schema, so the
schema is sent in the form it accepts, and limits such as `minimum` are told to
the model in words. Check the answer against your own schema. For a typed
answer that is checked for you, use
[`extract`](tools.md#structured-output).

## Override settings for one call

Pass `--seed`, `--temperature`, `--max-tokens` and
other sampling options directly to `chat` or `run-job`. A flag wins over the
job's setting, then the provider's. `--provider` also overrides the job.
For other settings, use `--set` to edit a TOML key for this invocation.
`--unset` removes an existing key before assignments are applied.

```bash
acton-ai --set providers.judge.timeout_secs=90 chat --provider judge --seed 43 -m "Check this claim."
acton-ai --set 'jobs.write.tools=[]' run-job write --temperature 1 --seed 43 < draft.txt
```

Use `config --json` with the same `--set` and `--unset` options to preview
the settings. The file stays unchanged. See the
[job and configuration guide](https://govcraft.github.io/acton-ai/docs/running-jobs)
for supported flags, precedence and a retry example.

## Model-specific request fields

Add an `extra_body` object using the server's own field names. For example,
on a server with an adapter loaded at scale zero, enable it only for one job.

```toml
[jobs.write]
system_prompt = "Edit the supplied paragraph. Return only the revision."
message_template = "{{input}}"
tools = []
extra_body = { lora = [{ id = 0, scale = 1 }] }
```

```bash
acton-ai run-job write --extra-body '{"lora":[{"id":0,"scale":0.5}]}' < draft.txt
```

The key `lora` goes directly into the provider request. A flag on `chat` or
`run-job` wins over job settings, then provider settings. Each key replaces
the entire value, including nested objects and arrays. Fields managed by the
client, including `model`, `messages`, `tools` and `stream`, are reserved.
Use [`ProviderConfig::with_extra_body` or `SamplingParams::with_extra_body`](../../crates/acton-llm/README.md#model-specific-request-fields)
in Rust. `PromptBuilder::extra_body` and `ConversationBuilder::extra_body`
accept a validated `ExtraBody`.

## Prompt caching on Anthropic

Each request in a conversation repeats the ones before it. Anthropic charges
a fraction of the input price for a prompt it still holds, but only where the
request marks it. Acton AI marks every request to an `anthropic` provider: the
tools, the system prompt, the history up to the last question, and the
history up to the end. A request with no tools that opens a conversation marks
the system prompt alone, since nothing is likely to follow it.

There is nothing to set. What to know:

- A write costs a quarter more than plain input, and the held prompt lasts
  five minutes from its last use. A turn that calls tools gains from the
  second request. A single request that offers tools and is never followed up
  costs up to a quarter more for its input.
- Prompts under a minimum length are not held. The minimum depends on the
  model, and Anthropic says nothing when a prompt is under it.
- The part before a change is still read. A new tool changes everything after
  it. An edited AGENTS.md, a new project memory or a new day changes the
  system prompt and the history, not the tools.
- `cache_read_tokens` and `cache_creation_tokens` in the
  [run record](cli.md) show what was read and written.

To turn it off for a provider:

```toml
[providers.claude]
type = "anthropic"
prompt_caching = false
```

In Rust, use `ProviderConfig::without_prompt_caching()`. To place marks
yourself, put `cache_control` in `extra_body`; Acton AI then adds none. Other
providers ignore the setting. OpenAI caches without being asked.

## Reasoning and rate limits

The runtime keeps provider reasoning out of answer text and conversation
history. To read it separately, use the [acton-llm client](../../crates/acton-llm).
Reported `reasoning_tokens` already count toward `output_tokens`. On streams
with repeated finish markers, the client records trailing usage and processes
each tool call once.

A model on a ChatGPT plan that reasons before it calls a tool gets that
reasoning back with the tool's result, for the rest of the turn. OpenAI
returns it in a form only its API reads; the runtime keeps it on the message
that holds the calls, sends it to that provider and no other, and writes it
nowhere: not to a run record, a session or the progress a turn resumes from.
A turn resumed after a crash, and the next turn of a conversation, go on
without it. A client of your own can do the same by returning
`LLMClientResponse::with_reasoning_state`. An `openai` provider on the
[Responses API](#responses-or-chat-completions) works the same way.

Ollama and OpenAI-compatible providers have no default client-side request
cap. Anthropic and OpenAI default to 50 requests per minute. An explicit
`rate_limit` table requires both fields. Only `requests_per_minute` controls
queueing, and zero disables that cap. The runtime still backs off on HTTP 429.

## Several models under one provider

A provider's entry names its main model. Add a table under `models` for each further model you use at the same address with the same key or sign-in:

```toml
[providers.claude]
type = "anthropic"
model = "claude-sonnet-5-6"
api_key_env = "ANTHROPIC_API_KEY"
reasoning_effort = "medium"

[providers.claude.models."claude-opus-5-6"]
reasoning_effort = "high"

[providers.claude.models."claude-haiku-5-5"]
max_tokens = 4096
```

A further model is called by the provider's name, a slash and its own: `claude/claude-opus-5-6`. That name works wherever a provider's name does: `--provider`, `default_provider`, `failover`, `/model`, `[budget.providers]` and `PromptBuilder::provider`. `runtime.providers()` lists it after the main model, and its `service` is `claude`.

In a chat, `/model` shows which models a provider has and [adds the one you choose](cli.md#a-model-that-is-not-in-your-configuration) to the file.

| A further model | Fields |
|---|---|
| May set | `max_tokens`, `timeout_secs`, `temperature`, `top_k`, `top_p`, `frequency_penalty`, `presence_penalty`, `seed`, `stop_sequences`, `reasoning_effort`, `extra_body`, `context_window_tokens`, `pricing` |
| Takes from the provider when it does not set them | All of those but the price and the window. `extra_body` is laid over the provider's, one top-level key at a time |
| Never takes from the provider | `pricing` and `context_window_tokens`, which are facts about one model |
| Can't set | `type`, `base_url`, `api_key_env`, `api`, `failover` and the rest of what belongs to the provider. The file is refused |

- **Reasoning effort:** a provider's effort that a further model doesn't take is left out for that model, with a warning at the start. An effort written in the model's own table must be one it takes.
- **Failover:** a further model uses its provider's `failover` list, without itself. The list may name another model of the same provider, such as `failover = ["claude/claude-haiku-5-5"]`.
- **Rate limit:** the models share the provider's `rate_limit`. With 100 requests a minute, all of them together send 100, and a request that has to wait is sent in the order it was asked for, whichever model it is for. When the service itself refuses a request with a rate limit (HTTP 429), only the model that got the refusal waits, because most services limit each model on its own.
- **Circuit breaker:** each model has its own.
- **Caps:** a cap on the provider covers all its models together, as described under [Capping a provider](#capping-a-provider-and-its-models). Under a cap in dollars each model needs its own `pricing`.
- **Names:** two providers with the same name are refused, so an entry called `claude/claude-opus-5-6` can't stand beside this one.

An acton-ai before 0.44 refuses a file that has a `models` table.

## Spending budgets

Acton AI checks a budget before sending each request. Configure prices per million tokens for every provider. Unpriced providers prevent launch unless you opt in with `Budget::allow_unpriced()`. Requests already in flight can finish after you reach the limit.

Add the following tables to the two-provider configuration above. Replace the illustrative prices with your actual rates.

Input that a provider reads from its cache or writes to it has rates of its own, `cache_read_per_mtok` and `cache_creation_per_mtok`. For an `anthropic` provider, a rate you leave out is Anthropic's usual share of the input rate: 1.25 times for a write and a tenth for a read. Some newer models read for less, so set `cache_read_per_mtok` from [Anthropic's price list](https://platform.claude.com/docs/en/about-claude/pricing) for an exact figure. For every other provider, a rate you leave out is the input rate, so cached input is never counted as free by accident and a cap stops early, not late. Write `0` for a provider that does not charge for it.

```toml
[providers.ollama.pricing]
input_per_mtok = 0.0
output_per_mtok = 0.0

[providers.claude.pricing]
input_per_mtok = 3.0
output_per_mtok = 15.0
cache_read_per_mtok = 0.30       # a tenth of input when left out
cache_creation_per_mtok = 3.75   # 1.25 times input when left out

[budget]
total_usd = 5.00
warn_at_percent = 80        # 0 disables warnings

[budget.providers]
claude = 2.00               # per configured provider name
```

### Capping a provider and its models

A cap under `[budget.providers]` or, in tokens, under `[budget.provider_tokens]` that names a provider holds everything spent on it, whichever of its [models](#several-models-under-one-provider) it went to. You can cap one model as well, under its full name:

```toml
[budget.providers]
claude = 5.00                       # all models of `claude` together
"claude/claude-opus-5-6" = 2.00     # this one, within the 5.00
```

A request must fit under both. With a ledger file, a cap on the provider also counts what the file holds for a model you have since taken out of the configuration.

### Capping a provider in tokens

A provider with no price, such as a ChatGPT plan, can't be held by a dollar cap: its spending would never reach it. Cap it in tokens instead.

```toml
[budget.provider_tokens]
local = 2000000             # per configured provider name
```

Every provider with `type = "chatgpt"` uses the same sign-in, and so the same plan. One cap holds them all together:

```toml
[budget]
chatgpt_tokens = 2000000    # all the providers on the ChatGPT sign-in
```

```rust
ActonAI::builder().budget(Budget::for_provider_tokens("local", 2_000_000))
ActonAI::builder().budget(Budget::for_chatgpt_tokens(2_000_000))
// or beside dollar caps for the priced providers
ActonAI::builder().budget(Budget::usd(5.00).chatgpt_tokens(2_000_000))
```

- Counted from the usage the provider reports: input, cached input read and written, and output, which includes reasoning. Once the count reaches the cap the next request to that provider is refused with `TokenCapReached`, for which `is_budget_exceeded()` is true. For the cap on the sign-in it is `SignInTokenCapReached`.
- A provider can have a cap of its own and be under the one on the sign-in. The one that is reached first refuses.
- A cap on the sign-in may stay in the file while no provider uses the sign-in, for one after you signed out. The program starts and says that the cap has nothing to count yet. A Rust application gets that as `LaunchEvent::BudgetNotice`, or from `runtime.budget_launch_notices()`.
- A token cap may stand alone, with no `total_usd`. Beside a dollar cap, the dollar cap covers the priced providers and the token cap covers its own, which then needs neither prices nor `allow_unpriced`. A dollar budget beside a ChatGPT plan with no token cap does not launch, and the message says what to add.
- `warn_at_percent` applies, and `on_budget_event` receives `TokenThresholdCrossed` and `TokensExceeded`. `usage().budget` reports the standing under `provider_tokens`, and that of the sign-in under `shared_tokens`. `usage().sign_in_use(..)` says what the providers on the sign-in used together.
- With a ledger file the count survives a restart, and each request sets its worst case aside first: its estimated input plus the provider's `max_tokens`. A ChatGPT plan is never sent `max_tokens`, so there it only sizes this estimate. A request that was cut short counts its whole estimate. The cap on the sign-in adds up, from the ledger, the providers that use the sign-in in this launch, by name. What a provider used that you have since renamed or removed, or that another program has under another name, is in the ledger and does not count against it.
- It never resets by itself. Like a dollar cap, it runs until you raise it or name a new ledger file.
- **What it does not see.** It counts what this run used, not what another run or ChatGPT itself did. It counts tokens, not what OpenAI counts against your plan, and a plan has limits of its own. In ChatGPT's settings you can let an app go on with credits after the plan limit is reached. That is real money outside this cap: check [your usage settings](https://chatgpt.com/settings/usage).

In Rust, the builder can set a budget and report when you reach a threshold.

```rust
use acton_ai::prelude::*;

let runtime = ActonAI::builder()
    .anthropic(std::env::var("ANTHROPIC_API_KEY")?)
    .pricing(DEFAULT_PROVIDER_NAME, ModelPricing::from_dollars_per_mtok(3.0, 15.0))
    .budget_usd(5.00)
    .on_budget_event(|e| eprintln!("budget: {e}"))
    .launch()
    .await?;

match runtime.prompt("hello").collect().await {
    Err(e) if e.is_budget_exceeded() => println!("{e}"),
    other => { other?; }
}

// Where the caps stand, alongside the usual token tallies.
let usage = runtime.usage().await?;
if let Some(budget) = &usage.budget {
    println!("{:?} left", budget.remaining_usd());
}
```

See the [budget example](../../examples/budget.rs) for per-provider limits and usage reports.

### Requests that are sent at the same time

What a request costs is known when it has ended, so several at once could each fit under a cap and cross it together. A request is therefore refused while others are on their way that, together with it, could use up what is left. The most one can cost is taken as one token for every three bytes of the request, plus the provider's whole `max_tokens` of output.

- The error is `OthersOnTheirWay`, for which `is_budget_exceeded()` is true. The cap is not reached: send the request again when the others have ended. To send more at once, lower `max_tokens` or raise the cap.
- A request that is alone on its way is never refused for its size, only once the cap is reached. A small cap with a large `max_tokens` works, one request at a time. That one request can cross the cap.
- The room is free again when a request ends, fails or is cancelled, also when its runtime is shut down first. What a cancelled request used is counted once its provider says how it ended.
- `prompt(..).wait_for_room()` lets a request wait for the others instead, first come first served. It is then refused only when the cap is reached. `conversation().wait_for_room()` does so for every turn of a conversation. The agents a waiting turn delegates to wait as well, and the wait doesn't count toward the time their task has. The chats of `acton-ai chat`, the trials of an evaluation and the runs of `/again` always wait.
- A request that waits is announced with `TurnLifecycle::WaitingForRoom`, and the end of its wait with `TurnLifecycle::WaitForRoomOver`. A chat session shows it as `Step::WaitingForRoom`, and counts the agents that wait in `agents_waiting_for_room`. Stopping the turn or closing the chat ends the wait and gives up the place.

With a ledger file, which the next section describes, the rules are stricter: a request that is alone is refused too when it does not fit.

### Keeping a budget across restarts

A budget is counted in memory, so a restarted process starts from zero. Name a ledger file and spending is written to it and counted by the next process.

```toml
[budget]
total_usd = 5.00
ledger = "spend.db"
```

```rust
ActonAI::builder().budget(Budget::usd(5.00).ledger("spend.db"))
```

- The cap covers everything in the file and never resets. To start a new period, name a new file.
- One process uses a file at a time. A second runtime that names a file in use fails to launch.
- Before each request, an estimate of the most it can cost is set aside: one token for every three bytes of the request, plus the provider's whole `max_tokens` of output. A request whose estimate does not fit under the cap is refused with an error for which `is_budget_exceeded()` is true. Set `max_tokens` to what you expect to need, because a large limit makes every estimate large.
- With several in flight, a request that does not fit beside them is refused even if it would fit once they finish. With `wait_for_room()` it waits for them instead, as described above. One that does not fit on its own is refused at once, or as soon as so much is spent that it no longer does.
- A request that waits is not in the file. What it can cost is set aside, and is on disk, before it is sent. A process that ends while something waits therefore leaves nothing to pay for it.
- What waits sees every request on the same books: all runtimes of the process that share them with `spend_on`. As a file has one process at a time, no other process has requests on their way that it could miss. What an earlier process left in flight is charged in full when the file is opened, and nothing waits for it.
- The estimate is not a guarantee. Unusual text can run to more tokens, and `extra_body` settings that raise the output limit or ask for several answers are not seen. A request that costs more than was set aside is charged what it cost.
- A request that was sent and then cancelled, cut off, or answered without usage is charged the whole amount set aside, because what the provider billed is not known. A request the provider refused costs nothing. A request in flight when the process dies is charged in full when the file is next opened.
- If the file cannot be opened the launch fails. If a write to it fails later, no further requests are sent.

`usage().budget` also says which cap stops a provider first. `nearest_dollar_cap(name)` looks at the one over everything, the one on the provider and, for a further model, the one on the provider it belongs to. `nearest_token_cap(name)` does the same for tokens, without the cap on the sign-in. Each has a `status` and says in `counts_others` whether others count under it too. `usage().spend_on(name)` is `spend()` against that dollar cap, ready to show.

An application that starts one runtime after another in the same process can hand the count on without a file: stop the first with `shutdown_with_usage(limit)`, which waits until every request it sent has ended and returns its last usage, call `to_carry()` on that (the usage is returned even when the stop fails; `stopped` says how the stop went), and give it to the next with `ActonAIBuilder::spend_carried(carried)`. Every cap goes on from there. So does `usage().spend()`, with a cap and without one: it prices what was handed on together with the new runtime's own requests, at the new runtime's rates, and sets `unpriced` when some of those tokens belong to a provider that has no price there. When a ledger file is named as well, the ledger wins and what was handed on is left out.

An application that runs several runtimes at once, such as one for each folder it works in, launches one that lasts as long as the application and the others beside it with `ActonAIBuilder::beside(&home)`, from the same configuration. `safe_start` with `SafeStart::to_share()` launches the first one: it has no tools and starts no MCP server, and its settings still say what the configuration says of those, since they are the settings of the others too. They have one set of settings: a change made through one of them counts in all, and what code set on a runtime stays its own. Where their configurations differ, the value in `home` is in force. The approval mode is the exception: a runtime is launched with the stricter of its own and the one in force, and its own reaches no other. A mode that a person sets later is the mode of all of them, and their word is asked for if it loosens any. `Approvals::watch_mode` has the one a runtime rules by, for a screen that shows it. They have one set of books too, so a cap holds for all of them, and also one count of a provider's requests per minute, one circuit breaker for each provider, one ChatGPT sign-in, one audit trail and one checkpoint store. A provider that `home` does not have is counted there too, and the launch fails if a cap in dollars would not see what it spends. `spend_on(&home)` shares the books and nothing else.

The cap holds for requests that several of them send at the same moment as it does for the requests of one runtime. Shut `home` down last. When it goes first, settings can no longer be read or changed, and the others' next request under a cap or on its sign-in fails and is not sent.

A provider that reports no usage is counted by estimate: one token for every three bytes sent and received, which overstates most text. So is a request that was sent and never finished: cancelled, timed out or cut off, also before anything came back. One that was refused, by the provider or by a connection that could not be made, is not counted. `usage()` says how many requests were counted that way in `estimated_requests`.

The [crash recovery example](../../examples/crash_recovery.rs) kills a process mid-task and checks the budget afterwards.

## Failover and circuit breaking

Use `failover` to try other providers in the same round when the selected provider cannot serve a request. The runtime charges usage to the provider that serves the request. Configure `fallback_model` if you want a different model when rate limited. Only include providers allowed to receive the prompt.

```rust
use acton_ai::prelude::*;
use std::time::Duration;

let key = std::env::var("ANTHROPIC_API_KEY")?;
let backup_key = std::env::var("ANTHROPIC_BACKUP_API_KEY")?;
let runtime = ActonAI::builder()
    .provider_named("claude",
        ProviderConfig::anthropic(&key)
            .with_failover(["claude-backup", "local"])
            .with_fallback_model("claude-haiku-4-5")   // used when rate limited
            .with_circuit_breaker(CircuitBreakerConfig::new(5, Duration::from_secs(30))))
    .provider_named("claude-backup", ProviderConfig::anthropic(&backup_key))
    .provider_named("local", ProviderConfig::ollama("qwen3:4b-instruct"))
    .default_provider("claude")
    .on_failover_event(|e| eprintln!("failover: {e}"))
    .launch()
    .await?;

match runtime.prompt("hello").collect().await {
    // The error lists the providers and their failures.
    Err(e) if e.is_all_providers_failed() => println!("{e}"),
    other => { other?; }
}
```

By default, five consecutive failures open the circuit for thirty seconds. The next request after the cooldown tests whether the provider has recovered. Only what a provider that is down could cause counts as such a failure: no connection, a lost one, a timeout, a server error, a rate limit. A request that the provider refuses, because of its model name, key, settings or length, does not count and does not clear the count. With a failover chain the next provider is tried all the same, so a first provider with a wrong key is asked, and refuses, in every round. Use `.without_circuit_breaker()` or `enabled = false` to disable this check.

```toml
[providers.claude.circuit_breaker]
failure_threshold = 5
cooldown_secs = 30
enabled = true
```

`CollectedResponse::answered_by` names who answered a turn, and `CollectedResponse::stood_in` each provider that did not and why. A chat says so [once for each reason](cli.md#when-another-provider-answers).

See [the failover example](../../examples/failover.rs) for a complete application.
