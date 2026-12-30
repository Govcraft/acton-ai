---
title: ActonAI & ActonAIBuilder
---

Complete API reference for the `ActonAI` runtime handle and the `ActonAIBuilder` used to configure and launch it.

---

## Constants

### `DEFAULT_PROVIDER_NAME`

```rust
pub const DEFAULT_PROVIDER_NAME: &str = "default";
```

The name assigned to providers registered via the single-provider convenience methods (`ollama()`, `anthropic()`, `openai()`, `provider()`). When only one provider is registered, it becomes the default automatically.

---

## ActonAI

```rust
pub struct ActonAI { /* fields omitted */ }
```

High-level facade for interacting with the ActonAI runtime. `ActonAI` manages the actor runtime, stream collector and model providers. It handles actor setup and subscription management automatically.

`ActonAI` is **cheaply cloneable** via internal `Arc` -- cloning shares the same underlying runtime, providers, and configuration. All methods take `&self`.

### Creating an instance

#### `builder()`

```rust
pub fn builder() -> ActonAIBuilder
```

Creates a new builder for configuring ActonAI. This is the entry point for all ActonAI setup.

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("llama3.2")
    .launch()
    .await?;
```

### Sending prompts

#### `prompt()`

```rust
pub fn prompt(&self, content: impl Into<String>) -> PromptBuilder
```

Creates a [`PromptBuilder`](/docs/api-prompt-builder) for sending a message to the LLM. If built-in tools were configured with `with_builtins()` or `with_builtin_tools()`, they are automatically added to the prompt unless `manual_builtins()` was called.

```rust
runtime
    .prompt("What is 2 + 2?")
    .system("Be concise.")
    .on_token(|t| print!("{t}"))
    .collect()
    .await?;
```

#### `continue_with()`

```rust
pub fn continue_with(&self, messages: impl IntoIterator<Item = Message>) -> PromptBuilder
```

Continues a conversation from existing messages. This is a clearer alternative to `.prompt("").messages(...)` when you want to continue a conversation without adding a new user message. The provided messages become the conversation history.

```rust
let history = vec![
    Message::user("What is Rust?"),
    Message::assistant("Rust is a systems programming language..."),
    Message::user("How does ownership work?"),
];

let response = runtime
    .continue_with(history)
    .system("Be concise.")
    .on_token(|t| print!("{t}"))
    .collect()
    .await?;
```

### Conversations

#### `conversation()`

```rust
pub fn conversation(&self) -> ConversationBuilder
```

Starts a managed conversation session. Returns a [`ConversationBuilder`](/docs/api-conversation) that can be used to configure and create a `Conversation` with automatic history management.

```rust
let conv = runtime.conversation()
    .system("You are a helpful assistant.")
    .build()
    .await;

let response = conv.send("What is Rust?").await?;
println!("{}", response.text);
```

### Provider management

#### `provider_handle()`

```rust
pub fn provider_handle(&self) -> ActorHandle
```

Returns a clone of the default LLM provider's actor handle. Useful for sending requests directly to the provider in advanced use cases.

#### `provider_handle_named()`

```rust
pub fn provider_handle_named(&self, name: &str) -> Option<ActorHandle>
```

Returns a clone of a named LLM provider handle. Returns `None` if no provider with the given name exists.

#### `default_provider_name()`

```rust
pub fn default_provider_name(&self) -> &str
```

Returns the name of the default provider.

#### `provider_names()`

```rust
pub fn provider_names(&self) -> impl Iterator<Item = String>
```

Returns the names of the providers there are now, in alphabetical order. A model that was [added while running](#add-model) is among them.

#### `change_settings()`

```rust
pub async fn change_settings(&self, change: ChangeSettings) -> Result<SettingsOutcome, ActonAIError>
```

Asks the configuration keeper to change settings while the runtime runs. `ChangeSettings::saved(changes, by)` writes the change to the configuration file; `ChangeSettings::for_this_run(changes, by)` holds it for this run only. A change is a `SettingChange::set(["providers", "local", "temperature"], 0.2)` or a `SettingChange::unset(key)`, which takes the key out so its default applies again. The changes of one message are made together or not at all.

The answer comes once the runtime uses the new value, so the next question you send goes by it. One value can come later: a context window that a provider's server has to be asked about, which `LimitsChanged` tells.

The keeper is the runtime's only writer of its file. It takes changes one at a time, keeps the file's comments and layout, and when a write fails it changes nothing and answers `SettingsOutcome::Refused { why }`. A change that is made is answered with `Changed { revision, note }` and broadcast as `ConfigChanged { revision, changes, keep, by }`; an actor that uses a value subscribes to that. Values in the event are written as in a TOML file and hold no credential.

A value is held to what `list_settings()` says its setting takes, for every caller: a number inside the entry's range, one of its choices, the right type. A setting whose kind is `Fixed` is refused with the entry's reason. The refusal says what the setting takes. A key the list has no entry for is judged by the configuration's parser alone, and taking a key out is always a return to its default.

`by` says who asks. `Caller::Person` is sent by a front end that vouches for it: a person asked for exactly this. `Caller::Model` and `Caller::Program` are held to the keys they change, whether they set one or take it out. Refused for them, with the reason: any key under `sandbox`, `tool_policy`, `budget` or `audit`, the approval mode, the limits on tool rounds, the default provider and a provider's failover list, a provider's address and key source, MCP servers, telemetry and search addresses, and a path that leaves the project's folder. A change that carries a table is checked key by key. No caller may send a credential: name the environment variable that holds it. A value a person writes that holds one, such as an address with a password, goes to the file as written and is scrubbed in what the keeper lists and announces. A program that starts without a file names the one to create with `ActonAIBuilder::save_settings_to(path)`.

A saved change takes a lock, and notes that the person stands behind a file they changed themselves. Both are kept in the person's own acton-ai folders. `ActonAIBuilder::config_records_in(folder)` keeps them in `folder`, which the model's file tools are then kept out of. Use it in a test, or for an application with a configuration file of its own. Two programs that change the same file must use the same folder: with two folders, neither sees the other's lock, and one save can undo the other.

**A change that loosens waits for a typed word.** A person's change that takes away something that holds the model back, or sends a conversation, a key or the start of a program somewhere new, is not made when it is asked for. The keeper answers `SettingsOutcome::Held { ticket, word, means }` and changes nothing. `means` is sentences to show as they are, such as "The spend cap goes up from $0.20 to $2.50."; they name no configuration key and carry no markup. Where the running program and the file differ, a sentence says which of the two it was compared with. Show the person `means` and the word, and send what they type with `confirm_change(ticket, word)` (the `ConfirmChange` message); `withdraw_change(ticket)` drops it. What counts: an approval mode that asks less, the sandbox off or reaching further, a spend or token cap raised or removed, unpriced spending allowed, fewer tools denied or a changed allow list, a default provider, failover or job that sends conversations beyond this machine and your own network, a provider's address moved there, an MCP server's command, address or environment, a telemetry or web search address, and the audit record switched off or moved. A saved change is judged against the file as well as against what the runtime holds, because the file is what every later run starts with. The word counts for the change as it was judged: when the file or the held settings changed in between, the change is judged again and held under a new ticket. One change is held at a time. `Held` is for a person's eyes: never return it to a model through a tool or put it into a conversation. The model and the program are refused every such change outright.

**What is in force after a change.** The keeper holds the new value and announces it; whether a running program acts on it depends on the actor that uses the value. The library applies the spend and token caps, the context windows, the summaries policy, the round limits, and each provider's reasoning effort and temperature, except where code fixed them on the builder. It applies the approval mode too, in a program whose tool calls go through the [approval desk](/docs/tools-and-streaming#the-approval-desk). In the `acton-ai` chat, the provider changes at once as well, through `/settings` and `/model`. No other actor replaces its value yet. So for every other setting, `Changed` means held and announced, not in force: a saved change is in force from the next start, and a change for this run alone is in force nowhere until its actor listens. The list of settings that change in a running program grows release by release.

#### `providers()`

```rust
pub fn providers(&self) -> Vec<ProviderInfo>
pub fn provider_info(&self, name: &str) -> Option<ProviderInfo>
```

Every configured provider as someone choosing between them sees it, the default first and then by name. Each further model of a provider, from a table under `[providers.NAME.models]`, is listed after the provider's main model and is called `NAME/MODEL`. Its `service` is `NAME`, so a picker can group models by provider. Don't cut the name at the slash: an entry of the file may have one in its own name. This is what a model picker lists. A `ProviderInfo` (in `acton_ai::providers`) has the provider's `name`, which `Conversation::set_provider` takes, its `model`, `is_default`, its `location`, its `context_window` with where the size came from, and `reasoning_efforts`, the efforts a request to it can carry, least first. An empty list means the model takes none, so show no effort control: `takes_no_effort()` asks that. `check_effort(effort)` says whether a request can carry an effort, and if not, in a sentence, what the model takes instead. A model the library does not know is listed with every level its provider could take. An Ollama server names its own model's levels. For a model that is no provider yet, such as one from the list of a ChatGPT plan, `providers::check_effort(model, &levels, effort)` and `providers::takes_no_effort(&levels)` ask the same.

`location` is `ProviderLocation::ThisMachine`, `PrivateNetwork { host }` for another machine on a private network, `Hosted { host }` for anything beyond, or `Unknown` for a client the application supplied without saying where it sends to. `ProviderConfig::custom(model).with_base_url(address)` says it, and the address is used for nothing else. `location.host()` names the machine for the two that have one, and `hosted_host()` only for `Hosted`. It is judged from the address alone. No key and no address is in a `ProviderInfo`.

For a picker shown before a launch, `ActonAIConfig::provider_infos()` lists what a runtime launched with the configuration will have, in the same order. Nothing is started or asked, so `context_window` is always `None` and an Ollama model is listed with every effort. A provider the program adds itself is not in it.

#### `add_model()` {% #add-model %}

```rust
pub async fn add_model(&self, provider: &str, model: &str) -> Result<ProviderInfo, ActonAIError>
pub fn provider_registry(&self) -> &ActorHandle
```

Adds a further model of a provider while the runtime runs, so a person can pick a model that is in no file. It is reached with the provider's address and key, or its sign-in, and is called `PROVIDER/MODEL` in every place that takes a provider's name:

```rust
let added = ai.add_model("claude", "claude-opus-5-6").await?;
conversation.set_provider(&added.name).await?;
```

- **Caps.** What the model uses counts under the caps on its provider, and on the ChatGPT sign-in, from its first request. Under a cap in dollars, a model with no known price is refused, and the error says where the price goes. A cap in tokens on the provider, or `allow_unpriced`, lets it in.
- **Settings.** A table the configuration has for the model is used. Everything else comes from the provider, except for its price and its context window. The provider's reasoning effort is left out when the model does not take it.
- **Window.** The model's server is asked what the model takes, as at a launch. An Ollama server loads the model, which can take a while.
- **Saving.** Nothing is written, so the next start does not know the model. Until this runtime ends the model stays, also when the configuration file is edited from outside, and its settings stay in `list_settings()`. To keep it, save its table, empty or not, with `change_settings()`: `SettingChange::set(["providers", "claude", "models", "claude-opus-5-6"], toml::Table::new())`.

An actor sends `AddModel::new(provider, model, Caller::Person)` to `provider_registry()` instead and handles the `ModelAdded` that comes back. `ModelAdded::Added` carries notices to show and `listed`, which is `Some(false)` when the provider's last list doesn't have the model, perhaps because the name was typed wrong, and `Refused` says why. The model behind a conversation is refused: `Caller::Model` can't add one. Every model that joins is announced with a `ProvidersChanged`, so a list of models on a screen can be drawn again. A provider whose client the application supplied takes no further models.

#### `list_models()` {% #list-models %}

```rust
pub async fn list_models(&self, provider: &str) -> Result<ProviderModels, ActonAIError>
```

Asks a provider's service which models it has, for a person to pick from. Call it when the person opens the list: the service is asked each time, with the provider's key or sign-in, and never at a launch.

```rust
let answer = ai.list_models("claude").await?;
match &answer.listed {
    Ok(list) => {
        let running = ai.providers();
        for model in list.not_added(&answer.provider, &running) {
            println!("{}", model.name);
        }
    }
    Err(none) => println!("{}", none.why),
}
```

- **The list.** A `ModelList` has the `models`, `at`, the time the service gave them, and `from`, where the service is. A `ListedModel` has a `name`, which `add_model()` takes, and where the service says so a `label` for people and its size on disk in `bytes`. Models known to be for other work, such as embeddings, are left out. `not_added()` leaves out those the runtime has already.
- **No list.** A `NotListed` has `why`, a sentence to show as it is, a `remedy` when there is something to do about it, and `last`, the last list the service gave in this run. A service that never answers is given up on after 20 seconds, and asked again by the next call. An error is returned only when there is no such provider or the runtime has ended.
- **Which services.** Anthropic, OpenAI, a ChatGPT plan, Ollama, and servers with OpenAI's `/v1/models`. A client of your own implements `LLMClient::available_models()`.

An actor sends `ListProviderModels::new(provider)` to `provider_registry()` and handles the `ProviderModels` that comes back.

#### `end_for_this_run()`

```rust
pub async fn end_for_this_run(&self, key: impl IntoIterator<Item = impl Into<String>>, by: Caller) -> Result<SettingsOutcome, ActonAIError>
```

Ends what was changed about a setting for this run, by the `key` of its `SettingEntry`. The setting is again what it was before the first such change, or what the file was edited to since when that is not looser, and `source` no longer says `ThisRun`. To go back can loosen something as well, such as a spend cap that was lowered for this run. A person's request is then answered with `SettingsOutcome::Held` and its word, and one from the model or the program is refused. An actor sends the keeper `EndForThisRun::new(key, by)`.

#### `settings()`

```rust
pub async fn settings(&self) -> Result<Settings, ActonAIError>
pub fn config_keeper(&self) -> &ActorHandle
```

What this runtime's configuration said and the file it was read from, asked of the runtime's configuration keeper. `Settings` (in `acton_ai::config`) has a `revision`, the `file`, and `entries`: every key the configuration set, as a path such as `providers.local.temperature`, with its value written as in a TOML file. `settings.get(key)` looks one up. Every credential is listed as `"[redacted]"`.

An actor inside the system sends the keeper `ReadSettings` and handles the `Settings` reply as a message. A program that loads the file itself and calls `apply_config` names the file with `ActonAIBuilder::config_file(path)`; `from_config_file` does that by itself. A program that starts on a file it must never write to, such as another program's, adds `config_file_is_only_read()`. The runtime then lists the values as the file's, knows what the next start has, and follows edits, but changes a setting for this run only. A value set on the builder after the configuration was applied is the program's and is not listed.

#### `list_settings()`

```rust
pub async fn list_settings(&self) -> Result<SettingsList, ActonAIError>
pub async fn settings_file_differences(&self) -> Result<FileDifferences, ActonAIError>
```

The settings that have a control, as a settings screen lists them. The command line's `/settings` reads the same list. A `SettingsList` (in `acton_ai::config`) has the `revision`, the `file` a saved change is written to, `file_exists`, and `entries`. Where the settings come from a file the program only reads and names no other to save to, `file` is `None` and `only_read` names that file. `list.get("providers.local.temperature")` looks one up.

Each `SettingEntry` has:

| Field | What it holds |
| --- | --- |
| `key` | The key in parts, as `SettingChange::set` and `unset` take it. |
| `name`, `about`, `group` | What to call it, one sentence on what it does, and its heading: `Model`, `Safety`, `Context` or `Chat`. |
| `value`, `shown` | The value in force as a `toml::Value`, and the same as text for a row. `value` is `None` when nothing sets it and the default has no spelling, and always for a key. |
| `source` | Where the value came from: `File`, `ThisRun` for a change that was not saved, `Host` for what the program gave that the file does not hold, `Conversation` in the list of one conversation, `Environment(name)`, `Because(why)` or `Default`. |
| `kind` | What it takes: `Choice` of `SettingChoice { value, label, note }`, `Whole` or `Decimal` with `least` and `most`, `Dollars`, `Tokens`, `Price`, `Text`, or `Fixed { why }` for one that is shown and not changed here. |
| `when` | `AtOnce` when a running program can take the new value from `ConfigChanged`, `NextStart` when it is read at the start. |
| `resets` | Whether the key can be taken out with `SettingChange::unset`, which puts the default back. |
| `next` | What the next start will have, with its source, when that is not the value in force: after a change kept to this run, or an edit made to the file from outside. |
| `loosens` | Whether some change to it is answered with `SettingsOutcome::Held` until the person types its word. |
| `provider` | For a setting kept under a provider, its name and whether it is the one that answers when a prompt names none. |

Every provider in the configuration has its own entries: model, reasoning effort, temperature, answer limit, context window, token cap, price, and whether its key is set. A `value`, and the `value` of a choice, is what `SettingChange::set(entry.key.clone(), value)` takes as it is. A price is two amounts in dollars for a million tokens, input and output, which `SettingKind::price(input, output)` puts into one value. An entry of the kind `Price` takes that and leaves the prices for cached input as they are. While a cap in dollars counts what the provider uses, a price that goes down or is taken away is answered with `SettingsOutcome::Held` for a person and refused for a program. Half a price, an amount below zero and one that is not a number are refused. No credential is in the list: a key is only said to be `set` or `not set`, with where it is read from as the source.

`AtOnce` says a running program can take the value. The caps are applied by the library: unless the program set them itself, `caps_follow_configuration()` is true, the spend cap and the token caps, the one on the ChatGPT sign-in among them, are listed `AtOnce`, and the cost accountant replaces its caps as soon as a change to the `[budget]` section is made. That holds for a first cap too, in a runtime that started without one. A cap counts everything since the runtime started, and what was carried into it with `spend_carried`, whenever the cap was set; tell the person so when they set their first. The warning level, `allow_unpriced` and the per-provider dollar caps follow the same way. What was spent stays counted and requests in flight keep what was set aside for them, so a cap lowered below what is spent refuses the next request with the usual budget error. `ActonAIError::cap_setting()` gives the key of the cap that refused it, and its `kind` the amounts. A program that set its caps with `Budget` raises them there. Caps set on the builder with `budget(..)` are the program's and do not follow. Neither do those of a runtime that spends on another's books or has usage tracking off. A change that would leave a budget no runtime starts with is refused: a section with no cap in it, or a cap in dollars over a provider with no prices and no cap in tokens. The prices under `[providers.NAME.pricing]` follow wherever the caps do, except one that the program set with `ActonAIBuilder::pricing(..)`. A new price counts for everything used since the start, so a price that was missing or wrong is put right for the whole run, and a first cap in dollars can follow it, or come in the same change. Say so next to the row where the person sets it; its `about` does. A finished turn's record keeps the cost it was written with, and so does what a ledger file already holds. `LimitsChanged::prices` names the provider, and `ActonAI::pricing()` gives the prices in force. The limits follow the same way: a provider's `context_window_tokens`, the `[context]` section's window and summaries keys, and the round limits under `[defaults]` are listed `AtOnce` where the runtime's limits keeper follows them, which is wherever code did not fix them on the builder. `windows_follow_configuration()`, `summaries_follow_configuration()` and `round_limits_follow_configuration()` say so, a turn that starts after the change takes the new value, and `LimitsChanged` is broadcast. A provider's reasoning effort and temperature follow as well: a changed one goes out with the provider's next request, also in a turn that has already started, and `LimitsChanged::sampling` names the provider. A value that a conversation or a prompt sets for itself still comes first. See [Changing the window while a runtime runs](/docs/conversation-management#changing-the-window-while-a-runtime-runs). Two other entries say `AtOnce`: the provider and approval. The approval desk applies approval; a program with an approval hook of its own applies it when it hears `ConfigChanged`. The provider belongs to a conversation: the `acton-ai` chat applies it itself, and another program does so with `Conversation::set_provider`. A `Host` source means the program started the runtime with that value over the file's, and gives it again at the next start, so such an entry has no `next`.

The list holds the settings that have a control. Any other key the configuration sets is in `settings()` as `key = value`, so the two together are the whole configuration.

`settings_file_differences()` reads the file when it is called and names every key the file gives another value than the one in force, or that only one of the two sets. A front end calls it when its window comes forward to say that the file was changed from outside. When the file cannot be read as a configuration, `unreadable` says why and `keys` is empty.

#### When the file is edited while the runtime runs

A runtime that was started from a file follows it: the one named with `from_config_file(..)`, `config_file(..)` or `save_settings_to(..)`. A person edits it, or another program saves a setting in it, and within a few seconds the runtime takes what is safe to take. Nobody knows who made the edit, so a setting is taken only when all of this holds:

- An actor of the runtime follows it: the spend and token caps, prices, context windows, the summaries policy, round limits, reasoning effort, temperature and the approval mode.
- This run has no value of its own for it, neither from the builder nor from a change made for the run.
- It loosens nothing. A higher cap, a lower price under a cap in dollars or an approval mode that asks less stays out of the run.

Subscribe an actor to hear of it. `ConfigReloaded` is broadcast once for each version of the file that changed a setting. `taken` names what is in force now, `next_start` what counts from the next start, and `held` what loosens something, each with its key, the file's value and what it would mean. To take a held one, let the person make the change: send its value with `ChangeSettings::saved(.., Caller::Person)`, which is answered with `Held` and the word to type. `next_start` and `held` are always the whole of what waits now, from every edit since the runtime started, so show them in place of what you were told before. The event also comes when an edit is taken back, when a file that could not be used is good again, and when a change made here settles something that waited. All three may then be empty. What was taken is also broadcast as `ConfigChanged` with `by: Caller::File`.

`ConfigFileInvalid` says that the file is gone or cannot be used as it is, and why. The runtime keeps what it has until the file is good again.

Turn it off with `ActonAIBuilder::follow_config_file(false)` for a run that has to stay what it was started as, such as an evaluation. A runtime on a driven time source does not follow its file unless you pass `true`. An edit never counts as agreement to a project's own file: the next start still asks where it would have asked.

#### What one conversation chose for itself

`acton_ai::config::conversation::ConversationSettings` holds the provider, the reasoning effort and the temperature a person picked for one conversation, over the configuration. It is plain data for whoever owns the open conversation. The command line's chat uses it.

```rust
use acton_ai::config::conversation::{ConversationChoice, ConversationSettings};

let mut chosen = ConversationSettings::read(stored_text.as_deref());
let list = runtime.list_settings().await?;
if chosen.choose(ConversationChoice::Temperature(Some(0.2)), &list)? {
    // Keep `chosen.written()` with the session.
}
conversation.set_sampling(chosen.sampling()).await;
```

- `choose` holds a value to what the settings list says the setting takes. `None` goes back to the configuration.
- `over(&list)` is the list as it stands for this conversation. Its own values have the source `SettingSource::Conversation`.
- `asked_for(provider, sampling)` puts flags or other values for this opening on top. They are not kept.
- `follow(choice)` is for a value that was saved to the file: the conversation sends it and keeps nothing of its own.
- `now.moving_to(&next, &settings.sampling())`, on the `ProviderInfo` that answers now, says what a person should know before the conversation goes on with `next`, as a list of `MoveMeans`: it is sent somewhere else, the model has less room, or it refuses the conversation's own effort or temperature. The words are yours.
- `opens_on(&Finds::new(&runtime.providers()))` says which provider answers when a saved conversation is opened again. `Finds` also takes the provider that stands in when that is not the default, and whether anything was said in the conversation yet.
  - `ToAdd` is a further model of a provider that is there, picked and never saved. Add it with `add_model`. If that is refused, ask again `.with_every_model_listed()`.
  - `Instead` means that the conversation's own provider is gone and one on this machine goes on. Say so.
  - `AskFirst` means that what would go on is not on this machine. Send nothing until the person agrees, and keep their yes with `starting_on(&provider, None)`.

The approval mode is not among them. It belongs to the runtime.

#### A settings tool for your application's model

`acton_ai::config::tool::SettingsTool` gives a model one tool, `acton_settings`. Called with no arguments it answers with the file in use and every setting, with no credential. With an asker it also takes a proposal: one setting, one value, one reason. The proposal changes nothing. Your own actor, the asker, shows a person the question, and only their answer carries a change out, whatever the approval mode is. When a supervisor starts the asker again after it ends, give `asker(..)` its `SupervisedChild` in place of a handle, and the next question goes to the one that runs.

```rust
use acton_ai::config::tool::{
    PersonSpoke, ProposalAnswer, ProposalAnswered, ProposalWithdrawn, ProposeSetting,
    SettingsTool,
};
use acton_ai::config::KeepSetting;
use acton_ai::prelude::*;
use acton_ai::types::ProposalId;

/// The card on the screen: one open question, and whom to answer.
#[acton_actor]
struct Card {
    open: Option<(ProposalId, OutboundEnvelope)>,
}

/// The person pressed a button on the card. `None` is no.
#[acton_message]
struct Pressed(Option<KeepSetting>);

let mut runtime = ai.runtime().clone();
let mut card = runtime.new_actor::<Card>();
card.mutate_on_sync::<ProposeSetting>(|actor, ctx| {
    let asked = ctx.message();
    println!(
        "The model asks to change the {} from {} to {}. It says: \"{}\"",
        asked.name, asked.shown_now, asked.shown, asked.reason
    );
    actor.model.open = Some((asked.id.clone(), ctx.reply_envelope()));
});
card.mutate_on::<Pressed>(|actor, ctx| {
    let answer = match ctx.message().0 {
        Some(keep) => ProposalAnswer::Keep(keep),
        None => ProposalAnswer::Declined,
    };
    let open = actor.model.open.take();
    Reply::pending(async move {
        if let Some((id, tool)) = open {
            tool.send(ProposalAnswered::new(id, answer)).await;
        }
    })
});
card.mutate_on_sync::<ProposalWithdrawn>(|actor, ctx| {
    // The turn was cancelled: take the card down.
    actor.model.open.take_if(|(id, _)| *id == ctx.message().id);
});
let card = card.start().await;

let tool = SettingsTool::for_runtime(&ai).asker(card).start().await;
let conversation = tool.install(ai.conversation())?.build().await;

// With every message the person sends, so that what they said no to
// may be proposed again. Without it a no lasts for the whole chat.
tool.proposals().send(PersonSpoke).await;
conversation.send("Be more consistent, please.").await?;
```

| The asker answers | What happens |
|---|---|
| `Declined` | Nothing changes, and the model is told that the person said no |
| `Keep(ThisRun)` or `Keep(Saved)` | The library makes the change, if the setting is still at the value the person was shown. Otherwise the model is told that the answer is out of date |
| `Done { saved }` | The front end made the change itself. The only yes for a move to another provider, since only the front end can move its conversation, and for a value the conversation holds itself |
| `Withdrawn` | The question was taken away. Not a no |

- `may_propose` names what a model may ask for: `Effort` and `Temperature` unless you say otherwise, and `Provider` for a move to another configured provider on this machine or the person's own network. For anything else nobody is asked, and the model gets the sentence `for_the_person` returns.
- An effort that is not set leaves the model to its server, and a server may keep a model from thinking until an effort is named. A proposal of `minimal` or `low` for a model that does not think as it is would slow it down, so it reaches nobody, and the model is told that no setting makes its thinking quicker. The same goes for a level that does what is done already, on a model that only thinks or does not. Where nothing is known, only `none`, or the lowest level of a model that has no `none`, counts as quicker. The person can set any level themselves.
- What a model does unasked comes from its server. Ollama, LM Studio and OpenRouter state it, and `ProviderInfo::thinking` holds it when the runtime asked the server for the size of the context window. llama.cpp shows it in the prompts it renders: the tool asks one on this machine or your network for them, with a made-up message and beside the conversation. The model is not run for it.
- After a no the same value is refused without a question, and after two noes to one setting every value for it is, until your front end sends `PersonSpoke` to `tool.proposals()`. A front end that never sends it keeps those refusals for the whole chat.
- The record of a turn holds the person's answer: a proposal they said no to is `refused`, with `answered` as `declined` and their words, if any. One they agreed to is `approved`, with `answered` as `person`. The same proposal again, which they are not asked about, is `refused` too, because their no stands. A tool of your own that asks a person does the same with `ToolExecutorTrait::person_said`.
- A turn that is cancelled while its question is open sends the asker a `ProposalWithdrawn`. An answer sent afterwards changes nothing. When the turn is cancelled after the person's yes, the change is still made, since they agreed. Read the setting from `ConfigChanged` or the list, not from the closed card.
- Stopping the tool or the runtime with a question open answers the call with "withdrawn" and sends the asker a `ProposalWithdrawn`. When a whole runtime stops, the asker may have stopped first and then hears nothing.
- An asker that has stopped is not waited for: the model is told that nobody could be asked and nothing changed.
- Send `ConversationOn::provider(name)` to `tool.proposals()` when your front end moves the conversation to another provider. Effort and temperature are kept per provider.
- `reason` is the model's own text, on one line and all of it, up to 2,000 characters. A longer one is refused without a question. If your card is small, use `asked.parts(Extent::Short, &limits)`: when `shortened` is true, say so, and open `asked.parts(Extent::Whole, &limits)` on request.
- A front end that sends an effort or a temperature of the conversation's own with each message says so in the same message: `ConversationOn::provider(name).effort(Some("high")).temperature(None)`. That value comes before the provider's, so the model reads it, the question shows it, and `ProposeSetting::conversations_own` is true. Change it yourself and answer `Done`. `Keep` is refused there, because the setting would change and the conversation would not. Send the message again whenever one of these values changes.
- `of_app` tells the model what people call your application, so that it uses the tool when they ask about its settings by name. `how_to_change` adds how a person changes a setting in it to what the model reads.
- Without an asker the tool only reads.

A `ChangeSettings` you send yourself with `Caller::Model` is carried out without a question, within the few keys a model may touch. Whoever sends one has asked the person first.

An actor inside the system sends the keeper `ListSettings` or `CompareWithFile` and handles the `SettingsList` or `FileDifferences` reply as a message.

#### `provider_count()`

```rust
pub fn provider_count(&self) -> usize
```

Returns the number of registered providers.

#### `has_provider()`

```rust
pub fn has_provider(&self, name: &str) -> bool
```

Returns `true` if a provider with the given name exists.

### Built-in tools

#### `builtins()`

```rust
pub fn builtins(&self) -> Option<&BuiltinTools>
```

Returns a reference to the built-in tools, if enabled. Returns `None` if built-in tools were not configured. See [`BuiltinTools`](/docs/api-builtin-tools) for details.

#### `has_builtins()`

```rust
pub fn has_builtins(&self) -> bool
```

Returns whether built-in tools are enabled.

#### `is_auto_builtins()`

```rust
pub fn is_auto_builtins(&self) -> bool
```

Returns whether builtins are automatically enabled on each prompt. When `true`, `prompt()`, `continue_with()`, and `conversation()` automatically add builtins without requiring `use_builtins()`.

### Runtime access

#### `runtime()`

```rust
pub fn runtime(&self) -> &ActorRuntime
```

Returns a reference to the underlying actor runtime. This is an escape hatch for advanced use cases that need direct access to the actor system.

#### `runtime_mut()`

```rust
pub fn runtime_mut(&mut self) -> &mut ActorRuntime
```

Returns a mutable reference to the underlying actor runtime. **Panics** if there are other clones of this `ActonAI` handle.

### Lifecycle

#### `is_shutdown()`

```rust
pub fn is_shutdown(&self) -> bool
```

Returns whether the runtime has been shut down.

#### `shutdown()`

```rust
pub async fn shutdown(self) -> Result<(), ActonAIError>
```

Consumes this `ActonAI` handle and shuts down the runtime. Provider actors cancel outstanding HTTP work when they stop. Await prompts that need to complete before calling `shutdown()`.

```rust
runtime.shutdown().await?;
```

---

## ActonAIBuilder

```rust
pub struct ActonAIBuilder { /* fields omitted */ }
```

Builder for configuring and launching ActonAI. Created via `ActonAI::builder()`.

### Application settings

#### `app_name()`

```rust
pub fn app_name(self, name: impl Into<String>) -> Self
```

Sets the application name for logging and identification.

### Provider configuration -- single provider

These convenience methods register a provider under the name `"default"`. For multi-provider setups, use `provider_named()` instead.

#### `ollama()`

```rust
pub fn ollama(self, model: impl Into<String>) -> Self
```

Configures for Ollama with the specified model. Ollama runs locally and does not require an API key.

```rust
ActonAI::builder()
    .app_name("my-app")
    .ollama("llama3.2")
    .launch()
    .await?;
```

#### `ollama_at()`

```rust
pub fn ollama_at(self, base_url: impl Into<String>, model: impl Into<String>) -> Self
```

Configures for Ollama at a custom URL.

```rust
ActonAI::builder()
    .ollama_at("http://192.168.1.100:11434", "llama3.2")
    .launch()
    .await?;
```

#### `anthropic()`

```rust
pub fn anthropic(self, api_key: impl Into<String>) -> Self
```

Configures for Anthropic Claude with the specified API key and the default Claude model.

#### `anthropic_model()`

```rust
pub fn anthropic_model(self, api_key: impl Into<String>, model: impl Into<String>) -> Self
```

Configures for Anthropic Claude with a specific model.

```rust
ActonAI::builder()
    .anthropic_model("sk-ant-...", "claude-3-haiku-20240307")
    .launch()
    .await?;
```

#### `openai()`

```rust
pub fn openai(self, api_key: impl Into<String>) -> Self
```

Configures for OpenAI with the specified API key and the default GPT model.

#### `openai_model()`

```rust
pub fn openai_model(self, api_key: impl Into<String>, model: impl Into<String>) -> Self
```

Configures for OpenAI with a specific model.

#### `provider()`

```rust
pub fn provider(self, config: ProviderConfig) -> Self
```

Sets a custom provider configuration. Use this for advanced configuration or custom OpenAI-compatible providers.

```rust
let config = ProviderConfig::openai_compatible("http://localhost:8080/v1", "my-model")
    .with_timeout(Duration::from_secs(60));

ActonAI::builder()
    .provider(config)
    .launch()
    .await?;
```

### Provider configuration -- multi-provider

#### `provider_named()`

```rust
pub fn provider_named(self, name: impl Into<String>, config: ProviderConfig) -> Self
```

Registers a named provider configuration. Multiple providers can be configured, each with a unique name. Use `default_provider()` to set which one is used when none is specified on a prompt.

```rust
ActonAI::builder()
    .provider_named("claude", ProviderConfig::anthropic("sk-ant-..."))
    .provider_named("local", ProviderConfig::ollama("qwen2.5:7b"))
    .default_provider("local")
    .launch()
    .await?;
```

#### `default_provider()`

```rust
pub fn default_provider(self, name: impl Into<String>) -> Self
```

Sets the name of the default provider. The default provider is used when no provider is specified on a prompt. If not set and only one provider exists, that provider becomes the default automatically.

### Configuration files

#### `from_config()`

```rust
pub fn from_config(self) -> Result<Self, ActonAIError>
```

Loads provider configurations from a config file. Searches in order:

1. `./acton-ai.toml` (project-local)
2. `~/.config/acton-ai/config.toml` (XDG config)

If no config file is found, this is a no-op. Providers loaded from config are merged with any already registered.

```rust
ActonAI::builder()
    .app_name("my-app")
    .from_config()?
    .launch()
    .await?;
```

#### `from_config_file()`

```rust
pub fn from_config_file(self, path: impl AsRef<Path>) -> Result<Self, ActonAIError>
```

Loads provider configurations from a specific file path.

#### `try_from_config()`

```rust
pub fn try_from_config(self) -> Result<Self, ActonAIError>
```

Attempts to load from a config file, ignoring errors if no config exists. Parse errors are still returned.

### Built-in tools configuration

The [tool policy](/docs/tools-and-streaming#selecting-tools-for-a-job) filters the definitions sent to the model and applies to every call at execution time.

#### `with_builtins()`

```rust
pub fn with_builtins(self) -> Self
```

Enables all [built-in tools](/docs/api-builtin-tools) with automatic enabling on each prompt. You do **not** need to call `use_builtins()` on each prompt.

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen2.5:7b")
    .with_builtins()
    .launch()
    .await?;

// Builtins are automatically available
runtime.prompt("List files in the current directory").collect().await?;
```

#### `with_builtin_tools()`

```rust
pub fn with_builtin_tools(self, tools: &[&str]) -> Self
```

Enables specific built-in tools by name with automatic enabling on each prompt.

```rust
ActonAI::builder()
    .ollama("qwen2.5:7b")
    .with_builtin_tools(&["read_file", "write_file", "glob"])
    .launch()
    .await?;
```

#### `manual_builtins()`

```rust
pub fn manual_builtins(self) -> Self
```

Disables auto-enabling of builtins on each prompt. Call this after `with_builtins()` or `with_builtin_tools()` to require explicit `use_builtins()` calls on individual prompts.

```rust
let runtime = ActonAI::builder()
    .ollama("qwen2.5:7b")
    .with_builtins()
    .manual_builtins()
    .launch()
    .await?;

// Must explicitly enable builtins per prompt
runtime.prompt("List files").use_builtins().collect().await?;
```

### Sandbox configuration

See [Process Sandbox](/docs/sandbox) for the full sandbox model, hardening modes, and threat model.

#### `with_process_sandbox()`

```rust
pub fn with_process_sandbox(self) -> Self
```

Enables the portable [`ProcessSandbox`](/docs/sandbox) with default configuration: 30-second wall-clock timeout, 256 MB address-space ceiling, and `HardeningMode::BestEffort` (landlock + seccomp on Linux kernels 5.13+, rlimits-only elsewhere).

```rust
ActonAI::builder()
    .ollama("qwen2.5:7b")
    .with_builtins()
    .with_process_sandbox()
    .launch()
    .await?;
```

#### `with_process_sandbox_config()`

```rust
pub fn with_process_sandbox_config(self, config: ProcessSandboxConfig) -> Self
```

Enables the ProcessSandbox with a custom configuration. Use this to tighten or loosen timeouts, memory ceilings, environment allowlists, or hardening mode.

```rust
use acton_ai::tools::sandbox::{HardeningMode, ProcessSandboxConfig};
use std::time::Duration;

let cfg = ProcessSandboxConfig::new()
    .with_timeout(Duration::from_secs(60))
    .with_hardening(HardeningMode::Enforce);

ActonAI::builder()
    .ollama("qwen2.5:7b")
    .with_builtins()
    .with_process_sandbox_config(cfg)
    .launch()
    .await?;
```

### Launch

#### `launch()`

```rust
pub async fn launch(self) -> Result<ActonAI, ActonAIError>
```

Starts the actor runtime and configured providers. One stream collector subscribes to the broker at launch and routes events to each active prompt by correlation ID.

**Errors:**

- No provider is configured
- Default provider is specified but does not exist
- Multiple providers exist but no default is specified
- The runtime fails to launch

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("llama3.2")
    .launch()
    .await?;
```

{% callout type="warning" title="At least one provider required" %}
`launch()` returns an error if no LLM provider has been configured. Use at least one of: `ollama()`, `anthropic()`, `openai()`, `provider()`, `provider_named()`, or `from_config()`.
{% /callout %}

---

## What a person writes

`acton_ai::input` holds the rules around a text box, with no box in them. The CLI's chat goes by the same ones.

For a box that takes a name, such as a model's, `only_visible` takes out of a paste the characters nobody can see. A model's name copied from a web page can bring some along, and then no provider finds it.

`MessageQueue` keeps what is sent while the model works. Hold one in the actor that owns the conversation:

```rust
use acton_ai::input::MessageQueue;

let mut queue = MessageQueue::default();
queue.write("then run the tests");

// A turn ended. `true` when its answer failed: nothing goes by itself then.
queue.answered(false);
if let Some(next) = queue.pop() {
    // Send `next.text`.
}
```

- An answer that arrived, or one the person stopped, lets the next message go. One that failed holds them all until the person sends the next with `send_next`.
- `take_back` and `take_back_last` return a message to change or drop. `waiting` lists what is there, and the queue is cheap to clone into what a window draws.
- A turn that runs can [take messages in](/docs/conversation-management#add-to-a-turn-while-it-runs). Answer its `AnythingToAdd` with what `hand_in` gives, and pass the IDs in `Added` to `went_in`, which returns the messages so that you can show them there. They stay in the queue until then, so one the turn never took is sent when it is over. A message made with `going(Goes::AfterTheTurn)` waits for the end, and holds back those behind it.
- To name the messages yourself, use `push(Waiting::new(id, text))` with an ID type of your own. `write` gives each a `MessageId`.
- An application that starts another runtime to change the model calls `pause`, or `hand_over` once it moves the conversation. `carried` gives the queue to the new runtime, which calls `resume`. If that runtime does not start, call `hold`: what waits then stays until `send_next`, also when an answer arrives before that.

`Recall` is the way back through the messages sent before. `older` gives the one before, and `newer` leads down again, to what was being written. Call `forget` when the person changes the text. `sent_list` makes the list, with a message sent several times in a row in it once.

### Keeping what was typed

`TypedMessages` is an actor that keeps what a person typed on the disk, so that the Up key still brings it back when the conversation is opened again. Start one for the program:

```rust
use acton_ai::input::{sent_list, KeepTyped, OpenTyped, TypedMessages};
use acton_ai::record::ChatFiles;

let files = ChatFiles::beside("/home/me/app/sessions.db");
let typed =
    TypedMessages::start(runtime.runtime(), &files.typed, runtime.secret_source()).await;

// When a conversation is opened.
let opened = typed.ask(OpenTyped::new(id.clone())).await?;
let up_key = sent_list(opened.result?);

// For each message or command the person sends.
typed.send(KeepTyped::new(id, "Why does the build fail?")).await;
```

- **Each conversation has a file** of its own, `<folder>/<conversation>.txt`, readable by its owner only. The last 1,000 messages come back.
- **Known keys are taken out** on the way to the disk. Until the program ends, bring back what was typed from your own list.
- **What was sent before a stop is written.** Send the last message before you stop the actor or the runtime.
- **Deleting a session** with a `MemoryStore` of the same runtime removes the file, and `TypedRemoved` is broadcast. Nothing else does. A message that comes later is refused, so it does not bring the file back. Where the sessions are kept in another runtime, start a [`RecordsRemover`](/docs/conversation-management#recording-every-turn) there.
- **A program that kept them elsewhere** passes that file to `starting_with`. A conversation without messages of its own begins with a copy, and the file is left as it is.
- **A chat that went on under a new ID**, as after going back, says so with `went_on_from`, and one from before anything typed was kept passes `sent_before(sent_in(&rows))`. A conversation without messages begins with the first of the three that has any: the conversation it went on from, the file, what was sent.
- **To search in other chats**, take them from `chats_searched`, ask with `ReadTyped`, and hand the answer to `Search::add_from`.

#### What was not sent yet

The same actor keeps what a person has written and not sent, so that it is there again after the window was closed or the program crashed. Send `KeepUnsent` whenever the input box changes. Several in a row cost one write, of the newest. Each write has the pictures too, so with pictures in the box wait for a pause in the typing, and send once more when the window closes:

```rust
use acton_ai::input::{KeepUnsent, ReadUnsent, Unsent};

// The box changed.
let mut unsent = Unsent::new(&text);
unsent.pictures = pictures;
unsent.folder = Some(project_folder);
typed.send(KeepUnsent::new(id.clone(), unsent)).await;

// It was sent: an empty one removes what was kept.
typed.send(KeepUnsent::new(id.clone(), Unsent::default())).await;

// When the conversation is opened again.
let read = typed.ask(ReadUnsent::new(id)).await?;
if let Some(saved) = read.result? {
    // Put `saved.unsent` back in the box, and say what `saved.lost` lacks.
}
```

- **`Unsent` is everything in the box**: the text, the pictures beside it, those dropped into the text (`DroppedPicture`), the names picked behind an `@`, and the folder it was written in.
- **`NotWritten` says what is missing**, in the answer to `KeepUnsent` and again in `SavedUnsent::lost`: whether a known key was taken out, and the names of the pictures that had no room. `UNSENT_PICTURE_BYTES` is that room, 32 MiB for one text.
- **`ListUnsent`** answers with the conversations that have unsent words, the newest first, without the words.
- **A chat in which nothing was said yet** has no conversation. Ask with `TakeNewChat`, and keep its words under the `NewChatId` you get. The answer also has the newest words that a window which has ended left in such a chat. Of several windows, in one program or in several, one gets them. Send `LeaveNewChat` when the window closes or its first message was sent.
- **The old words or the new ones** are on the disk, never half of them, also after a power cut: a file is written beside the old one, `<conversation>.unsent.json`, and takes its place once it is on the disk. Its owner alone can read it. A file from a newer version of acton-ai is left as it is, and the answer is `UnsentErrorKind::Newer`.
- **Deleting a session** removes its unsent words together with what was typed.

`ChatFiles` names the folders beside a session database that hold what is kept of its conversations: `turns`, `runs`, `kept_files` and `typed`. The CLI has them there too, so two programs that open the same database find the same files. Close them to the model's file tools with `ActonAIBuilder::shield_from_tools`; `ChatFiles::all` lists them.

### Pointing at a file with `@`

`acton_ai::mention` lists a project's files while a person types, and sends the pictures they name. `ProjectFiles` is an actor for one folder. It walks and ranks beside its mailbox, so typing never waits for it:

```rust
use acton_ai::mention::{
    FindFiles, Looking, Pick, Picker, PrepareMessage, ProjectFiles, StopFinding,
};

// `panel` is your actor that draws the list. It handles `FilesFound`.
let config = runtime.project_files().showing_to(&panel);
let files = ProjectFiles::start(&mut actors, config).await;

// After each keystroke. `cursor` is a byte offset into `text`, and
// `picker` is a `Picker` that lives as long as the box does.
match picker.typed(&text, cursor) {
    Looking::For(typed) => files.send(FindFiles { typed, at_most: 12 }).await,
    Looking::Over => files.send(StopFinding).await,
    _ => {}
}

// When a `FilesFound` comes: `picker.found(&text, found)`, then draw
// `picker.matches()` and mark `picker.chosen()`.

// On Enter, or a click after `picker.choose(at)`.
if let Pick::Put(put) = picker.pick(&text) {
    text = put.applied_to(&text);
    cursor = put.cursor;
    // Then `picker.typed` again: a folder goes on with what is in it.
}

// Before sending.
// A picture the person pasted: `.attach(Attached::bytes(name, data))`.
let ready = files.ask(PrepareMessage::new(text)).await?;
conversation.send(ready.content).await?;
```

- **`Picker`** is the open list without its looks: when it opens and closes, which match is chosen, and what a pick changes. Say `typed` when the person types, and `moved` when the cursor moves or the text changes another way, such as an earlier message put back. A pick made before its answer is here waits for it, and `found` returns it. `mention_at` is there for a front end with rules of its own, and `mentions_in` finds every name in a finished text, as for a draft that moves to another folder.
- **A match** has `shown`, which is safe to draw, and `insert`, which replaces the mention's `range`: `@src/main.rs`, or `@"my notes.md"` for a name with a space. `letters` says which characters of `shown` matched.
- **A folder's `insert`** ends in `/` with no closing quote. Ask again after putting it in, and the list shows what is inside. After a file, close the list and add a space.
- **Only the newest question is answered.** The answer comes again while the first walk finds more. `coverage` says whether the walk is going, is done, or stopped at its limit of 200,000 entries or 10 seconds.
- **Left out:** what git ignores, cache folders, links to folders, and whatever the file tools refuse. A file that an ignore rule matches is left out even if git tracks it. The person can still type its path.
- **Only the path is sent.** The model reads the file with its tools. A picture goes along as a picture, up to 20 MB, and `left_out` names each one that did not with the reason. A name with no file behind it stays text.
- **A picture that is pasted, dropped or chosen in a dialog** goes along with `PrepareMessage::attach`, as bytes or as a file anywhere on the disk, and gets the same checks. Call one that has no name, such as a screenshot, `copied picture`, so that every front end says the same. `Attached::read` checks it when it is pasted, and gives the `Image` to keep beside the draft and to send as `Attached::Image`. Nothing stands in the text for it. When a message comes back into the box, because it was taken back or the chat went back to it, `Question::attached` gives the pictures its text does not name: attach them again. For a file in the project, `mention_of` writes the mention to put into the text instead.
- **A picture that arrives as the path of its file**, which is what a terminal pastes when one is dropped on it: `ReadPaste::new(pasted)` gives the question to ask `ProjectFiles`, or `None` for a paste that can't be a path. `PasteRead::put` then puts a mention in the place of the paste, and `Put::undo` takes that back. All of the paste has to be the full paths of pictures that are there, quoted, escaped, as `file://` addresses or as they are; anything else stays text. From then on a message may name these pictures wherever they are, and no other file beside them.
- **Whether the model takes pictures** isn't known here. A provider refuses a message with a picture that its model can't take. Send it with `TurnOptions::leave_out_refused_images()` and the turn goes on without the refused ones; `CollectedResponse::images_left_out` names them, so tell the person.

### Pictures in an answer

`acton_ai::pictures`, behind the `pictures` feature, is the other way round: the model shows the person a picture that is a file in the folder its tools work in, with ordinary Markdown, `![what it is](path)`. Put `pictures::TOLD` in the system prompt of a front end that can draw one. `ChatPictures` is an actor that then has them ready:

```rust
use acton_ai::pictures::{ChatPictures, PicturesConfig, Standing};

let config = PicturesConfig::of(session.watch()).in_folder(&folder, &files);
let mut feed = config.feed();
ChatPictures::start(&mut actors, config).await;
```

`files` is the `ProjectFiles` of that folder. It looks at the chat as the session publishes it, and `feed.latest().of(&row)` gives the pictures of the answer in that row: `Standing::Shown` with the bytes, `Standing::Awaited`, or `Standing::Not` with the reason. A picture is read when an answer first names it and once more when the answer is over, and never again. Only files the model's tools may read are shown, and nothing on the web is loaded.

## When to call a person back

`acton_ai::attention` decides when someone who has gone to another window should hear that an answer is needed or that long work is over. The CLI's chat goes by the same rules. Start its actor once, and send it what happens in each conversation:

```rust
use acton_ai::attention::{Attention, Happened, Notice, Presence, WorkEnd};

let attention = Attention::start(&mut runtime).await;
my_window.handle().subscribe::<Notice>().await;

let chat = Some(conversation_id);
attention.happened(chat.clone(), Happened::Presence(Presence::Away)).await;
attention.happened(chat.clone(), Happened::WorkBegan).await;
attention.happened(chat, Happened::WorkEnded(WorkEnd::Finished)).await;
```

- It broadcasts a `Notice` when the person should be told something, once for each question and each piece of work. `about` says which: `Question`, `Finished` or `Failed`.
- It broadcasts a `StandingChanged` when a conversation stands differently, for a mark in a list or a title.
- Say `Presence::Here` and `Presence::Away` as the window gains and loses the focus. Without that, the person counts as away once no `Typed` has come for ten seconds.
- An application with several conversations says `Presence::Elsewhere` for those it does not show, while it has the focus. Nothing is told of them then, because its list can mark how each one stands. A question that is still open when the person leaves the application is told.
- Neither message holds anything a person, a model or a tool wrote. A notification can show on a locked screen, so keep it that way.
- `Watch` has the rules without an actor, with the time given to it.

## Common patterns

### Minimal setup with Ollama

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen2.5:7b")
    .launch()
    .await?;

runtime.prompt("Hello!").on_token(|t| print!("{t}")).collect().await?;
```

### Multi-provider with tools

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .provider_named("claude", ProviderConfig::anthropic("sk-ant-..."))
    .provider_named("local", ProviderConfig::ollama("qwen2.5:7b"))
    .default_provider("local")
    .with_builtins()
    .launch()
    .await?;

// Simple tasks use the local model
runtime.prompt("Summarize this").collect().await?;

// Complex tasks use Claude
runtime.prompt("Analyze this codebase").provider("claude").collect().await?;
```

### Config file with selective tools

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .from_config()?
    .with_builtin_tools(&["read_file", "glob", "grep"])
    .launch()
    .await?;
```
