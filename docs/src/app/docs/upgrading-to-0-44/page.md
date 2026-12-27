---
title: Upgrading to 0.44
---

Acton AI 0.44 is in development. This page grows with it. If you only use the CLI, read [A written `deny` comes first](#a-written-deny-comes-first).

The [changelog entries](https://github.com/Govcraft/acton-ai/tree/main/changelog.d) list everything that has been merged for the release so far. Sections for this page that are not in it yet are beside them, in the files that end in `.guide.md`.

## A record of every turn

**Breaking.** `ToolCallRecord` is `#[non_exhaustive]` and has a new field, `answered`: who decided the call. A struct literal no longer compiles outside the library. Read a record, or take one from a `RunRecorder`.

New: `record::TurnRecords` is an actor that keeps a record of every turn of the conversations you name, which only the CLI could do before. It writes each record while the turn runs, keeps your providers' keys out of it, says who decided each call, and removes the oldest records once they take more than the limit you set. See [Recording every turn](/docs/conversation-management#recording-every-turn).

## Instruction files

**Breaking.** `InstructionLayer`, one `AGENTS.md` that was read, is `#[non_exhaustive]`. A struct literal no longer compiles outside the library. Build one with `InstructionLayer::new` and set the public fields you need. A pattern that names its fields needs `..` at the end.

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

**Behavior.** An interactive `acton-ai chat` now shows a project's `AGENTS.md` and asks before the model gets it. `chat -m`, piped input, `run-job` and `eval` use it without a question, as before. See [Project instructions](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#project-instructions).

## Approval questions

A person can now read all of a call before they allow it, and a call that no front end would show in full is refused without asking. The approval desk refuses it for you. An application with its own approval hook should do the same: before it asks, deny a call that `approval::too_long_to_ask` names a reason for. The reason tells the model to make smaller calls. It applies to a call with more than 200,000 bytes of arguments (`Limits::whole_bytes`).

A change the model proposes to a setting is shown in full too. `ProposeSetting::reason` is now the whole reason, up to 2,000 characters, where it was cut at 120. A longer one is refused, and the person is not asked. Where a card has no room for that much, `ProposeSetting::parts(Extent::Short, &limits)` gives each text by its two ends and says in `shortened` that it did. `Extent::Whole` gives all of it.

## Approvals

**Breaking.** The approval desk moved from `acton_ai::cli::approval` to `acton_ai::approval::desk`, for any front end. Its types keep their names:

- `ApprovalRules` and `Question` are `#[non_exhaustive]`. Build rules with `ApprovalRules::new(mode)` and `preapprove(names)`.
- `Approvals::open` is gone. Pass the approvals to `SafeDefaults::ask_through(&approvals)`, and launch opens the desk.
- `Approvals::set_mode` is gone. Change `cli.approval` with `ActonAI::change_settings`. The desk follows the configuration while the runtime runs.
- A `ToolInvocation` has a `conversation`: the one the call came from, also through delegations.

New: `Approvals::staff_while` refuses what is open when the person leaves, `never_unasked` asks where the mode is `auto`, and `CallAnswered` is broadcast with who decided each call. See [The approval desk](/docs/tools-and-streaming#the-approval-desk).

## Approvals with several conversations

An application with several conversations open can name who answers for each of them, with `Approvals::staff_conversation`. Their questions no longer wait for each other. An application with one conversation has nothing to change.

An "always" now counts only in the conversation it was given in. It used to cover the whole runtime, so with several conversations a person may be asked once more in each.

## A written `deny` comes first

**Breaking.** With the approval mode `deny`, a tool in a `[tool_policy] allow` list or in a job's `tools` used to run all the same. A `deny` that somebody wrote now refuses it: `--approval deny`, `approval = "deny"` under `[cli]`, a change made while a chat runs, or `Approvals::new` with that mode. The model is told that the approval mode refused the call.

- **A job or script that stops working** has both a `deny` and a list. Take the `deny` out. A run with nobody to ask still refuses by default, and that default leaves the listed tools running.
- **A chat's `deny` also holds for its `/again` runs.** They used to ignore the chat's mode.
- **In an application**, use `Approvals::refusing_by_default(tools)` for a run with nobody to ask. `SafeDefaults` without a desk reads the mode from the configuration at launch.
- `ActonAI::approvals()` returns the desk also when an allow list is in force. It used to be `None`.
- A `match` on `ApprovalDecision` can now meet `AsListed`: the call runs because the operator listed the tool.

## Project memory

Facts about projects move out of the sessions database into a file of their own, `project-memory.db`, which every application of one person can share. They are copied with their history the first time 0.44 uses memory, and the old copy stays for a 0.43 that still uses it. Nothing needs to be done by hand. See [Where facts are kept](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#where-facts-are-kept). The schema of the sessions database is unchanged.

**Breaking**, for code that uses facts:

- `FactStore` is a new actor, and it answers the messages about facts: `SaveFact`, `UpdateFact`, `ForgetFact`, `ListFacts`, `ListFactEvents`, `ListFactProjects` and `EraseFactHistory`. A `MemoryStore` answers them with `FactError::WrongStore`. Start one with `FactStore::start(&mut runtime, &FactStoreConfig::shared(&config, None), secrets)` for the person's own work, and with `FactStoreConfig::in_memory()` or `FactStoreConfig::at(file)` for a test or a trial.
- `MemoryTools::new` takes the handle of a `ProjectMemory`, a new actor described below. The project, the application, the session and the store that counts its turns go into the `ProjectMemoryConfig` it starts from.
- `SaveFact` has `refuse_nearly_the_same`. `true` refuses a fact that is saved in slightly other words, with `FactError::NearlySaved`, which carries the one that is there. `false` is the earlier behaviour.
- `UpdateFact` and `ForgetFact` have `expected_revision`. Give the revision the change was decided on, and it is refused with `FactError::ChangedSince`, which carries the fact as it is, when someone else was faster. `None` is the earlier behaviour.
- `EraseFactHistory` has an `author`, and `FactHistoryErased.result` holds an `ErasedHistory`: how many lines lost their text, and which older databases still have it because they could not be reached.
- `Fact`, `FactSource`, `FactAuthor`, `FactEvent` and `FactError` are `#[non_exhaustive]`, and the source, author and event have an `app`. Build an author with `FactAuthor::model` or `FactAuthor::person`.
- The functions in `memory::facts` work on the new file's tables, not on a sessions database.
- `memory::facts::acts_on_a_terminal` is gone. `approval::make_safe` replaces every character that should not reach a screen.
- `PersistenceFileConfig` has a new field, `memory_path`.

Also new: `Project::of_folder` finds the project of a folder a person picked, `config::session_database` says where the command line keeps its chats, and `SessionTurnNow` asks a `MemoryStore` which turn a chat is in.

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

## Saved sessions

**Breaking.** `PersistenceConfig` has a new public field, `session_locks`. Code that lists every field has to name it. `PersistenceConfig::new` and `Default` do not change.

A `MemoryStore` says who may write to a session. Send `ClaimSession` before you read a session you are going to write to, and `ReleaseSession` when you are done:

- `Held` and `HeldHere`: this store has the session, and no other program gets it.
- `OpenElsewhere`: another program has it. Read nothing and write nothing.
- `Unprotected`: the lock could not be taken, for example because the file system has none. You can go on, but say so to the person.

`DeleteSession` refuses a session that another store has claimed. The error's `is_session_open_elsewhere()` is then true.

Programs that share a database share its claims, because the locks are in `session-locks` beside it. Name another folder with `with_session_locks` only for a database that no other program uses.

New: `SessionTurn::starting_at` says how many messages the session holds before the turn. The store saves the turn only there and otherwise answers with `PersistenceErrorKind::TurnOutOfPlace`. Use it when your program can give up on a save and send it again, so that no turn is stored twice.

## Commands and other notes in saved chats

`memory::note::read` takes a user message apart: what the person said, and the notes in it by kind, such as a command they ran with its output and ending. See [Let the person run a command](/docs/conversation-management#let-the-person-run-a-command).

`SessionSummary::opening` passes over notes. It is the start of the person's first question, or the first command they ran, as `!cargo test`, when they asked nothing.

## Setting up a first model

New: `acton_ai::first_model` says what a machine has that can serve a model, asks a server which models it lists, and creates a first configuration file at a path you choose. It is what the CLI's first run and `init` now use. `Choosing`, and `Chooser`, the actor that holds one, keep the state of the choice for a front end that shows it step by step. See [Writing a first file from your own app](/docs/providers-and-configuration#writing-a-first-file-from-your-own-app).

## Settings of one conversation

New: `acton_ai::config::conversation::ConversationSettings` holds the provider, reasoning effort and temperature that a person chose for one conversation, reads and writes them as the text a saved session keeps, and says which provider answers when that session is opened again. Sessions saved by 0.43 are read as they are. A settings list made for one conversation can have the source `SettingSource::Conversation`. See [What one conversation chose for itself](/docs/api-acton-ai#what-one-conversation-chose-for-itself).

## Turns that report to an actor

New, and nothing to change: the actor named with `report_to` is also sent a `RoundStarted` for each request to the model and one `TurnSettled` when nothing of the turn runs any more, and `ToolEnded::output` holds what the tool returned, not redacted. See [Report a turn to an actor](/docs/conversation-management#report-a-turn-to-an-actor).

## What a turn took

New in `acton_ai::record`, each read from a turn's `RunRecord` as plain data, so an application shows it in its own words:

- `TurnReceipt`: the models that answered, the tool calls with who decided them, the tokens, the cost and the web pages the turn drew on.
- `ContextFigures`: how full the model's window was, what the last request carried and what the model no longer has.
- `Setup`: the system prompt, tools, model, sampling and answer format a turn was made with, named by one code. `Setup::changed_since` says which of them differ from an earlier turn.

`DecidedCall::decided_by` is a `DecidedBy`, the approval desk's own type, and `None` when a record from before 0.44 does not say.

`UsageSnapshot::plan_use` says what each ChatGPT plan has used, in tokens and against its cap.
