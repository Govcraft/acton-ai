---
title: Upgrading to 0.44
---

Acton AI 0.44 is in development. This page grows with it. If you only use the CLI, read [A written `deny` comes first](#a-written-deny-comes-first).

The [changelog entries](https://github.com/Govcraft/acton-ai/tree/main/changelog.d) list everything that has been merged for the release so far.

## Instruction files

**Breaking.** `InstructionLayer`, one `AGENTS.md` that was read, is `#[non_exhaustive]`. A struct literal no longer compiles outside the library. Build one with `InstructionLayer::new` and set the public fields you need. A pattern that names its fields needs `..` at the end.

New, for an application that asks a person before it uses a file somebody else wrote:

- `InstructionLayer::leads_to` is the file a linked `AGENTS.md` leads to. Show it before the person agrees.
- `agreements::Agreements` is an actor that keeps the answers. Ask it with `CheckAgreement`, tell it with `RecordAnswer`. An answer covers the path, the text and where a link leads, so a file that changes is asked about again.
- `AgentInstructions::keeping` drops the layers a person left out.
- `TurnOptions::context_sources` names the files a turn was told of in the audit trail.

## Approvals

**Breaking.** The approval desk moved from `acton_ai::cli::approval` to `acton_ai::approval::desk`, for any front end. Its types keep their names:

- `ApprovalRules` and `Question` are `#[non_exhaustive]`. Build rules with `ApprovalRules::new(mode)` and `preapprove(names)`.
- `Approvals::open` is gone. Pass the approvals to `SafeDefaults::ask_through(&approvals)`, and launch opens the desk.
- `Approvals::set_mode` is gone. Change `cli.approval` with `ActonAI::change_settings`. The desk follows the configuration while the runtime runs.
- A `ToolInvocation` has a `conversation`: the one the call came from, also through delegations.

New: `Approvals::staff_while` refuses what is open when the person leaves, `never_unasked` asks where the mode is `auto`, and `CallAnswered` is broadcast with who decided each call. See [The approval desk](/docs/tools-and-streaming#the-approval-desk).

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

- `FactStore` is a new actor, and it answers the messages about facts: `SaveFact`, `UpdateFact`, `ForgetFact`, `ListFacts`, `ListFactEvents`, `ListFactProjects` and `EraseFactHistory`. A `MemoryStore` answers them with `FactError::WrongStore`. Start one with `FactStore::start(&mut runtime, &FactStoreConfig::shared(&config, None))` for the person's own work, and with `FactStoreConfig::in_memory()` or `FactStoreConfig::at(file)` for a test or a trial.
- `MemoryTools::new` takes the handle of a `FactStore`. Add `.in_app("your-app")`, so a fact says which application saved it, and `.counting_turns_in(memory_store)`, so it names the turn as before.
- `UpdateFact` and `ForgetFact` have `expected_revision`. Give the revision the change was decided on, and it is refused with `FactError::ChangedSince`, which carries the fact as it is, when someone else was faster. `None` is the earlier behaviour.
- `EraseFactHistory` has an `author`, and `FactHistoryErased.result` holds an `ErasedHistory`: how many lines lost their text, and which older databases still have it because they could not be reached.
- `Fact`, `FactSource`, `FactAuthor`, `FactEvent` and `FactError` are `#[non_exhaustive]`, and the source, author and event have an `app`. Build an author with `FactAuthor::model` or `FactAuthor::person`.
- The functions in `memory::facts` work on the new file's tables, not on a sessions database.
- `memory::facts::acts_on_a_terminal` is gone. `approval::make_safe` replaces every character that should not reach a screen.
- `PersistenceFileConfig` has a new field, `memory_path`.

Also new: `Project::of_folder` finds the project of a folder a person picked, `config::session_database` says where the command line keeps its chats, and `SessionTurnNow` asks a `MemoryStore` which turn a chat is in.

## Saved sessions

**Breaking.** `PersistenceConfig` has a new public field, `session_locks`. Code that lists every field has to name it. `PersistenceConfig::new` and `Default` do not change.

A `MemoryStore` says who may write to a session. Send `ClaimSession` before you read a session you are going to write to, and `ReleaseSession` when you are done:

- `Held` and `HeldHere`: this store has the session, and no other program gets it.
- `OpenElsewhere`: another program has it. Read nothing and write nothing.
- `Unprotected`: the lock could not be taken, for example because the file system has none. You can go on, but say so to the person.

`DeleteSession` refuses a session that another store has claimed. The error's `is_session_open_elsewhere()` is then true.

Programs that share a database share its claims, because the locks are in `session-locks` beside it. Name another folder with `with_session_locks` only for a database that no other program uses.

New: `SessionTurn::starting_at` says how many messages the session holds before the turn. The store saves the turn only there and otherwise answers with `PersistenceErrorKind::TurnOutOfPlace`. Use it when your program can give up on a save and send it again, so that no turn is stored twice.

## Setting up a first model

New: `acton_ai::first_model` says what a machine has that can serve a model, asks a server which models it lists, and creates a first configuration file at a path you choose. It is what the CLI's first run and `init` now use. See [Writing a first file from your own app](/docs/providers-and-configuration#writing-a-first-file-from-your-own-app).

## Settings of one conversation

New: `acton_ai::config::conversation::ConversationSettings` holds the provider, reasoning effort and temperature that a person chose for one conversation, reads and writes them as the text a saved session keeps, and says which provider answers when that session is opened again. Sessions saved by 0.43 are read as they are. A settings list made for one conversation can have the source `SettingSource::Conversation`. See [What one conversation chose for itself](/docs/api-acton-ai#what-one-conversation-chose-for-itself).

## Several conversations and one desk

An application with several conversations open can name who answers for each of them, with `Approvals::staff_conversation`. Their questions no longer wait for each other. An application with one conversation has nothing to change.

An "always" now counts only in the conversation it was given in. It used to cover the whole runtime, so with several conversations a person may be asked once more in each.
