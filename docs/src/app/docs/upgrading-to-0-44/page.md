---
title: Upgrading to 0.44
---

Acton AI 0.44 is in development. This page grows with it. If you only use the CLI, nothing here needs a change from you.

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

## Setting up a first model

New: `acton_ai::first_model` says what a machine has that can serve a model, asks a server which models it lists, and creates a first configuration file at a path you choose. It is what the CLI's first run and `init` now use. See [Writing a first file from your own app](/docs/providers-and-configuration#writing-a-first-file-from-your-own-app).

## Approval questions

A person can now read all of a call before they allow it, and a call that no front end would show in full is refused without asking. The approval desk refuses it for you. An application with its own approval hook should do the same: before it asks, deny a call that `approval::too_long_to_ask` names a reason for. The reason tells the model to make smaller calls. It applies to a call with more than 200,000 bytes of arguments (`Limits::whole_bytes`).

A change the model proposes to a setting is shown in full too. `ProposeSetting::reason` is now the whole reason, up to 2,000 characters, where it was cut at 120. A longer one is refused, and the person is not asked. Where a card has no room for that much, `ProposeSetting::parts(Extent::Short, &limits)` gives each text by its two ends and says in `shortened` that it did. `Extent::Whole` gives all of it.
