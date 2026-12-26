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

## Setting up a first model

New: `acton_ai::first_model` says what a machine has that can serve a model, asks a server which models it lists, and creates a first configuration file at a path you choose. It is what the CLI's first run and `init` now use. See [Writing a first file from your own app](/docs/providers-and-configuration#writing-a-first-file-from-your-own-app).
