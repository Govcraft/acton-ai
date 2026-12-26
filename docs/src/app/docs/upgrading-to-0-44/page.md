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
