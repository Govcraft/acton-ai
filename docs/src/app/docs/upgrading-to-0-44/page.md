---
title: Upgrading to 0.44
---

Acton AI 0.44 is in development. This page grows with it. If you only use the CLI, nothing here needs a change from you.

The [changelog entries](https://github.com/Govcraft/acton-ai/tree/main/changelog.d) list everything that has been merged for the release so far.

## Approvals

**Breaking.** The approval desk moved from `acton_ai::cli::approval` to `acton_ai::approval::desk`, for any front end. Its types keep their names:

- `ApprovalRules` and `Question` are `#[non_exhaustive]`. Build rules with `ApprovalRules::new(mode)` and `preapprove(names)`.
- `Approvals::open` is gone. Pass the approvals to `SafeDefaults::ask_through(&approvals)`, and launch opens the desk.
- `Approvals::set_mode` is gone. Change `cli.approval` with `ActonAI::change_settings`. The desk follows the configuration while the runtime runs.
- A `ToolInvocation` has a `conversation`: the one the call came from, also through delegations.

New: `Approvals::staff_while` refuses what is open when the person leaves, `never_unasked` asks where the mode is `auto`, and `CallAnswered` is broadcast with who decided each call. See [The approval desk](/docs/tools-and-streaming#the-approval-desk).
