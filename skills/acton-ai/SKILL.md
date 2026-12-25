---
name: acton-ai
description: Configure and run the acton-ai CLI for persistent chat, repeatable model jobs, per-call overrides, validated tool proposals and JSON, provider-specific request fields, and session or runtime diagnostics. Use for shell commands, scripts, and workflow integrations that invoke acton-ai.
---

# Acton AI CLI

Use `acton-ai` as a subprocess. Keep the user's existing model, configuration and session choices. Read the installed binary's help before relying on a new option.

```sh
acton-ai --version
acton-ai run-job --help
acton-ai --json config | jq '{config_path, db_path, default_provider, jobs: (.config.jobs // {} | keys)}'
```

Use the same `--config FILE` for inspection and execution. Without it, the CLI tries `./acton-ai.toml` first, then the platform config directory (`~/.config/acton-ai/config.toml` on Linux). A file in the current directory can select an endpoint and start MCP servers. Inspect unfamiliar configs before sending prompts or launching the runtime. Share only the relevant fields from the report.

## Choose the command

- For one message with history, use `acton-ai chat --session review --create -m "Summarize our decision." --json`. Reusing the name resumes the session. Without `--session`, chat uses the session of the project it is started in, which is shared across invocations started in that Git checkout.
- For piped content, omit `-m`. It takes precedence over stdin. For example, `acton-ai chat --system "Summarize the supplied notes." --json < notes.txt` reads the file as the message.
- For an independent workflow step, use `acton-ai run-job NAME --json < input.txt`. The job starts with its own prompt. `--session` or `ACTON_SESSION` records the exchange without restoring earlier turns. Check for an inherited `ACTON_SESSION` if no persistence is wanted.
- For a job or pipeline, read [jobs and output](references/jobs.md). The [starter configuration](assets/jobs.toml) includes a rewrite, a schema-checked judge and a proposed outline edit. Keep the assets together when copying them.
- For a new seed on each attempt, temporary settings, model selection, request extensions such as `lora`, or missing tools, read [providers and tools](references/providers.md).
- For history, audit, heartbeat, or a running process, read [sessions and operations](references/operations.md).

## Check the result

Check the process exit status before consuming stdout. Keep stderr separate. For version 2 chat and job results, inspect `stop_reason` before accepting text. A successful exit with `max_tokens` still means the answer was cut short. A validated job can finish with `tool_use` and return `value` or `tool_call`. Check that the proposed operation is authorized and appropriate for the current input before applying it. Avoid rerunning a job with side effects until you know which tools already ran.

Check for `--tools`, `--seed` and `--set` before using proposal jobs or per-call settings. These require Acton AI 0.41.0 or later. Version 0.39.0 also lacks `--schema`, `--extra-body` and version 2 completion metadata. Older binaries can silently ignore new TOML keys. Verify the response shape. From a checkout, `cargo run -p acton-ai --bin acton-ai -- run-job --help` selects the workspace binary.
