---
title: Upgrading to 0.40
---

Acton AI 0.40 lets a job read its prompt from disk, pass model-specific request fields and return a checked JSON object. If a script consumes `chat --json` or `run-job --json`, update its response parser for version 2. Existing inline prompts and plain text jobs continue to work.

Install the CLI with `cargo install acton-ai --version 0.40.0`. If you are upgrading from 0.38 or earlier, review [the 0.39 changes](/docs/upgrading-to-0-39) to reasoning, tool access and Acton Reactive first.

## Check how the answer ended

Single-shot chat and jobs now include `schemaVersion`, `stop_reason` and three usage counters at the top level. A successful exit can still mean the model ran out of tokens. Check the stop reason before passing a draft to another step.

```json
{
  "schemaVersion": 2,
  "job": "rewrite",
  "text": "The report is ready for editors.",
  "stop_reason": "end_turn",
  "input_tokens": 39,
  "output_tokens": 12,
  "reasoning_tokens": 4,
  "token_count": 7
}
```

- `end_turn` indicates a normal finish. Treat `max_tokens` as incomplete. A schema job can finish with `tool_use` because the final tool call supplies the answer.
- The final round supplies `stop_reason`. Usage includes all rounds, including repairs. `input_tokens` excludes cached input. `output_tokens` already includes `reasoning_tokens`. A missing provider count appears as zero.
- Keep `tokenCount` for chat and `token_count` for jobs if you count streamed events. For model usage, read the new counters.

## Run a job with a prompt and schema on disk

Copy [the 0.40 starter files](https://github.com/Govcraft/acton-ai/tree/v0.40.0/skills/acton-ai/assets) together. In `jobs.toml`, choose your server and a model that supports named tool calls. The judge needs only these settings.

```toml
default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "local-model"
base_url = "http://127.0.0.1:8080/v1"

[jobs.judge]
system_prompt_file = "judge.md"
message_template = "Assess this draft.\n\n{{input}}"
output_schema = "score.json"
tools = []
```

```bash
acton-ai --config jobs.toml run-job judge --json < draft.txt
```

The job reads both files relative to the loaded TOML on each run. Choose exactly one of `system_prompt` and `system_prompt_file`. Prompt files are literal UTF-8. Put substitutions in `message_template`. For a different schema on one run, pass `--schema FILE`. A relative flag path starts in the current working directory.

Use an object schema with explicit required properties and local references. Acton checks the schema offline before contacting the model. With `tools = []`, the model must call `structured_output` to supply the answer. When you enable other tools, it can use those first. Acton sends validation errors back for up to two repairs within the tool round limit. If the answer still fails, the command exits nonzero with the last diagnostic.

The validated result replaces `text` with `value` in the version 2 response. Without `--json`, stdout contains just the validated JSON.

```json
{
  "schemaVersion": 2,
  "job": "judge",
  "value": { "score": 4, "reason": "The main idea comes first." },
  "stop_reason": "tool_use",
  "input_tokens": 145,
  "output_tokens": 34,
  "reasoning_tokens": 0,
  "token_count": 0
}
```

The [0.40 CLI skill](https://github.com/Govcraft/acton-ai/tree/v0.40.0/skills/acton-ai) includes a complete rewrite and judge pipeline. See [Installation](/docs/installation#install-the-cli-skill) to use it in a coding agent.

## Pass model-specific fields

Use `extra_body` on a named provider or job. Use `--extra-body` with `chat` or `run-job` for one invocation. Keys use the provider's exact spelling and appear at the top level of the outgoing request. On a server with a writing adapter already loaded at scale zero, the starter's rewrite job can activate it for one call.

```bash
acton-ai --config jobs.toml run-job rewrite --param audience=editors \
  --extra-body '{"lora":[{"id":0,"scale":1}]}' < draft.txt
```

The flag overrides job settings, which override provider defaults. Matching keys replace entire values, including arrays and nested objects. Acton rejects keys it manages, including `messages`, `tools`, `model` and `stream`. See [model-specific request fields](/docs/providers-and-configuration#model-specific-request-fields) for Rust and TOML examples.

## Update Rust code

Update each crate you use directly. Keep the inference libraries on the same release series when sharing `Usage`. The runtime still uses Acton Reactive 10.0.0.

```bash
cargo add acton-ai@0.40.0
cargo add acton-llm@0.3.0
cargo add acton-inference-accounting@0.3.0
```

| Exhaustive struct literal | Change for existing behavior |
| --- | --- |
| `SamplingParams`, `NamedProviderConfig` | Add `extra_body: ExtraBody::default()` or use a default initializer where available. |
| `JobConfig` | Wrap the old `system_prompt` in `Some(...)`. Add `system_prompt_file: None`, `output_schema: None` and `extra_body: ExtraBody::default()`. |
| `ChatArgs`, `RunJobArgs` | Add `extra_body: None`. Add `schema: None` to `RunJobArgs` as well. |

For exhaustive patterns, bind the new fields or use `..`. Both `ProviderConfig::with_extra_body` and `SamplingParams::with_extra_body` validate a JSON object and return a result. The prompt and conversation builders accept a validated `ExtraBody`.
