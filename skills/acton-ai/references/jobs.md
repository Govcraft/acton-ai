# Jobs and machine-readable output

## Run a text step and a checked step

Copy [the starter files](../assets/) to a working directory. Keep `jobs.toml`, `judge.md` and `score.json` together. Set the provider endpoint and model in `jobs.toml`. The judge needs a model that can call a named tool. Check that `acton-ai run-job --help` lists `--schema`.

From the copy, with the document in `draft.txt`, run the steps separately so each can fail before its output reaches the next one.

```bash
set -euo pipefail
revision=$(
  acton-ai --config jobs.toml run-job rewrite --param audience=editors --json < draft.txt |
    jq -er 'if .schemaVersion == 2 and .stop_reason == "end_turn" and
               (.text | type == "string" and test("\\S"))
            then .text else error("Incomplete revision. Skipping judge.") end'
)
printf '%s\n' "$revision" |
  acton-ai --config jobs.toml run-job judge --json |
  jq -e 'select(.schemaVersion == 2 and (.stop_reason == "tool_use" or .stop_reason == "end_turn")) | .value | select(type == "object")'
```

The example accepts only normal prose completion for the rewrite. A job that intentionally uses stop sequences can decide separately whether to accept `stop_sequence`.

## Define another job

- Set exactly one of `system_prompt` and `system_prompt_file`. File contents are read as literal UTF-8 each run. Put request variables in `message_template`.
- `{{input}}` receives nonempty, trimmed stdin. `--param key=value` is repeatable and substitutes `{{key}}` as a string. Omit `message_template` to send stdin directly. Supply every placeholder the template needs. An unresolved placeholder remains literal.
- Route a job to a named `provider` when it should always use that model. It takes precedence over `--provider`. Set `tools = []` for a pure transformation. See [providers and tools](providers.md) for more options.
- `output_schema` names a JSON Schema file. It and `system_prompt_file` resolve relative to the loaded TOML. The override `--schema FILE` resolves relative to the caller's working directory, even if the TOML is elsewhere.

Use a self-contained object schema with explicit `required` properties. Set `additionalProperties` to `false` for a closed shape. Validation resolves local references offline. The provider receives the schema in the synthetic `structured_output` tool. Check provider support before using advanced schema keywords.

The model can call selected tools first. With no other tools, the answer tool is forced immediately. The normal extraction loop returns validation errors to the model for up to two repairs. The round limit (`--max-rounds` before `max_tool_rounds`) also applies. If validation still fails, the command exits nonzero with the last diagnostic. A malformed provider stream or an unsupported tool call can fail earlier.

## Parse results

| Command | Answer with `--json` | Stream event count |
| --- | --- | --- |
| Single-shot `chat` | `text`, plus `session` and `role` | `tokenCount` |
| Text `run-job` | `text`, plus `job` | `token_count` |
| Schema `run-job` | `value` as native JSON, plus `job` | `token_count` |

Without `--json`, a schema job writes the validated JSON value by itself. A recorded job stores that value as the assistant message. Text jobs print the answer directly.

Version 2 puts `schemaVersion`, `stop_reason`, `input_tokens`, `output_tokens` and `reasoning_tokens` at the top level. The final model round supplies the stop reason. Counts accumulate across rounds, including repairs. Input excludes cached tokens. Reasoning is already part of output. Zero can mean the provider did not report a count. Never use the stream event count for billing.
