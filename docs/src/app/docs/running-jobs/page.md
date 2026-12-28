---
title: Running Jobs
---

Define an endpoint once and give each job its own prompt, model settings and answer format. For an individual attempt, override only what changes. A job starts with a fresh prompt. Add `--session NAME` to record the exchange without replaying the session's history.

A Rust program can run the same jobs without the command. See [Running Jobs from Rust](/docs/running-jobs-from-rust).

The proposal, sampling and configuration flags below require Acton AI 0.41.0 or later. Check `acton-ai run-job --help` for `--tools`, `--seed` and `--set`. Older CLIs can silently ignore unfamiliar job keys. See [the 0.40 guide](/docs/upgrading-to-0-40) for the text and schema modes available in that release.

## Share one endpoint across jobs

Save this as `jobs.toml`. Replace the URL and model with your own tool-capable server. The second job also needs the `outline-tools.json` file below.

```toml
default_provider = "local"

[providers.local]
type = "openai-compatible"
base_url = "http://127.0.0.1:8080/v1"
model = "local-model"
seed = 42
temperature = 0.5
max_tokens = 2048

[jobs.write]
system_prompt = "Write a short story from the brief. Return just the story."
tools = []
temperature = 1.0
max_tokens = 800

[jobs.edit-outline]
system_prompt = "Choose one edit. Decline if every passage belongs."
proposal_tools = "outline-tools.json"
tools = []
```

By default, a job sends trimmed stdin as the user message. A `message_template` can combine `{{input}}` with placeholders such as `{{audience}}` supplied by `--param audience=editors`. Choose exactly one of `system_prompt` and `system_prompt_file`. The CLI reads prompt and answer files only for the selected job.

## Change one invocation

Use the same seed for the same attempt and vary it across retries. A seed is a request to the server. Reproducibility depends on the model and serving stack.

```bash
attempt=1
acton-ai --config jobs.toml --set providers.local.timeout_secs=90 \
  run-job write --seed "$((42 + attempt))" --json < brief.txt
```

This request uses seed 43, the job's temperature of 1.0 and its limit of 800 generated tokens. The next ordinary run uses seed 42. Check the exit status and `stop_reason` before accepting the answer. A value of `max_tokens` can mean the text was cut short.

`chat` and `run-job` accept the same sampling flags. On interactive chat they last for that invocation, including later turns. Each flag takes precedence over the job, then the selected provider. Similarly, `--provider NAME` wins over a job's `provider` and the configured `default_provider`.

| TOML on a provider or job | Flag for one call |
| --- | --- |
| `max_tokens` | `--max-tokens 800` |
| `temperature` | `--temperature 1.0` |
| `top_k` and `top_p` | `--top-k 20 --top-p 0.9` |
| `frequency_penalty` and `presence_penalty` | `--frequency-penalty 0.2 --presence-penalty 0.1` |
| `seed` | `--seed 43` |
| `stop_sequences` | `--stop-sequence END --stop-sequence DONE` |
| `reasoning_effort` | `--reasoning-effort none` |

Each stop list replaces the entire inherited list. Use `stop_sequences = []` to clear it. `--max-tokens` sets the completion limit on the selected provider and its failovers. The context window has its own setting. Check [which options your provider supports](/docs/providers-and-configuration#available-parameters). For additional wire fields such as `lora`, use [`--extra-body`](/docs/providers-and-configuration#model-specific-request-fields). Standard request fields such as `seed` stay reserved.

### Edit other TOML settings

Use `--set PATH=VALUE` for a key at any depth. `--unset PATH` removes an existing key. The CLI removes keys first, applies assignments in command-line order, then validates the resulting config. It leaves the file unchanged. Preview the result without contacting the model.

```bash
acton-ai --config jobs.toml \
  --unset jobs.write.max_tokens \
  --set 'jobs.write.stop_sequences=["END","DONE"]' \
  --set providers.local.timeout_secs=90 config --json |
  jq '.config | {write: .jobs.write, timeout: .providers.local.timeout_secs}'
```

The write job now inherits the provider's token limit. Setting `providers.local.temperature` still leaves the job's own temperature in force. To replace both, use `--temperature`. To switch a job from an inline prompt to a file, pass `--unset jobs.write.system_prompt --set jobs.write.system_prompt_file=writer.md`.

Use TOML booleans, numbers, arrays and inline tables. Plain strings work too. Quote the entire assignment in the shell to preserve TOML quotes, for example `--set 'providers.local.model="001"'`. Quote dotted names inside a path, as in `--set 'providers."local.dev".seed=43'`. Keep secrets out of shell history and process arguments. Use `api_key_env` or `api_key_file` for provider credentials.

`chat`, `run-job`, `heartbeat` and `config` load these edits. `session` and `memory` accept edits to `persistence.db_path` and `persistence.memory_path`. Use `--file` for audit queries and `--socket` for runtime controls.

## Send images with a job

Add `--image PATH` to send an image with the job's message. Repeat it for more images. The files must be JPEG, PNG, GIF or WebP, and the model has to accept images. A path that cannot be read stops the job before any request is made.

```sh
acton-ai --config jobs.toml run-job describe --image chart.png < question.txt
```

A [record](#keep-a-record-of-each-attempt) of the run keeps the images, so the record alone shows what the model was sent.

## Keep a record of each attempt

Add `--record runs/` to write everything an attempt did to a JSON file in `runs/`: each request and reply, each tool call and whether it was approved, tokens, cost, timing, and the configuration in force after `--set` and `--unset`. An attempt that starts and then fails leaves a record too. Set `record = "runs"` under `[cli]` to record every run.

```sh
acton-ai --config jobs.toml --set providers.local.seed=43 run-job write --record runs/ < brief.txt
jq '{job: .meta.job, seed: .meta.config.effective.providers.local.seed, ms: .duration_ms, tokens: .usage}' runs/*.json
```

The record keeps messages and tool results as they were sent, without redaction. Credentials in the configuration are replaced with `[redacted]`. The [CLI guide](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#record-a-run) lists every field.

## Evaluate a job

`eval` runs a job once for every case in a JSON Lines file and checks each answer. Every trial is the run `run-job` would have made for that input.

```json
{"id": "refund", "input": "Where is my refund?", "expect": {"contains": "5 days"}}
{"id": "triage", "input": "The app crashes on login", "expect": {"json": {"severity": "high"}}}
```

```sh
acton-ai --config jobs.toml eval support --dataset cases.jsonl --trials 3 --out eval/main/
acton-ai --config jobs.toml --set providers.local.model=qwen3:8b \
    eval support --dataset cases.jsonl --trials 3 \
    --baseline eval/main/results.json --max-drop 0.05
```

The first command exits with code 8 if any trial fails. The second compares its pass rate with the first run, case by case, and exits with code 8 only if it fell by more than five points. `--out` keeps `results.json` and a run record for every trial. The [CLI guide](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#evaluate-a-job) lists the checks, the grader command and how the numbers are worked out.

To compare models over the same cases, give `--model` once for each. The command prints a table and says which differences are more than chance:

```sh
acton-ai --config jobs.toml eval support --dataset cases.jsonl --trials 3 \
    --model gemma --model luna --model luna,effort=high
```

A Rust program can [run an evaluation itself](/docs/running-evaluations-from-rust). It can also open those results with [`acton_ai::eval`](https://docs.rs/acton-ai/latest/acton_ai/eval/index.html), compare two runs and hold one against another bar:

```rust
use acton_ai::eval::{Bar, Baseline, EvalResults};

let main = Baseline::read(Path::new("eval/main/results.json"))?;
let candidate = EvalResults::read(Path::new("eval/candidate/results.json"))?;

let verdict = candidate.held_to(Bar::default().max_drop(0.05), Some(&main));
println!("passed: {}, undecided: {}", verdict.passed, verdict.undecided);
```

`Grader` is what `--grader` runs, and `Grader::function` judges answers in Rust. Both can say that they could not judge an answer, a command with exit code 75. A function that panics fails the answer, unless it panicked for every answer: then the grader is taken to be broken.

`EvalResults::read` opens every `results.json` since 0.44. A file that a later version wrote in another layout is refused, and the message says so.

When a run goes wrong in production, turn its record into a case:

```sh
acton-ai case runs/RECORD.json --expect '{"contains": "5 days"}' --dataset cases.jsonl
```

Only the run's input is copied. Values marked as credentials are replaced with `[redacted]`. A check or a name that holds one of your configured keys is refused, because with the key replaced it would check something else. Private data is not recognised, so read the case before you commit it.

## Return one proposed action

When another program owns the decision to change data, let the model propose a single operation. Save a JSON array of native tool definitions as `outline-tools.json` beside `jobs.toml`.

```json
[
  {
    "name": "drop_passage",
    "description": "Suggest removing one numbered passage.",
    "input_schema": {
      "type": "object",
      "properties": { "passage": { "type": "integer", "minimum": 1 } },
      "required": ["passage"],
      "additionalProperties": false
    }
  },
  {
    "name": "decline",
    "description": "Leave the outline unchanged.",
    "input_schema": { "type": "object", "properties": {}, "additionalProperties": false }
  }
]
```

```bash
printf '%s\n' 'Remove passage 3 because it repeats passage 1.' |
  acton-ai --config jobs.toml run-job edit-outline --json
```

The result includes the chosen operation, for example

```json
{
  "schemaVersion": 2,
  "job": "edit-outline",
  "stop_reason": "tool_use",
  "tool_call": { "name": "drop_passage", "arguments": { "passage": 3 } }
}
```

The full envelope also contains usage counts. Without `--json` the CLI prints only the object inside `tool_call`. A recorded session stores that same choice. Check that the passage exists and the operation is allowed before applying it.

Acton offers only the declared choices and executes no tools. An empty list, duplicate name or invalid schema fails before dispatch. The CLI checks the selected arguments locally, with up to two repairs for invalid or multiple calls within the round limit. No call or exhausted repairs produce a nonzero exit without an answer.

Use `--tools FILE` for a request-specific list. Use `--schema FILE` for one checked JSON `value`. Either flag replaces the job's answer mode. Specify at most one flag and at most one of `proposal_tools` and `output_schema` in the job. Flag paths start at the working directory. Paths configured in the job start at the directory containing the TOML.

## Migrate from 0.40

- Correct unknown provider and job keys. A load error now names the table and key. Move custom model fields to `extra_body`.
- Check `--provider` in scripts that relied on a job always selecting its own endpoint. A flag now wins.
- Check `persistence.db_path` before opening existing sessions. Relative database paths resolve beside the TOML. Chat uses `cli.default_session` when no session is requested, and the chat of the project it is started in when that is unset. `--system` takes precedence over a stored session prompt, then `cli.default_system_prompt`.
- In Rust struct literals, add `overrides: Default::default()` to `Cli`, `sampling: Default::default()` to both `ChatArgs` and `RunJobArgs`, and `tools: None` to `RunJobArgs`. For `JobConfig`, initialize `proposal_tools` and the nine settings in the table above to `None` to inherit existing behavior. Use [`ConversationBuilder::sampling`](/docs/api-conversation#sampling) to set request defaults for one conversation.
