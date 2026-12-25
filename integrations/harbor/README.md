# acton-ai for Harbor

Run [acton-ai](https://github.com/Govcraft/acton-ai) as an agent in
[Harbor](https://harborframework.com), the eval harness behind Terminal-Bench.
Harbor starts each task's container, this adapter installs `acton-ai` in it
and runs the task as one `run-job`, and Harbor scores the result.

Every trial leaves two files in its `agent/` directory:

- `trajectory.json`: the run as an ATIF trajectory. Harbor reads tokens from
  it, and cost when you give the model's prices, and shows it in
  `harbor view`.
- `run.json`: acton-ai's run record. The same run with every request exactly
  as it was sent and the configuration in force, so a failed trial can be
  read and run again.

## Use it

```sh
pip install harbor
pip install ./integrations/harbor        # from a checkout of acton-ai

export ANTHROPIC_API_KEY=...
harbor run -d terminal-bench@2.0 \
    --agent acton_ai_harbor:ActonAI \
    -m anthropic/claude-opus-5-6
```

The adapter needs an acton-ai that has `run-job --trajectory`, which is newer
than release 0.42.0. Until a release has it, build acton-ai from this checkout
for Linux and add `--ak binary_path=/path/to/acton-ai`.

The model is written `provider/model`. `anthropic/...`, `openai/...` and
`ollama/...` use acton-ai's built-in providers. For any other
OpenAI-compatible endpoint, give its address and the variable that holds its
key:

```sh
harbor run -d terminal-bench@2.0 \
    --agent acton_ai_harbor:ActonAI \
    -m together/meta-llama/Llama-4-70b \
    --ak api_base=https://api.together.xyz/v1 \
    --ak api_key_env=TOGETHER_API_KEY
```

The API key is read from your environment, or from `--ae NAME=value`, and is
passed to the run as an environment variable. It is never written to the
config. acton-ai does not pass it on to the shell commands the model runs,
and replaces it with `[redacted]` if it turns up in either output file
anyway. A process in the container can still read the key from acton-ai's
own environment under `/proc`, so use a key you would give the task.

## Options

Each is passed as `--ak name=value`.

| Option | Default | What it does |
| --- | --- | --- |
| `binary_path` | none | Upload this local Linux `acton-ai` binary instead of downloading a release. Use it to evaluate a build that is not released yet. |
| `api_base` | none | The model endpoint, for a provider other than Anthropic, OpenAI or a local Ollama. |
| `api_key_env` | the provider's usual variable | The variable that holds the API key. |
| `max_tool_rounds` | `100` | How many times the model may ask for tools before the run stops. |
| `system_prompt` | a short autonomous-agent prompt | Replaces the system prompt. |
| `workspace` | the task's working directory | The directory acton-ai's file tools are confined to. Shell commands are not confined. |
| `input_price`, `output_price` | none | What the model costs, in dollars per million tokens. With both, the run's cost is in the trajectory and Harbor reports it. Without them no cost is reported. |
| `cache_read_price`, `cache_write_price` | free | The prices of cached input tokens, beside the two above. |

Harbor's own agent version option chooses the acton-ai release. Without it,
the latest release is installed.

## What the run looks like

Inside the container the adapter runs:

```sh
printf %s "$INSTRUCTION" | acton-ai --config /installed-agent/acton-ai.toml \
    --approval auto --workspace "$PWD" \
    run-job harbor \
    --record /logs/agent/run.json \
    --trajectory /logs/agent/trajectory.json
```

The command ends with acton-ai's own exit status, so Harbor records a run
that failed as failed and still scores what it left behind. A run that failed
because its provider did (exit status 5) is reported as an API error, which
Harbor retries and does not count as a score.

Both files are written while the run goes. A run that Harbor stops at the
task's time limit leaves them as they stood, with `meta.status` still
`running`, and Harbor still gets its token counts.

- `--approval auto`: nobody is there to ask, and the container is disposable.
- The config turns acton-ai's own process sandbox off, because the task
  container is the sandbox.
- A project's `AGENTS.md` files are added to the system prompt, as in any
  other acton-ai run.

## Requirements and limits

- The acton-ai release must have `run-job --trajectory`. The adapter checks
  this during setup and stops with a message if the release is too old.
- Release binaries are built for Linux on x86-64 and arm64 and need glibc
  2.39 or newer, as in Ubuntu 24.04 and Debian 13. In an older image, such as
  Debian 12 or Ubuntu 22.04, or one based on Alpine, the binary does not
  start: setup stops and shows the loader's message. Pass a build made for
  that image with `binary_path`.
- The trajectory is ATIF 1.8. Images in messages are not part of it yet.

## Develop

```sh
cd integrations/harbor
pip install -e '.[test]'
pytest
```

The tests use a stand-in container and check a real trajectory against
Harbor's own models, so they need neither Docker nor a model.
