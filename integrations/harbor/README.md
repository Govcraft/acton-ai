# acton-ai for Harbor

Run [acton-ai](https://github.com/Govcraft/acton-ai) as an agent in
[Harbor](https://harborframework.com), the eval harness behind Terminal-Bench.
Harbor starts each task's container, this adapter installs `acton-ai` in it
and runs the task as one `run-job`, and Harbor scores the result.

Every trial leaves two files in its `agent/` directory:

- `trajectory.json`: the run as an ATIF trajectory. Harbor reads tokens and
  cost from it and shows it in `harbor view`.
- `run.json`: acton-ai's run record. The same run with every request exactly
  as it was sent and the configuration in force, so a failed trial can be
  read and run again.

## Use it

```sh
pip install harbor
pip install ./integrations/harbor        # from a checkout of acton-ai

export ANTHROPIC_API_KEY=...
harbor run -d terminal-bench@2.0 \
    --agent-import-path acton_ai_harbor:ActonAI \
    -m anthropic/claude-opus-5-6
```

The model is written `provider/model`. `anthropic/...`, `openai/...` and
`ollama/...` use acton-ai's built-in providers. For any other
OpenAI-compatible endpoint, give its address and the variable that holds its
key:

```sh
harbor run -d terminal-bench@2.0 \
    --agent-import-path acton_ai_harbor:ActonAI \
    -m together/meta-llama/Llama-4-70b \
    --ak api_base=https://api.together.xyz/v1 \
    --ak api_key_env=TOGETHER_API_KEY
```

The API key is read from your environment, or from `--ae NAME=value`, and is
passed to the run as an environment variable. It is never written to the
config or to either output file.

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

- `--approval auto`: nobody is there to ask, and the container is disposable.
- The config turns acton-ai's own process sandbox off, because the task
  container is the sandbox.
- A project's `AGENTS.md` files are added to the system prompt, as in any
  other acton-ai run.

## Requirements and limits

- The acton-ai release must have `run-job --trajectory`. The adapter checks
  this during setup and stops with a message if the release is too old.
- Release binaries are built for glibc Linux on x86-64 and arm64. A task
  image based on Alpine needs a `binary_path` build for musl.
- The trajectory is ATIF 1.8. Images in messages are not part of it yet.

## Develop

```sh
cd integrations/harbor
pip install -e '.[test]'
pytest
```

The tests use a stand-in container and check a real trajectory against
Harbor's own models, so they need neither Docker nor a model.
