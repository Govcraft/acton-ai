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
harbor run -d terminal-bench/terminal-bench-2-1 \
    --agent acton_ai_harbor:ActonAI \
    -m anthropic/claude-opus-5-6
```

### Which task set

| Dataset | Tasks | Time limit of a task |
| --- | --- | --- |
| `terminal-bench/terminal-bench@4.1.0` | 66, three of which need a GPU | 8 hours each |
| `terminal-bench/terminal-bench-2-1` | 89 | mostly 15 to 60 minutes, at most 3 hours 20 minutes |

Start with a few tasks of 2.1 to see that your model and key work: add
`-i terminal-bench/<task>` for each task to run. The defaults of this adapter suit both
sets. Every request of a long task sends the whole conversation again, so
give the prices of your model (see the options below) and look at the cost of
a few trials before you start a whole set.

Harbor itself sends usage events, with the names of the agent and the model,
to its makers. `export HARBOR_TELEMETRY=off` turns that off.

### Which release of acton-ai

The adapter needs acton-ai 0.43.0 or newer, which has `run-job --trajectory`.
Until 0.43.0 is released, build acton-ai from this checkout for Linux and add
`--ak binary_path=/path/to/acton-ai`. A static build works in every task image:

```sh
sudo apt-get install -y clang make musl-tools
rustup target add x86_64-unknown-linux-musl
cargo build -p acton-ai --release --target x86_64-unknown-linux-musl
```

On an arm64 machine use `aarch64-unknown-linux-musl`, and first run
`export CFLAGS_aarch64_unknown_linux_musl=-mno-outline-atomics`.

The model is written `provider/model`. `anthropic/...`, `openai/...` and
`ollama/...` use acton-ai's built-in providers. For any other
OpenAI-compatible endpoint, give its address and the variable that holds its
key:

```sh
harbor run -d terminal-bench/terminal-bench-2-1 \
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

### A model server on your own machine

Inside a task's container, `localhost` is the container. To let the run reach
a model server that listens on the host's loopback address, put the container
on the host's network with a small compose file:

```yaml
# host-net.yaml
services:
  main:
    network_mode: host
```

```sh
export LOCAL_KEY=unused       # any value, if the server asks for no key
harbor run -d terminal-bench/terminal-bench-2-1 \
    --agent acton_ai_harbor:ActonAI \
    -m local/my-model \
    --ak api_base=http://127.0.0.1:8080/v1 \
    --ak api_key_env=LOCAL_KEY \
    --ak context_window=32768 \
    --extra-docker-compose host-net.yaml
```

The container can then reach everything else on the host's loopback address
too, so do this only with tasks you trust.

## Options

Each is passed as `--ak name=value`.

| Option | Default | What it does |
| --- | --- | --- |
| `binary_path` | none | Upload this local Linux `acton-ai` binary instead of downloading a release. Use it to evaluate a build that is not released yet. |
| `api_base` | none | The model endpoint, for a provider other than Anthropic, OpenAI or a local Ollama. |
| `api_key_env` | the provider's usual variable | The variable that holds the API key. |
| `max_tool_rounds` | `1000` | How many times the model may ask for tools before the run stops. It is high so that a task's time limit ends a run, and not a count. A model that only repeats itself is stopped much earlier, see below. |
| `max_tokens` | `32000`, or the model's own limit in LiteLLM's table when that is lower | The most tokens the model may write in one reply. With most providers its reasoning counts too. Lower it if a provider refuses the number. A model with a small context window needs no change: acton-ai asks for no more than the conversation leaves of the window. |
| `reasoning_effort` | the model's own | How much the model reasons before it answers, such as `low` or `high`. It is passed to acton-ai as written: a level that your release of acton-ai does not know ends the run at its start. acton-ai 0.43 knows `none`, `minimal`, `low`, `medium` and `high`, and does not send it to Anthropic's own API. |
| `reply_timeout` | `1800` | How many seconds one reply may take, from the request to its last token. |
| `context_window` | the model's size in LiteLLM's table, or 128000 for a model it does not list | How many tokens the model's context holds. Older messages and tool output are dropped to stay under it. With `api_base` nothing is set: acton-ai asks the server what the model is loaded with, which llama.cpp, LM Studio, vLLM and OpenRouter all report. A server that does not say leaves the run with 8192 tokens and a warning in its log, so set this for one. With `ollama/...` nothing is set either: acton-ai has Ollama load the model with 16,384 tokens, or fewer if that does not fit in memory. A size set here is the size Ollama loads the model with. |
| `system_prompt` | a short autonomous-agent prompt | Replaces the system prompt. |
| `workspace` | the task's working directory | The directory acton-ai's file tools are confined to. Shell commands are not confined. |
| `input_price`, `output_price` | none | What the model costs, in dollars per million tokens. With both, the run's cost is in the trajectory and Harbor reports it. Without them no cost is reported. |
| `cache_read_price`, `cache_write_price` | free | The prices of cached input tokens, beside the two above. |

Harbor's own agent version option chooses the acton-ai release. Without it,
the latest release is installed.

## What the run looks like

Inside the container the adapter runs:

```sh
acton-ai --config /installed-agent/acton-ai.toml \
    --approval auto --workspace "$PWD" \
    run-job harbor \
    --record /logs/agent/run.json \
    --trajectory /logs/agent/trajectory.json \
    < /installed-agent/instruction.txt
```

The task's instruction is uploaded as a file and read on stdin. Nothing in it
is read as shell, and it can be any length.

The command ends with acton-ai's own exit status, so Harbor records a run
that failed as failed and still scores what it left behind. A run that failed
because its provider did (exit status 5) is reported as an API error, which
Harbor retries and does not count as a score.

A run in which the model keeps making the same tool call and getting the same
result is stopped with exit status 9, well before the task's time limit.
Harbor still scores what the run left behind.

Both files are written while the run goes. A run that Harbor stops at the
task's time limit leaves them as they stood, with `meta.status` still
`running`, and Harbor still gets its token counts.

- `--approval auto`: nobody is there to ask, and the container is disposable.
- The config turns acton-ai's own process sandbox off, because the task
  container is the sandbox.
- A project's `AGENTS.md` files are added to the system prompt, as in any
  other acton-ai run.

## Requirements and limits

- Run end to end with Harbor 0.31.0 on rootless Podman's Docker-compatible
  socket, against a local model: a small task of our own and tasks of
  Terminal-Bench 2.0 and 2.1, plus a run with the provider down and one
  stopped at the time limit. Terminal-Bench 4.1, tasks of several hours,
  Docker's own daemon and hosted providers have not been tried yet.
  Please report any rough edges.
- The acton-ai release must have `run-job --trajectory`. The adapter checks
  this during setup and stops with a message if the release is too old.
- The adapter installs the static Linux build, for x86-64 or arm64, which
  starts in any image, including Alpine and old Debian and Ubuntu ones. The
  first release that has it is 0.43.0. A build you pass with `binary_path`
  has to suit the image: build it for `x86_64-unknown-linux-musl` or
  `aarch64-unknown-linux-musl` and it suits them all.
- The trajectory is ATIF 1.8. Images in messages are not part of it yet.
- Harbor's [changelog](https://docs.harborframework.com/changelog) for 0.30.0
  says ATIF v2 becomes its default on April 1, 2027. acton-ai writes 1.8
  only. Whether this adapter works unchanged after that date has not been
  checked, so plan on a v2 trajectory before then.

## Develop

```sh
cd integrations/harbor
pip install -e '.[test]'
pytest
```

The tests use a stand-in container and check a real trajectory against
Harbor's own models, so they need neither Docker nor a model.
