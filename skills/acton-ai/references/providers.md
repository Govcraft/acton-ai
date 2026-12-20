# Model routing and tool access

## Choose the endpoint

Inspect the effective config with the same `--config` and `--provider` arguments you plan to run. `config` parses settings without sending a model request. It does not prove the model supports a field or that a job file exists.

Use `type = "openai-compatible"` with a base URL ending in `/v1` for a local Chat Completions server. `type = "openai"` keeps hosted OpenAI behavior even with a custom base URL. `ollama` and `openai-compatible` accept `top_k` and default to no client request cap. The hosted OpenAI and Anthropic defaults are 50 requests per minute.

```toml
default_provider = "editor"

[providers.editor]
type = "openai-compatible"
model = "local-model"
base_url = "http://127.0.0.1:8080/v1"
top_k = 20
reasoning_effort = "none"

[providers.review]
type = "anthropic"
model = "your-deployed-model"
api_key_env = "ANTHROPIC_API_KEY"
```

Use the provider's actual model identifier. Check support for sampling and reasoning options. Omitting `reasoning_effort` uses the server default. `"none"` explicitly requests no reasoning on compatible models. Anthropic ignores this specific setting. Use `api_key_env` or `api_key_file` for credentials. Avoid printing the full config, messages or request body in diagnostics.

## Change one invocation

Check for `--seed` and `--set` in the command help. For each attempt, pass a seed directly. With the starter files, the first retry can use seed 43.

```sh
attempt=1
acton-ai --config jobs.toml --set providers.local.timeout_secs=90 \
  run-job rewrite --param audience=editors --temperature 1 --seed "$((42 + attempt))" --json < draft.txt
```

For `chat` and `run-job` use `--max-tokens`, `--temperature`, `--top-k`, `--top-p`, `--frequency-penalty`, `--presence-penalty`, `--seed`, `--reasoning-effort` and repeatable `--stop-sequence TEXT`. The same fields on a job use snake case, including `stop_sequences` for the whole list. Flags win per field, then the job, then the selected provider. A seed helps reproduce a sample only on servers that honor it.

Use repeatable `--set PATH=VALUE` for other config fields. It edits the named TOML layer in memory before those precedence rules apply. A job seed still wins over `--set providers.local.seed=43`. Use `--seed 43` to override both. Values accept TOML scalars, arrays and inline tables. Quote the whole assignment in the shell to keep TOML quotes intact. Keep credentials out of command arguments.

```sh
acton-ai --config jobs.toml --set 'jobs.rewrite.tools=[]' --set 'jobs.rewrite.stop_sequences=["END"]' --json config |
  jq '.config.jobs.rewrite | {tools,stop_sequences}'
acton-ai --config jobs.toml --unset jobs.judge.system_prompt_file \
  --set 'jobs.judge.system_prompt="Check factual accuracy."' run-job judge --json < draft.txt
```

`--unset PATH` removes an existing key first. Assignments then apply in order. Use this to switch between mutually exclusive sources, or to fall back to a provider setting. Misspelled provider and job keys fail at load time. Files stay unchanged.

## Pass a model-specific option

Use an existing setting for standard fields such as `temperature` or `top_k`. For other fields, use the exact wire key and the JSON type the server documents. A named provider can set defaults for all of its requests. Jobs and invocations can overlay them. For example, to use an already loaded adapter only for rewriting, add this key under `[jobs.rewrite]` in the [starter](../assets/jobs.toml).

```toml
extra_body = { lora = [{ id = 0, scale = 1 }] }
```

To vary it once, supply plain JSON as one argument. Quote static JSON for the shell. Build dynamic values with a JSON encoder.

```sh
acton-ai --config jobs.toml run-job rewrite --param audience=editors \
  --extra-body '{"lora":[{"id":0,"scale":0.5}],"chat_template_kwargs":{"enable_thinking":false}}' < draft.txt
```

The server receives `lora` and `chat_template_kwargs` directly. `--extra-body` also works on `chat`. The CLI flag takes precedence over the job, which takes precedence over the provider. A matching key replaces the entire nested value. Typed request keys such as `messages`, `model`, `tools` and `stream` are reserved, even when an option would otherwise be omitted. Provider defaults stay with their provider. Request overrides follow the request during failover. Use only fields suitable for every potential destination.

## Restrict job tools

| Job setting | Tools available before global policy |
| --- | --- |
| `tools = []` | No executable tools. Schema answers can still use `structured_output`. |
| `tools = ["read_file", "glob"]` | Only the named tools |
| `tools = ["*"]` | All built-ins |
| Key omitted | Built-ins plus configured skill and MCP tools |

Use exact names such as `mcp__docs__search`, `list_skills` and `activate_skill`. Unknown names fail before the first model call. A global allowlist or denylist can hide a selected tool, and invocation limits and approval checks still apply. A job's tool list limits model calls to tools. Configured MCP servers can start during launch even when a job uses no tools.

`chat --skill-dir PATH` adds runtime agent skills for the model. It is independent of installing this CLI guide in a coding agent's skill directory.
