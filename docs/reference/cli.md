# Acton AI CLI

[Download a release](https://github.com/Govcraft/acton-ai/releases/latest) or run `cargo install acton-ai --locked`. Start with the [local provider and job](../../README.md#run-a-job-from-the-command-line) or [configure a provider](providers.md). Run `acton-ai config --json` to check which settings apply.

## Chat

`acton-ai chat` enables built-in tools, including the shell and file tools. Set a [tool policy](tools.md#tool-approval-policy) to restrict them. For a task that needs no tools, use a job with `tools = []`.

```bash
# Single message
acton-ai chat -m "What is Rust?"

# Pipe from stdin
echo "Explain ownership" | acton-ai chat

# Keep context across invocations in a named session
acton-ai chat --session work --create -m "Start a new project plan"
acton-ai chat --session work -m "Add a testing section"

# JSON output for scripting
acton-ai chat -m "List 3 colors" --json | jq .text

# Interactive terminal chat
acton-ai chat
```

## Jobs

In `acton-ai.toml`, give each job a system prompt and select the tools it needs. Use `{{input}}` for stdin and `--param` to supply additional values.

```toml
[jobs.summarize]
system_prompt = "You are a summarization expert. Be concise."
message_template = "Summarize:\n\n{{input}}"
tools = []

[jobs.translate]
system_prompt = "Translate to the requested language. Output ONLY the translation."
message_template = "Translate to {{lang}}: {{input}}"
tools = []

[jobs.edit-prose]
system_prompt = "Apply one recommended edit to the given file."
message_template = "{{input}}"
tools = ["read_file", "edit_file"]
```

Each job registers only the tools it names. Omit `tools` to include all
built-ins and configured skill and MCP tools. Use `tools = ["*"]` for
all built-ins or `tools = []` for none. Name skill and MCP tools explicitly,
for example `["list_skills", "mcp__docs__search"]`. Unknown names fail
before the first model request. The global tool policy still applies.

```bash
acton-ai run-job summarize < document.txt
echo "Hello" | acton-ai run-job translate --param lang=Spanish
```

## Checked job results

Use the [starter files](../../skills/acton-ai/assets) together. Edit the provider
in `jobs.toml` to use a server with tool calling, then run the judge.

```bash
acton-ai --config skills/acton-ai/assets/jobs.toml run-job judge --json < draft.txt
```

`system_prompt_file` and `output_schema` are relative to the config file
and are read for each invocation. Choose one of `system_prompt` and
`system_prompt_file`. `run-job --schema FILE` overrides `output_schema`
with a path relative to the current directory. The model receives the schema
through the `structured_output` tool even when `tools = []`. Acton checks
the answer locally, allows two validation repairs, and exits nonzero with
the last error if the answer still fails.

With `--json`, single-shot chat and jobs report `schemaVersion: 2` and a
final `stop_reason`. Check for `max_tokens` before forwarding prose. A
schema job returns `value` in place of `text` and can finish with `tool_use`.
Plain mode prints the checked JSON directly. `input_tokens`, `output_tokens`
and `reasoning_tokens` cover all rounds. The existing `tokenCount` (chat)
and `token_count` (jobs) count streamed events.

## Let the model propose an action

The job's `proposal_tools` field points to a
[JSON array of native tool definitions](../../skills/acton-ai/assets/outline-tools.json).
Acton returns one validated choice and executes no tools. Use the
`edit-outline` job in the starter files to try it.

```bash
printf '%s\n' 'Remove passage 3 because it repeats passage 1.' |
  acton-ai --config skills/acton-ai/assets/jobs.toml run-job edit-outline --json
```

Look for `"tool_call":{"name":"drop_passage","arguments":{"passage":3}}`.
The caller decides whether to apply it. Use `--tools FILE` to replace the
choices for one call. A missing call or exhausted validation repairs exits
nonzero without an answer.

## Agent skill

The [`acton-ai` skill](../../skills/acton-ai/SKILL.md) teaches a coding agent how to
choose between chat and jobs, supply provider fields, and check a response
before passing it to another step. Its [starter files](../../skills/acton-ai/assets)
pair a text rewrite with a schema-checked review.

The repository and platform archives include the whole skill. To install it
for Codex, run these commands from the repository or unpacked archive root.

```bash
mkdir -p "$HOME/.codex/skills"
cp -R skills/acton-ai "$HOME/.codex/skills/"
```

Start a new session and ask `$acton-ai` to configure a job. Other agents that
support `SKILL.md` can load the same directory. The skill uses the
`acton-ai` executable on your path.

## Manage sessions

```bash
acton-ai session list                  # List all sessions
acton-ai session show work             # Session metadata + recent messages
acton-ai session delete work --force   # Delete session and history
```

## Heartbeat

Use a timer or cron to run `acton-ai heartbeat`. Each invocation checks stored entries for due tasks and prints a JSON activity report.

```bash
# Run all due heartbeat entries
acton-ai heartbeat

# Run entries for a specific session only
acton-ai heartbeat --session main
```

## Inspect and drain a runtime

These commands talk to an existing runtime over its introspection socket.

```bash
acton-ai status                        # what a running process is doing
acton-ai status --json                 # the same, machine-readable
acton-ai pause                         # stop admitting new turns
acton-ai resume                        # admit them again
acton-ai drain                         # stop admitting, report what is left
acton-ai drain --wait --timeout 0      # and block until the last turn finishes
```

The CLI checks `--socket`, then `[introspection] socket_path`, then the default runtime directory. If it finds several sockets, specify the one to use. `drain --wait` waits for in-flight turns to finish. A timeout of zero waits indefinitely. See [runtime operations](operations.md#live-introspection) for setup.

## Global options

```
--json         Machine-readable JSON output
--config PATH  Override config file path
--set PATH=VALUE  Set a TOML key for one invocation (repeatable)
--unset PATH   Remove a configured key before applying --set (repeatable)
--provider NAME Override default LLM provider
-v / -vv / -vvv Increase verbosity
-q             Suppress stderr output
```
