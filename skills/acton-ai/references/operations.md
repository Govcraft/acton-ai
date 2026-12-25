# Sessions and operations

## Find a conversation

```sh
acton-ai --config jobs.toml --json session list
acton-ai --config jobs.toml --json session show review
```

Use the same path selection as the original command. In 0.41.0 and later, `persistence.db_path` selects the database, with relative paths resolved beside the TOML. Repeat a temporary `--set persistence.db_path=review.db` on the `session` command as well. Otherwise `--config FILE` places `acton-ai.db` beside that file and automatic discovery uses the platform data directory. If a session appears missing, check `db_path` in `acton-ai --json config` before creating another one. `session show` returns a recent window in `recent_messages`.

`chat` creates its default session automatically: `cli.default_session` when set, otherwise the chat of the project it is started in, named after the directory of the Git checkout. Supply `--create` the first time you explicitly name a new session. A chat `--system` override wins over the session's stored system prompt, then `cli.default_system_prompt`. A job using `--session` appends its exchange and creates the session if necessary. Deleting a session removes its history and requires `session delete NAME --force`. Use it only for an authorized deletion.

## See what a chat remembers

A chat saves facts about the project it is started in, and later chats there are told them. Inspect them with `acton-ai --json memory list`, and every save, change and forget with `memory log`. `memory add TEXT`, `memory edit ID [TEXT]` and `memory forget ID` change what is saved. `forget ID --erase` also removes the text from the history and cannot be undone, so use it only when the user asks for it. In a chat with nobody to ask, `memory_save`, `memory_update` and `memory_forget` are refused unless `--approval auto` or `[tool_policy]` allows them. `run-job` and `eval` are told no facts without `--memory`. `chat --no-memory` or `cli.memory = false` turns memory off.

## Diagnose a runtime

`acton-ai status --json` queries an already running process with introspection enabled on Unix. Use `--socket PATH` to select the intended listener when several are active. Check admission state, in-flight work, provider health and usage.

For an authorized control change, target that same socket. `pause` stops new turns and lets current work finish. `drain --wait --timeout 60` stops admission and waits up to 60 seconds for active turns. A drained process can still be running. `resume` reopens admission. Verify the resulting state with `status`.

## Audit or run scheduled work

`acton-ai audit verify --file PATH --json` checks an existing audit trail. Exit code 3 indicates a broken chain. Keep the evidence unchanged and distinguish that outcome from an unreadable file or invocation error.

`acton-ai heartbeat` executes due entries and can invoke tools. It is an action, so use it only when the user wants the tasks run. With `--session NAME` it selects active entries for that session, including ones whose due time is later. Inspect `entries_deferred` and each `results[].status` in the JSON report. A successful process exit can still contain individual errors.
