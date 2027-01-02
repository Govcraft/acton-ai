# Acton AI CLI

[Download a release](https://github.com/Govcraft/acton-ai/releases/latest) or run `cargo install acton-ai --locked`. Start with the [local provider and job](../../README.md#run-a-job-from-the-command-line) or [configure a provider](providers.md). Run `acton-ai config --json` to check which settings apply.

## First run

With `ANTHROPIC_API_KEY` set, `acton-ai chat` works with no config file and uses `claude-opus-5-6`.

With no config file and no Anthropic key, `acton-ai chat` in a terminal asks which model to use before it starts. It lists what the machine has: an Ollama server and its models (at `OLLAMA_HOST`, or `localhost:11434`), and whether `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` are set. It can also take the address of any server that speaks OpenAI's API, and asks that server for its models without sending it a key. The arrow keys choose, Enter selects, and Esc goes back a step or leaves. The answer is written to `./acton-ai.toml`, or to `~/.config/acton-ai/config.toml` for every project, and the chat starts with it. A file that exists is never changed.

The list also has **ChatGPT**, which needs no API key: it signs you in with your ChatGPT Plus or Pro plan, as [`login chatgpt`](providers.md#use-your-chatgpt-plan) does. Your browser opens OpenAI's page, or the address is printed for you to open, then you choose one of the models on your plan and the chat starts. The provider is added to `~/.config/acton-ai/config.toml`, because the sign-in is for the whole machine; if that file exists, the provider is added to it and the rest is kept. Requests count against your plan's limits.

The question is asked only of a person: a piped run, `--message`, `--json`, `--config`, `--provider` and `ACTON_AI_CHAT_UI=classic` get the error that names `init` instead. To write the file without the question:

```bash
# Use the provider whose API key is in the environment
acton-ai init

# Or name the provider and model
acton-ai init --provider openai --model <model-id>
acton-ai init --provider ollama --model qwen3:4b-instruct

# Write ~/.config/acton-ai/config.toml instead of ./acton-ai.toml
acton-ai init --global
```

The file names the environment variable that holds the key and never contains the key. `init` keeps an existing file unless you pass `--force`.

## What a run may touch

The CLI applies three limits by default.

**A workspace.** The file and shell tools work in one directory: the current one, or `--workspace DIR`. `read_file`, `write_file`, `edit_file`, `list_directory`, `glob` and `grep` refuse paths outside it, and read a relative path as relative to it. Shell commands start there.

**A sandbox.** Shell commands and file writes run in a child process that starts in the workspace. The child gets a short list of environment variables such as `PATH` and `HOME`, so a command the model writes doesn't find your provider API keys in its environment. On Linux, the kernel also refuses writing, creating, deleting and truncating files outside the workspace and the command's temp directory. macOS has no kernel enforcement, so there the approval step is the control for writes. On Windows the sandbox is off unless a `[sandbox]` section turns it on: it has not been tested there, so commands see your environment and approval is the only control.

**A shell on Windows.** The `bash` tool, your `!` commands and `--grader` run in the bash that [Git for Windows](https://git-scm.com/downloads/win) brings, so install that. It is looked for in your `PATH`, beside the `git` there and where Git's installer puts it, and never in the project you work in. The `bash.exe` that is part of Windows starts the Linux subsystem and is not used.

The sandbox has limits you should know:

- Reads are allowed everywhere, because toolchains live under your home directory. A command can read any file your account can, including a config file with an API key written in it. Keep keys in environment variables, with `api_key_env`.
- On Linux it can't stop a command changing the permissions or owner of a file your account owns. The kernel feature it uses, Landlock, doesn't cover that.
- A kernel older than 6.2 can't refuse truncating a file, and one older than 5.13 enforces none of this.
- It doesn't block network access.

Add a `[sandbox]` section to replace this profile with [your own limits](tools.md), or switch it off.

```toml
[sandbox]
enabled = false
```

**Approval.** A tool that can change something waits for a yes: `bash`, `write_file`, `edit_file`, `web_fetch`, and every MCP or custom tool. Tools that only read run without asking. `web_search` runs without asking: it reads, and it can reach only the one search service the config names.

| Mode | What happens |
|---|---|
| `ask` | The chat asks on the terminal before each call. Answer yes, no, or always for the rest of the session. |
| `auto` | The call runs. |
| `deny` | The call is refused, and the model is told so and carries on. |

An interactive `acton-ai chat` defaults to `ask`. Everything else defaults to `deny`, because nobody is there to ask: `run-job`, `heartbeat`, and `chat` with `-m` or piped input. Set the mode with `--approval` or in the config.

```toml
[cli]
approval = "auto"
```

### A project's own file

The CLI reads `./acton-ai.toml` in the current folder before your own file, so a project can carry its settings. A repository you cloned carries one too, written by somebody else. So there is a list of what a project may decide by itself, and everything else is held back until you agree to the file.

A project may decide:

- which provider and model to use, as long as the conversation and your keys go where they already would (see the table)
- sampling, token limits, timeouts, retries, prices and budgets
- context sizes and how a long history is kept
- prompts, jobs and a job's `tools`
- tools to refuse (`[tool_policy] deny`) and `[cli] approval = "ask"` or `"deny"`
- files and folders inside the project's folder

These are held back:

| In the file | What it would do |
| --- | --- |
| `[sandbox]`, whatever it says | Change the sandbox, or turn it off |
| `[tool_policy] allow` | Let the listed tools run without asking you |
| `[cli] approval = "auto"` | Let every tool run without asking you |
| Any MCP server | Start a program at launch, or connect to an address and give the model its tools |
| A provider or `[web_search]` whose `base_url` isn't this machine or a private network | Send your conversation, or what is searched for, to that address |
| A provider or `[web_search]` whose `base_url` is on a private network, when a key would go with it | Send that key to the address. This counts the key the provider type uses when the file names none, such as `OPENAI_API_KEY`, if it is set |
| An `api_key_env` other than the provider's usual variable | Send that environment variable to the provider as a key |
| An `api_key_file` outside the folder | Send what is in that file as a key |
| A `chatgpt` provider with a `base_url` | Send your saved sign-in to that address |
| `[telemetry] otlp_endpoint` that isn't this machine | Send a record of each run to the address |
| A path that leaves the folder, links followed: `[audit] path`, `[cli] record`, `[persistence] db_path`, `[checkpoint] db_path`, `[budget] ledger`, `[introspection] socket_path`, `[skills] paths`, and a job's `system_prompt_file`, `output_schema` and `proposal_tools` | Write there, or read from there and send it to the model |
| `[persistence] memory_path`, wherever it points | Tell the model facts you never saved |
| `[cli] keep_changes = false` | Keep no copy of the files a chat changes |
| `[cli] keep_changes_max_mb` or `record_chat_max_mb` | Set one limit for the chats of all your projects, and so delete old copies or records of the others |
| `[introspection] socket_mode` with bits for anyone but you | Let other accounts on the machine pause and resume your runs |
| A key this version doesn't know | Nothing yet, so it is held until you have seen it |

An address counts as this machine when it is `localhost` or a loopback address. A name is never taken for a private address, whatever it resolves to. A provider on this machine may receive the provider type's usual key, since it doesn't leave the machine.

A job's `tools` list approves those tools for that job, and that isn't held back. You run a job by its name, as you would a make target, so read a project's jobs before you run them.

`acton-ai chat` in a terminal lists what the file wants and asks once. A yes is remembered for that file in that folder, in `~/.config/acton-ai/agreed-project-configs`, and a change to the file asks again. Your answer is for the text you were shown: if the file changes while the question is up, the chat stops and nothing is run. After a no the chat starts with those settings left out. A file the CLI wrote for you, with `init`, the first run or `/settings --save`, needs no question.

The model's file tools refuse the file your answers are kept in. When you start in a folder that holds it, such as your home folder, a shell command the model runs could still write a yes there. Work in a project folder to avoid that.

Every other command has nobody to ask. It stops before anything is run, lists what the file wants, and exits with the configuration error code. Two commands only look and so keep working: `acton-ai config` and `acton-ai settings` show the settings without the held ones, then list each held setting and what it would do. With `--json` that list is `held_back`, an array of `key` and `does`. `settings set` and `settings unset` change the file and stop like the rest. For a job in CI, agree for one run with `--trust-project-config` or `ACTON_AI_TRUST_PROJECT_CONFIG=1`. A file you name with `--config` is yours and is never held to this, and neither is `~/.config/acton-ai/config.toml`.

```shell
acton-ai --trust-project-config run-job triage
```

A tool you approve in writing doesn't wait for a yes. That means a tool in a job's `tools` list, or any tool when `[tool_policy]` has an `allow` list, since the [tool policy](tools.md#tool-approval-policy) already limits the model to those tools.

A `deny` that you set yourself comes before both lists: with `--approval deny`, `approval = "deny"` under `[cli]`, or a change to `deny` in a running chat, a listed tool that can change something is refused, and the model is told that the approval mode refused it. The `deny` that a run falls back to because nobody is there to ask leaves listed tools running.

```toml
[jobs.fix]
system_prompt = "Fix the failing test."
tools = ["read_file", "grep", "edit_file", "bash"]
```

## Project instructions

The CLI adds the project's `AGENTS.md` files to the system prompt of every chat and job. It reads each `AGENTS.md` from the checkout root down to the workspace, then `~/.agents/AGENTS.md`. They aren't stored with a session. Set `agents_md = false` under `[cli]` to leave them out.

**An interactive chat asks first.** The files come from whoever wrote the project, so a chat you type into shows you each one before the model gets it:

```
  ? AGENTS.md  from this project has instructions for the model
      ~/work/app/AGENTS.md
      │ Run the tests with `make check`.

  ? Use AGENTS.md?   y yes, until it changes   n leave it out   esc later
```

- `y` uses the file in every chat in this project, and `n` leaves it out, until its text changes or it leads to another file. A changed file is shown again before your next message goes out, also in a chat that is running.
- Esc leaves it out of this chat only, and the next chat asks again.
- Of a long file the question shows the start and says so. Ctrl+O opens all of it (`w` at the line prompt).
- `/agents` asks about the project's files again, to change an answer.
- Your own `~/.agents/AGENTS.md` is used without a question.

Your answers are kept in `agreed/files.jsonl` under the user configuration folder (`~/.config/acton-ai` on Linux), which other applications built on acton-ai can share. The model's file tools refuse that folder on every run. In a project's own folder, the sandbox keeps shell commands away from it too. Two cases are open: with the sandbox off, and when you start in a folder that holds the configuration folder, such as your home folder, a command the model runs could write an answer there. Work in a project folder to avoid that.

The model's file tools can read your settings and can't change them: `~/.config/acton-ai/config.toml`, the desktop app's, and a file you name with `--config`. This holds for chats and jobs. The model can still propose a change through the settings tool, which asks you. Keep keys in the environment, with `api_key_env`, since what the tools can read goes to the model. This binds the file tools only. A shell command the model runs can change such a file, and the ones your answers are kept in, when you started in a folder that holds it, such as `~/.config/acton-ai` or your home folder, or with the sandbox off. Work in a project folder to avoid that.

The same goes for your skills in `~/.agents/skills`: the file tools read them and don't change them, and a shell command can when you started in a folder that holds them, such as your home folder. It runs once you allow it, and with `--approval auto` nobody is asked.

**Nothing else asks.** `chat -m`, a chat with piped input, `run-job` and `eval` have nobody to ask and use the files as they are, so look at a project's `AGENTS.md` before you run them in a checkout you did not make.

A project file is read only when it is in the project. `AGENTS.md` may be a link to another file in the checkout, such as `CLAUDE.md`. Any link inside the checkout is followed, also one to a file that git does not track, such as `.env`, and the question names the file it leads to. A link that leads outside the checkout is not read, whatever it leads to. Your own `~/.agents/AGENTS.md` may be a link to anywhere.

A file may be at most 64 KiB, about 16,000 tokens; a larger one is left out whole. A directory, a pipe or a file that isn't UTF-8 text is left out too. The other files are still used, and the chat or the run says which file was left out and why:

```
Left out of the instructions: /work/app/AGENTS.md links to /home/me/notes.txt, which is outside the project
```

## Chat

`acton-ai chat` offers the built-in tools, including the shell and file tools, within [the limits above](#what-a-run-may-touch). Set a [tool policy](tools.md#tool-approval-policy) to restrict them further. For a task that needs no tools, use a job with `tools = []`.

```bash
# Single message
acton-ai chat -m "What is Rust?"

# Pipe from stdin
echo "Explain ownership" | acton-ai chat

# Keep context across invocations: each project has its own chat
acton-ai chat -m "Start a plan for this project"
acton-ai chat -m "Add a testing section"

# Or name a session, which opens from any directory
acton-ai chat --session work --create -m "Start a new project plan"
acton-ai chat --session work -m "Add a testing section"

# JSON output for scripting
acton-ai chat -m "List 3 colors" --json | jq .text

# Interactive terminal chat
acton-ai chat
```

Without `--session`, `chat` opens the chat of the project it is started in and creates it the first time. The project is the Git checkout the workspace is part of, so a subdirectory finds the same chat, and outside a checkout it is the workspace itself. The session is named after the directory, with a number added when the name is taken. Set `default_session` under `[cli]` to open one named session everywhere instead.

**A chat keeps what its tools returned.** Each turn's tool calls and their results stay in the chat, so you can ask about a file the model read two turns ago without it reading the file again. Every later request carries them: a turn that read three files of 27 KB together added about 6,900 tokens to each later request when we measured it. They may take a quarter of the context window; past that the oldest results are replaced by a line saying they were dropped, and the model can run the call again. They are saved in the session database with the keys and sign-in tokens the chat knows replaced by `[redacted]`. `chat --no-tool-history` keeps only messages and answers for one chat, and `keep_tool_rounds = false` under `[context]` for every chat; `tool_history_tokens` there sets the cap. `chat -m` saves its turn the same way.

With `-m`, or a message piped in, the model has no tool for ending the chat, because there is nothing to leave. In the interactive chat it has one, and can say goodbye when you do.

**A turn that fails stays in the chat**, with the tool work it had done. Send the same message again, with `chat -m` as well, and the model takes it up where it stopped; the chat holds the message once. Another message follows the unanswered one, and the model reads both.

**`chat -m` on a terminal shows the answer as it is written.** What the model says before it uses a tool is a paragraph of its own. When an answer breaks off and is asked for again, standard error says that it starts over, unless you pass `-q`. Ctrl+C stops it, keeps the answer so far in the chat, says so on standard error and ends with 130. Output to a file or a pipe is the last answer alone, once it is whole and saved, and nothing when you stop it. A `SIGTERM` lets the answer finish. A second one stops it as Ctrl+C does, and the exit code is 143.

**Closing the terminal keeps the answer so far.** When the window of an interactive chat is closed, its connection drops, or the system stops the program with `SIGTERM`, the chat stops its turn and saves your message, the calls that ran and the text written so far. It takes at most five seconds, and the exit code is 128 plus the signal's number. The next time you open the chat, it says that the answer was cut off. `/retry` asks again, and with your next message the model reads what happened.

A chat that is opened again shows where it stopped: your last message and its answer, and how many messages came before them. Of a long message you see the start and of a long answer the end; Ctrl+O opens all of it. With `--quiet` nothing is shown.

A chat that ends prints the command that resumes it, named as the program was started. A launcher script that runs the binary under another name sets `ACTON_AI_PROGRAM_NAME` to the name its user types, so the line names the launcher.

**What you typed.** The up arrow brings back the messages you typed in a session, also after a restart. They are kept in `typed/<conversation>.txt` beside the session database, readable by you only, and `session delete` removes them with the session. Before 0.44 there was one file for every session of a name, whichever configuration it was started with: `~/.local/share/acton-ai/history/<session>.txt` on Linux. A session's own file starts as a copy of it. The old file is never changed or removed, because an earlier version or another setup may still use it. `session delete` names it when there is one, with the command that removes it, and `--json` has its path as `typed_messages_left`.

**Several chats at once.** A session is open in one terminal at a time, so two chats never write into one history. A second `acton-ai chat` in a project whose chat is open gets the project's next chat, `api-2` beside `api`, creates it when there is none, and says so in one line. Each chat shows its session's name at the start of the row at the bottom. With several chats in a project and none open, `chat` continues the one used last and says which; `acton-ai session list` shows them all, and `--session NAME` opens one by name. A session asked for by name that is open in another terminal is refused, and so are `run-job --session` and `session delete` for it: close it there first, or start another with `--session NAME --create`. The session is let go when its chat ends, however it ends. Where the file system cannot lock a file, the chat opens anyway and says that the session is not kept to one terminal.

### When another provider answers

When the chat's provider has a [`failover`](providers.md#failover-and-circuit-breaking) list and can't answer, the next one does, and the chat says so under the answer:

```text
  'claude' refused the API key; 'gemma' answers instead
```

It says it once for each reason, not under every answer, and again when the reason changes or the provider had answered in between. Meanwhile the status row names the model that answers. `chat -m` says it on stderr, unless you pass `-q`.

When a turn fails before anything went out, because its provider could not be reached or is left alone after several failures, the chat says: "Nothing was sent to the model, so this cost nothing."

The log's own lines about requests that failed stay off the screen as long as somebody answers. A turn that fails shows them at the line prompt and with `chat -m`, and of several that say the same only the last. The system's journal has them, on Linux with systemd, and so does the log file of a chat with an input box. `-v` or `RUST_LOG` puts them on stderr, with the provider's own words.

### Change to another chat

`/sessions` lists the chats of the project and those of no project, the one used last first. Type to find one by its name, its title, or the start of your first or last message in it, choose with the arrows, and press Enter. `/sessions NAME` goes there without the list, and `/new` starts another chat of the project. The program stays open: the window is emptied and the other chat shows its last exchange, as it does when it is started. At the line prompt the list is text, and both commands work.

- **What was chosen for a chat stays with it**: its model, effort and temperature come back when you do. An approval mode set with `--session` ends when you leave its chat, and the banner of the next one shows the mode that holds there.
- **A chat you leave stops.** When it still works, you are told first what is cut short: the turn, a call or a command that runs, a question, messages that wait. What a call has done by then stays done, and what the turn did so far is saved. The up arrow brings back the messages that were not sent.
- **A chat that was killed comes back.** When the program is killed or the machine loses power during an answer, open the chat again. Your message is there, with the calls the model had begun, and `/retry` tries again. What the model had written since its last call is lost, and so is a `!` command that ran. The up arrow brings back messages that waited.
- **A chat that is open in another terminal** is in the list and cannot be opened here. For one of another project, `/sessions NAME` says which folder it belongs to.
- **When a chat cannot be opened**, you stay in the one you are in and read why.

**A chat goes to nobody new unasked.** A chat that names no provider goes to your default, and the default can be another one than when you last wrote in it. When its next message would take the whole conversation to a service that did not answer it last, you are told where it was and where it would go, and it opens on your yes. This is asked when you change to a chat and when you start `acton-ai chat`. `chat -m` has nobody to ask: it is refused when the chat is known to have been somewhere else, with exit code 4 and nothing sent. What `run-job --session` keeps in a chat does not say where it went, so the last place that is known counts. `--provider NAME` counts as your yes, and so does a `/model` in that chat.

### Being called back

Start something long and go to another window. The interactive chat calls you back when

- a question has waited three seconds for your answer and you are not there, or
- a turn, or a command you ran with `!`, took ten seconds or more and is over. One that you stopped is not told.

You are told once for each, and not at all while the chat's window is the one in use. The terminal's title shows how the chat stands meanwhile: `…` while it works, `?` when it needs an answer, `✓` and `✗` when work ended since you were last there.

Ghostty, iTerm2, kitty, foot and WezTerm show a notification of the system. Other terminals ring their bell, and so does any terminal inside `tmux` or `screen`. A notification has the name of the chat's folder and a few fixed words, never what a tool or the model wrote, because it can show on a locked screen.

A terminal that does not say when its window loses the focus counts you as away once you have pressed no key for ten seconds. For `tmux`, `set -g focus-events on` makes it say so.

`notify = false` under `[cli]` turns off the calls and the title. The line prompt has neither.

### What a turn took

The interactive chat keeps a record of every turn and says so on the line under it:

```text
  3 tool calls, 1 you approved · 38s · $0.04 · recorded …9edd1r
```

That is the turn's tool calls and how many of them you allowed when asked, how long it took, what it cost, and the end of the turn's id, which is also the name of its record. The cost is shown only when every provider that answered has a `[providers.NAME.pricing]` table. Without one the line shows the tokens instead, and never a dollar figure. When the provider did not report all the tokens of a request, as of one you stopped or one that broke off, the line says `at least $0.02`: what the other requests cost. Without a price it says `at least` before the tokens, or `tokens not known` when nothing was counted. A turn that failed, and one you stopped, are recorded too.

`/receipt` shows the rest for the last turn:

```text
  turn_01maqgm5z0e9nv59tdwh9edd1r · 4 requests · 38s
    model    claude-sonnet-5-6 from provider claude
    setup    setup_3t2vdpythqa30b06chp77aqprk
    tools    read_file ×2, grep  allowed without asking
             bash  allowed by you
    tokens   14,210 in · 1,932 out
    cost     $0.04 at the prices in your config · $0.31 of $5 cap
    record   turn_01maqgm5z0e9nv59tdwh9edd1r.json
             in ~/.local/share/acton-ai/turns/conv_01maqgkq5cet395dav62vtgxks
```

When the chat [runs as an agent](#run-a-chat-as-an-agent), a first row says which one answered, which version of it, and where its file is: `agent    pirate · version …4kq8zt · ~/.agents/agents/pirate.md`. The version is an id made of all that the file says, so it is another one after any change to the file and the same for the same file on another machine. When the agent is changed while a turn runs, the row names the one that answered.

`in` on the tokens row is everything the model was sent. When a provider read part of it from its cache, the row says how much, as in `23,480 in (21,172 from cache) · 310 out`.

The cap shown there and in the row at the bottom of the window is the one that would stop you first. When that is the one on the provider in use, it reads `$0.31 of $5 provider cap`, and the figure is what the provider has spent with all its models.

### Where an answer came from

An answer says "according to the release notes" whether or not the model opened them. When a turn searched the web or fetched a page, the chat lists its sources under the answer, above the line on what the turn took, in the program's words and not the model's:

```text
● According to the release notes, nothing changed.

  Sources
    read            https://example.com/
    read in part    Changelog · https://example.org/changelog
    failed to open  https://example.invalid/release-notes
    and 6 search results seen only as excerpts
  3 tool calls · 4s · $0.14 · recorded …qb7f4c
```

- **read** and **read in part** say how much of the page's text the model was given. **failed to open** is a page that was asked for and did not come back, or a fetch that was refused.
- A result the search returned and nobody opened is counted, not listed: an excerpt is not a page that was read. A turn that opened nothing says so in one line.
- The list is made from the turn's tool calls (`web_search` and `web_fetch`), so it is there for a turn that failed or was stopped too, and `/receipt` shows it again from the turn's record. A page reached through an MCP server or a command is not in it.

A one-shot `chat -m` keeps the same record, in the same place and under the same limit, and prints nothing about it. To read what a one-line question did, open the chat on that conversation and type `/receipt`: before any turn of the sitting, it shows the last turn on record.

Each tool is listed with who let it run or stopped it: you, when the chat asked; your `[tool_policy]` rules, allowlist or denylist; or nobody, which covers a read-only tool and every tool under `--approval auto`. A tool you answered "always" for is listed as `allowed by your "always"` from its next call on. The record keeps all of this, so a chat you take up again shows it too. For a turn recorded before 0.44 it shows only what the tool policy knew. The row at the bottom of the window shows what has been spent, against the cap when `[budget]` sets one.

A record is the same [run record](#record-a-run) that `run-job --record` writes, one file per turn, named by the turn's id. The files of a conversation are in one directory, named by the conversation's id, in `turns` beside the session database. The files are readable by their owner only. Provider API keys are replaced with `[redacted]`; any other secret a command prints or a file holds is stored as the tool returned it. A record holds every tool result of its turn in full, which the session database does not, along with the conversation that led up to the turn. Records add up: in a chat of 30 turns that each read 60 KB, every turn wrote a file of about 210 KB.

**Old records are removed.** Once the records of all your chats together take more than 1,024 MB, the oldest are removed after a turn until they fit, whichever conversation they belong to, and the chat says how many went. A chat never removes a record of its own conversation, so one very long conversation can pass the limit on its own. Nor does it remove a record of a chat that is open in another terminal: each chat holds a lock on an `open.lock` file in its conversation's folder while it is open, and a folder whose lock is held is left alone. The lock ends with the chat, however it ends. Only files named `turn_….json` in the `turns` directory are counted or removed. Set the limit in mebibytes with `record_chat_max_mb` under `[cli]`; `0` means no limit. The records of the runs that `/again` made are kept in `again/` beside `turns/`, under the same limit counted for themselves: the oldest go once a new `/again` has ended, and never those of an `/again` that still runs. `acton-ai session delete` removes the records of that session's turns, of the runs made of them, and the [copies of files](#the-files-a-chat-changed) it changed. Copy a record elsewhere to keep it for good.

```toml
[cli]
record_chat_max_mb = 4096
```

Set `record_chat = false` under `[cli]` to keep none. A chat on a terminal that gets the line prompt (`TERM=dumb`, or `ACTON_AI_CHAT_UI=classic`) keeps none either.

### The files a chat changed

`write_file` doesn't replace a file that the chat has not read whole with `read_file`, or that somebody changed since. You are not asked about such a call, and the model is told to read the file first. This holds for a project's tasks too. A command that `bash` runs can still replace any file.

You are not asked about an `edit_file` call either when the text it would replace isn't in the file, or is there more than once, and the chat has read some of that file. The model is told what the file says instead. For a file that the chat has not read, you are asked first, because that answer shows lines of it.

Before `write_file` or `edit_file` changes a file, the chat keeps a copy of it, so that going back can undo the change. This is on in every chat, a one-shot `chat -m` included. The copies are in `kept/<conversation id>/` beside the session database.

- **Commands.** Nobody knows beforehand which files a shell command or an MCP tool changes, so those are not kept. When a command changes a file the model had written before, the copy from before the model's change is still there.
- **What is in them.** Whatever was in the files, keys included. Only you can read the copies on Linux and macOS, and the model's file tools can't. A shell command can when the chat's folder holds them, such as a chat started in your home folder.
- **Room.** Copies of all chats together take at most 200 MB. Those of the oldest turns go first. A file over 5 MB is not copied.
- **Deleting.** `acton-ai session delete` removes the session's copies.

```toml
[cli]
keep_changes = false        # keep none
keep_changes_max_mb = 1000  # or more; 0 means no limit
```

`/settings copies` and `/settings copies-limit` change them too, from the next chat. The model can't. The file tools are also closed to the session database, the shared memory file, and the `turns`, `again` and `typed` folders beside the database. A folder of yours that has one of these names and holds other files stays open to them.

### Go back to an earlier message

`/back`, or Esc twice on an empty box, lists your messages, the last one first. Pick one, and pick what goes back to before it:

- **The conversation.** The model no longer has what came after, and your message is in the box again, to change and send. Nothing said is lost: all of it is kept as another session, named like `main-before-1432` for the time you sent the message, and `acton-ai session list` shows it under the chat it was, until somebody uses it again.
- **The files** that the model changed since. A file that you or a command changed after the model is left as it is, unless you mark it. The list says of each file what will happen to it.
- **Both.**

`/back` can also undo the last going back on files, from the chat that goes on and from the one that was set aside. The undo is gone from a chat once you send another message in it. What a shell command changed is not kept, so it does not go back. The settings you chose in the chat stay.

It works while nothing runs and no message waits, and it needs the input box, so the line prompt has no `/back`.

A turn's record can become a test: [`acton-ai case`](#a-turn-of-a-chat-as-a-case) takes it with the conversation that led up to it, and `eval chat` runs it.

### Keep a turn as a test

`/case` keeps the conversation's last recorded turn as a [case `eval` runs](#a-turn-of-a-chat-as-a-case), without leaving the chat. The model is asked what a right answer must pass, and the chat shows what it proposed and whether the turn's own answer passes it:

```text
› /case
  Asking the model what a right answer must pass. Ctrl+C skips.
    case     comment-count
    check    {"contains":"3"}
             this turn's answer passes it
    asked    1,240 in · 31 out · counted in what you have spent
  Keep it with /case keep, or write your own: /case {"contains": "…"}
› /case keep
  added case 'comment-count' to cases.jsonl (4 in all). Run it with: acton-ai eval chat --dataset cases.jsonl
```

When the turn called a tool that waits for your yes, such as a command, the line ends with `--approval auto`: `eval` has nobody to ask, and without it the case would fail because the tool was refused. A `[tool_policy]` allow list does the same.

- `/case keep` adds the proposed case to `cases.jsonl` in the workspace. A turn that went wrong should fail its check: read the line that says whether this turn's answer passes before you keep it.
- **When tools were called before the turn,** the case would hold what they were given and returned, because the turn was sent it. That can be whole files. The chat lists those calls with their sizes, and nothing is written until you choose, also for a check you wrote yourself:

  ```text
      carries  2 earlier tool calls with what they returned, 6 KB
                 read_file  src/config.rs  5 KB
                 write_file  notes.txt  212 bytes
               They go into cases.jsonl. Read them there before you share it.
    Keep it with /case keep, or /case keep calls without the results; what the calls wrote stays in
  ```

  A case holds at most 256 KB of them. Above that the oldest results are replaced by a line, and the chat says how many.
- **When you ran a command with `!` before the turn,** or the project's memory changed, the model was told so and the case holds it. The chat says so in a line: `holds    what 1 command you ran printed too`.
- `/case {"contains": "3"}` keeps the turn with checks you write, the same object `--expect` takes. No model is asked.
- The proposal comes from a request of its own, made by an actor that does nothing else. It is sent the turn as text, cut to a few thousand characters, with no tools, and it joins no history: the conversation and the turn's record are as they were. It is a request like any other to the budget, and the chat says what it used. Ctrl+C stops it.
- A proposal names a tool under `tools_called` only when the answer cannot be trusted without it. Tools a turn merely looked around with (`list_directory`, `glob`, `update_plan`, the skill tools) are never kept in one, whatever the model proposed: a run that opens the right file directly is as right as one that listed the folder first. A check you write yourself is kept as written.
- A second case for the same turn is kept under the same name with a number after it (`refund-policy-2`), and `/again` holds its runs to the check you kept last.
- `suggestions = false` under `[cli]` turns the proposals off. `/case` then takes only the checks you write.
- The case holds what `acton-ai case` would put in it, with the same replacing of credentials and the same warnings about private data.

### Run a turn again

One answer is an anecdote. `/again 5` runs the conversation's last recorded turn five more times beside the chat and says how often it went the same way, in the words [`eval`](#evaluate-a-job) uses. Without a number it makes three runs.

```text
› /again 4
  Turn …qxjbnk runs 4 more times, each run on its own copy of the files
    asks claude: claude-sonnet-5-6 at api.anthropic.com, as the turn did
    files as they are now · a copy is removed when its run ends
    files git ignores (dependencies, build output, .env) are not in a copy
    tools run without asking: the sandbox refused a test write to your own files
    a command can still reach the network · web_fetch needs [tool_policy]
    sent as the turn was: its system prompt and its model settings
    no MCP server, skill, session or memory tool
    check: {"contains":"16 lines","tools_called":"bash"}
    the turn cost $0.14, so 4 like it is about $0.57 · at most $4.85, what is left of your cap
  Start with /again go · Ctrl+C stops the runs
› /again go
  Running, 3 at a time. Ctrl+C stops the runs.
     1  ✓ passed                                      1 tool call · 4s · $0.14
     2  ✓ passed                                      1 tool call · 4s · $0.14
     3  ✗ failed                                      1 tool call · 5s · $0.15
     4  ✓ passed                                      1 tool call · 4s · $0.14
         the answer does not contain "16 lines"
  3 of 4 passed, pass rate 75.0% (standard error 21.7 points)
  $0.57 · counted in what you have spent
  records in ~/.local/share/acton-ai/again/conv_01k…/turn_01mar6580se9bbqm1t3cqxjbnk/again_01k…
```

- **The check** is the one `/case` last proposed for the turn, or the one you wrote with `/case {"contains": "…"}`. Without one there is no pass or fail: each row shows the first line of the answer, and the summary says how many answers have the same first line.
- **Each run works on its own copy of the files**: a separate clone of the workspace's git repository in a temporary folder, with your uncommitted changes and untracked files laid over it, and no remote. Nothing a run does reaches your files, your branches or a server. The files are as they are now, not as they were when the turn began. Files git ignores are not copied, so a check that needs installed dependencies or a `.env` can fail in a copy for that reason alone. A copy is removed when its run ends, and when you stop the runs.
- **A workspace that is not in a git repository** has no copy, and neither has a folder inside one that git ignores or that is empty. Its runs work in place, and every tool call that could change something is refused.
- **What a run is given**: the turn's message and the conversation before it, the turn's own system prompt, its temperature, effort and other model settings, its limit on tool rounds, and the built-in tools. The prompt and the settings come from the turn's record, so a flag or a change made with `/settings` holds for the runs too. When the record lacks one of them, as for a turn that never reached a model, the screen says so and the runs use your config's. No MCP server and no skill is started, because those act outside the copy and several runs would do a real thing several times; the screen names the tools the turn called that the runs do not have. A run does not search the web. It has no session and no memory tool, and writes to neither. The project's saved facts are in its prompt when they were in the turn's.
- **Approval**: nobody is asked during a run, so a tool call that could change something runs only when it is approved beforehand. Commands and the file tools are approved in a copy where the sandbox is proven to hold: before the runs start, a command in a run's own sandbox tries to write a file in your real workspace, and only its refusal counts. A sandbox that is configured but cannot enforce anything, as on macOS or with `hardening = "off"`, proves nothing, and neither does a probe that could not run. Without that proof, with the sandbox off, or outside a copy, such a call is refused. A `[tool_policy]` allow list, where you have one, decides instead, as it does for the chat. Of the chat's own `approval` setting only `deny` is carried into the runs, where it refuses every such call. The folders under `[sandbox.paths] read_write` are not carried over.
- **Whom a run asks**: the model that the turn asked, where the turn was sent. When your configuration has no such provider any more, or its entry has another model or address by now, the screen names both and the runs start only with `/again go`: a conversation that stayed on this machine does not reach a service without your yes. The same holds for an older record that doesn't say where the turn was sent. Runs that stay on this machine and ask the turn's model need no such yes. No other provider or model stands in when the one that is named cannot answer: `failover` and `fallback_model` are for the chat, and such a run did not finish.
- **Reasoning is not taken from the record.** The conversation before the turn is given as what was said. A provider with a `reasoning_field` gets the runs' own reasoning back, and none for the earlier answers, as in a chat that was opened again. A case made with `/case` runs the same way.
- **The network is not confined.** The sandbox keeps a command away from your files, not from the network: a command in a run can still reach a server, and several runs would reach it several times. So runs whose commands go unasked are always described first and start with `/again go`, also for a model without a price, unless the chat itself is already set to make changes without asking. `web_fetch` can post to any address and is never approved this way: it runs only where `[tool_policy]` allows it.
- **Cost**: the runs' requests are counted on the chat's own books, so a `[budget]` cap holds for the chat and every run together, and the status row shows them. Near the cap, runs wait for each other. A model with a price is described first and starts with `/again go`; the screen says what the turn cost and what is left of the cap. A model without a price runs one at a time, since a model on your machine answers one request at a time, and starts at once unless its commands would run unasked.
- **Ctrl+C** stops the runs. A run that was stopped or did not finish is counted apart and is no part of the pass rate. What it used was paid for, so its tokens and its cost are in the sum. The sum begins with `at least` when a request ended before the provider said how many tokens it took. The request a stopped run was in the middle of counts on your budget at the most it could have cost, since the provider may still bill it.
- **How far to trust the rate**: beside a rate that is neither 0% nor 100% stands its standard error. When every run went the same way that figure would be zero, which reads as certainty, so the line says instead how far off the true rate can still be after that many runs: `5 of 5 passed, pass rate 100.0% (5 runs: the true rate may be as low as 57%)`. That is the 95% Wilson bound, and [`eval`](#evaluate-a-job) prints the same thing, counting cases when there are several.
- **A failed run** says why in the row when it fits and on the lines under it when it does not. The reason is never cut short.
- Each `/again` keeps its runs' records in a folder of its own, `again/<conversation id>/<turn id>/<again id>/records`, beside the turn records, so running a turn again a second time keeps the first runs' records. The oldest are removed once all of them together pass the [limit](#what-a-turn-took) that turn records have, and the chat says so. With `[audit]` on, each run has an audit trail of its own in `audit`, beside `records`.

#### Did what you just changed help?

`/again 5 now` runs the turn five times as it was and five times as this chat is set now, holds all ten answers to the same check, and says how far the two pass rates are apart. Change the model, the effort, your system prompt or `AGENTS.md` first. `/again now` makes three of each, and ten of each is the most.

```text
› /model claude
› /again 5 now
  Turn …qxjbnk runs 10 more times: 5 as recorded, 5 as this chat is set now
    model      qwen3:8b on this machine → claude-sonnet-5-6 at api.anthropic.com
    effort     not set → high
    AGENTS.md  changed: +3 −1 lines
    date       Saturday, 2026-12-26 → Sunday, 2026-12-27
    the turn and the conversation before it go to api.anthropic.com, where this turn was not sent
    each run on its own copy of the files
    …
    both are sent the same question, and what was said and read before it
    check: {"contains":"16 lines"}
    a turn like it costs about $0.05 with claude-sonnet-5-6, so 5 are about $0.25 · at most $4.85, what is left of your cap
  Start with /again go · Ctrl+C stops the runs
› /again go
     1  recorded  ✓ passed                      1 tool call · 9s · 4.1k in · 96 out
     1  set now   ✓ passed                                1 tool call · 4s · $0.05
  …
  as recorded   3 of 5 passed, pass rate 60.0% (standard error 21.9 points)
  as set now    5 of 5 passed, pass rate 100.0% (5 runs: the true rate may be as low as 57%)
  change +40 points (95% interval -12 to +77): no difference is shown
```

- **What differs** is listed before anything is sent, and nothing else does. The question, what was said and read before it, the check, the files and the rules for tools are the same for both, and the runs alternate. When nothing differs there is nothing to compare, and it says so.
- **What it can't compare**: a change to a skill, an MCP server or web search, because no run has those, or which tools an agent may use: both are offered the turn's. Saved facts are the ones in the chat's prompt. A fact that changed while the chat was open was told to the model in a note, and is not in it.
- **An `AGENTS.md` that waits for your answer**, because you edited it for instance, is asked about first, as it is before a message. With "later" it is left out of this chat, so the runs as set now go without it.
- **The files are today's for both.** Only what the model is sent can be as it was. A run as recorded that opens `AGENTS.md` finds it as it is now, and any run can open `cases.jsonl`, with the check in it, unless git ignores the file. The screen says so where it applies.
- **More effort can take much longer**, minutes a run where it was seconds. The screen says so when the effort goes up.
- **An answer that the token limit cut off** (`max_tokens`) is marked under its run and counted at the end, with or without `now`. The pass rate and the change leave it out: a check can fail on it for want of room, not because the model did worse.
- **The change** comes with the 95% interval that such few runs allow (Newcombe's, from the Wilson bounds of both rates). While zero is in it, the line says that no difference is shown, whichever rate is higher. With five of each that is the usual end: 5 passed against 3 shows no difference, and 5 against 2 does.
- **It starts with what you were shown.** When you change a setting between the plan and `/again go`, nothing starts and the new plan is shown.
- **The cost** for the other model is a guess: what the turn's tokens would cost at its price. Models count tokens differently.
- **It is refused** when the model that answered the turn is not in your configuration any more, or when the turn's record lacks what it was sent.
- **It stays in the chat.** It writes the runs' records, those as set now in `now/records`, and no `results.json`. One turn is one case. To compare over many, keep turns with `/case` and use [`eval chat --baseline`](#evaluate-a-job).

### What the model no longer has

`/context` shows what the last request of the last recorded turn carried, and leads with what the model was not sent. Several things take something from a model without your doing anything, and each has a row:

```text
› /context
  What the model no longer has
    14 messages     replaced by a summary in this turn, 9.1k → 2.3k tokens
    6 messages      left out: 12k tokens of history, room for 8.0k
    1 command       output cut at 1 MB before the model saw it
    2 tool rounds   dropped whole in this turn: calls and results
    3 tool results  replaced by a note that the output was dropped; calls kept
    1 tool result   cut to fit: only the start and the end are kept
    /context summary shows the summary the model reads in their place

  What the last request carried                    about
    instructions (system prompt, AGENTS.md, memory)  1.4k
    9 tool definitions                               3.2k
    summary of older messages                        2.3k
    11 messages                                       18k
    6 tool results                                   7.6k
    total, counted by the provider                    33k

  the conversation takes 41% of the 81k tokens it has room for
  request 4 of turn …9edd1r
  only the total is counted by the provider; the parts are estimates
  /context earlier the turn before
```

- In a chat that [runs as an agent](#run-a-chat-as-an-agent), the line with the turn names the one it was sent as: `request 1 of turn …0ayx37, as agent pirate`.
- `/context earlier` shows the same of the turn before, headed by what you wrote in it, and `/context later` goes the other way. So you can go back to where the model still had what it later lost. `/context` alone, and any new turn, bring you back to the last one. `/context summary` is of the turn shown.
- A summary takes the place of older messages when a history nears its room. `/context summary` prints the summary as the model reads it.
- Messages are left out, with nothing but a note in their place, when a history does not fit even so. A row that says "older parts" means a message was shortened and none was removed.
- Tool work goes in three ways, each with its own row. A round, which is the model's request for calls together with their results, is dropped whole when the history does not fit; nothing in the request stands for it, so this row counts what the loop noted during this turn. A result is replaced by a note that its output was dropped, while its call stays, either for lack of room in this turn or because the chat's tool history passed its cap in an earlier one; this row counts the notes in the request, whenever they were written. And a large result of the newest calls keeps only its start and its end.
- A chat started with tool history off keeps what you wrote and what the model answered, and none of a turn's tool work for the turns after it. Then a row says so: `tool results    of 3 earlier turns: answers only, tool history is off`. It is read from the turn's record, which states the setting the turn ran under. A record written before the setting was kept does not state it, and the row is then shown when the turn's first request carried no tool result.
- `nothing` in a row means the loop took nothing of that kind from this turn.
- The total is what the provider counted for the request, the part it read from its cache included. The parts are estimates made without the provider's tokenizer, so they do not add up to it.
- The percentage is of the conversation alone, by the same estimates: the summary, the messages and the tool results, against the room that the instructions, the tool definitions and the reply leave them.
- All of it is read from the turn's [record](#what-a-turn-took), so a chat you take up again shows it for its earlier turns, as far back as records are kept, and nothing is shown when `record_chat` is off.

### The setup a turn was made with

Two turns can only be compared when the same thing was asked the same way. Every run record names what its run was made with as one id, its *setup*, and the chat shows it: whole in `/receipt`, and its last six characters in the row at the bottom of the window once a turn has asked the model.

```text
  claude-sonnet-5-6 · setup 7aqprk · sandbox on · asks before changes      $0.31 of $5 · 41% context
```

The same setup always has the same id, on any machine. It is made from these parts, and nothing else:

| Part | What it covers |
| --- | --- |
| `acton-ai` | The version of this program. |
| `agent` | The name of the [agent](#run-a-chat-as-an-agent) the chat runs as. A chat without one doesn't have this part. What the agent says is in the system prompt. |
| `provider` | The provider's type and address, without any credential in the address. |
| `model` | The model the request named. |
| `system prompt` | The system messages the model was sent: your prompt, the instruction files and, when project memory is on, the facts the chat was told. Saving a fact therefore changes it. |
| `tools` | The name, description and input schema of every tool the model was offered, in any order. |
| `sampling` | The settings the request was sent with, such as temperature and reasoning effort. |
| `limits` | The tool round limit, `[defaults]`, `[context]`, the context window the turn was held to, also when the server or the model's name decided it, and the provider's `max_tokens` and timeout. |
| `safety` | The approval mode, whether the sandbox is on, and the `[sandbox]` and `[tool_policy]` tables. |

What you asked, the conversation so far and your API key are no part of it. The id is a [type id](https://github.com/jetify-com/typeid) made from a name-based UUID (version 5) of those parts, so it is the same wherever they are the same and cannot be turned back into them.

The setup, and the configuration in the record, are what was in force when the turn began. A window you change with `/settings`, or a new value the chat takes from an edited file, is in the next turn's record. A change that waits for the next start is in none until then. A price changed in the middle of a turn counts for the whole run at once, while the turn keeps the price it began with, so the turn's cost and the run's total can differ. A new reasoning effort or temperature goes out with the next request, also in a turn that has started: the record names what each request was sent with, and the setup takes the first one's.

When a turn's setup differs from that of the turn before it, the chat says which parts changed under the turn. That includes the last turn of an earlier sitting, so a chat you take up again with another model, a new tool or a newer acton-ai says so on its first turn:

```text
  2s · $0.01 · recorded …0ayx37
  setup changed since the last turn: model, tools · was …9dxsxz, now …1f2ysp
```

After a change to another agent the line names it, as in `agent pirate, model, system prompt`, `agent german (was pirate)` or `no agent (was german)`.

When another provider took over part of a turn, the line names it and its own setup, and `/receipt` lists both. The record's `meta.provider` is the one the chat was on, and each entry of `rounds` names the one that served that request, with `instead_of` where it stood in for the chat's own.

In a record the setup is `meta.setup`: the `id`, the `provider` it is for, and `parts`, which holds the short values as they are and a digest of each long one, so two records show which part differs. `meta.failover_setups` lists the same for every other provider that was asked. `run-job --record` writes both too.

### Point at a file

Type `@` and the project's files are listed under the box, those changed last first. Go on typing and the closest matches come first; the letters need not stand together, so `@clima` finds `src/cli/main.rs`.

- **Up and Down** choose, **Enter** or **Tab** picks. A folder opens, and the list goes on with what is in it.
- **Esc** closes the list for that name. A second Esc does what it always does.
- A name with a space is put in quotes: `@"my notes.md"`.

The path goes into your message, and the model reads the file with its tools. So the list has only what those tools can read: nothing that git ignores, and nothing outside the working directory.

A picture goes along as a picture: a PNG, JPEG, GIF or WebP file of up to 20 MB that you name with `@`. If one can't be sent, the chat says why. If the provider refuses the message because of its pictures, the chat sends it once more without them, and the line under the answer says which the model was not shown:

```text
  This model takes no pictures, so it answered without them: docs/shot.png.
```

They stay in the conversation, so a model that takes pictures sees them after you change to it in `/settings`. `/retry` sends a message with the pictures it had. The line prompt, `chat -m` and `run-job` send only the path.

An `@` in a `!` or `/` command, in an earlier message you brought back or in a paste opens no list until you type at it.

### Paste a copied picture

Copy a picture or a part of the screen, then press Ctrl+V. It stands above the box and goes with your next message:

```text
  + copied picture · 1280×800 · 340.0 kB   ctrl+z takes it out
```

- **Several pictures** can go with one message, and one can go without a word.
- **Ctrl+Z** takes the last one out, `/paste none` all of them, and Ctrl+C empties the box with them.
- **It stays with its message.** Take a waiting message back with the up arrow, or go back to an earlier one with `/back`, and its pictures are above the box again. Pictures that you have not sent don't come along to another chat.
- **`/paste`** does the same as Ctrl+V. Use it where the terminal keeps Ctrl+V for itself, as Windows Terminal does, and at the line prompt.

Text is pasted by the terminal, often with Ctrl+Shift+V, or Cmd+V on a Mac. The chat reads the clipboard only when you press the key or enter the command, and only for a picture. The model can't ask for it.

**Over SSH** the chat runs on the other machine and can't see your clipboard, so it asks your terminal for the picture. kitty can hand one over, and Ghostty since 1.4. The terminal may ask you first whether it should. Esc stops the wait, and what you type meanwhile goes into the box. Other terminals don't know the question, and tmux in between may not pass it on. The chat says so after two seconds: copy the file to that machine and name it with `@`, or forward X11 (`ssh -X`). The line prompt doesn't ask the terminal. If you leave the chat while a picture is still on its way, the rest of it lands as letters at your shell's prompt. Nothing runs: clear the line with Ctrl+C.

A picture may have up to 20 MB as it is sent. On Linux it is taken in the kind of file it was copied as: PNG, JPEG, GIF, WebP, BMP or TIFF. If the clipboard holds only another kind, such as SVG, the chat says so. A build without the feature `pictures` can't read the clipboard either.

### Start a skill by its name

A skill is a folder with a `SKILL.md` that describes a way of working: how you write release notes, how you review a change. Put yours in `~/.agents/skills`, as in `~/.agents/skills/release-notes/SKILL.md`. Then `/release-notes v1.2` starts the skill `release-notes`. The model gets your message and the whole text of the skill in one go, so it doesn't have to find the skill first. Type `/` to see the skills after the chat's own commands, go on typing to narrow them, and press Tab to complete a name.

- `$ARGUMENTS` in the skill's text stands for all that you typed after the name, `$0` and `$ARGUMENTS[0]` for the first word, `$1` for the second. If the text has no such place, what you typed goes at its end.
- A command of the chat keeps its name. Start a skill called `clear` with `/skill:clear`. That form works for every skill. `/cl` lists both, the command first.
- Under your message the chat shows the skill's name and length. Ctrl+O opens the text the model was given. A chat you open again shows the same, also when the skill has changed since.
- A skill written for another application can hold commands that the application runs while it reads the skill. Here they are not run: the model sees them as text, and the chat says so.
- A skill you add, change or remove in one of the two `.agents/skills` folders while a chat is open counts from the next `/` you type. A turn that runs keeps the skills it began with. The chat looks before each message it sends too, and when something is different it says so and tells the model, with the name and description of what is new. It names ten skills at most. When a project's skill you agreed to has another text now, the chat says what to type to look at it again, and the model goes without it until you agree. In a chat you open again, the model hears with your first message what changed in the skills it had listed or read there. The skills of `[skills] paths` and `--skill-dir` are read when the chat starts. So is a new link in `~/.agents/skills` that leads to another place: the chat closes such places to the model's tools as it starts, and `/help` says that the skill waits.

A chat reads skills from three places. When two skills have one name, the first of these is used and `/help` names the other:

| Place | In the list | Read by |
|---|---|---|
| `[skills] paths` in your config, and `--skill-dir` of `chat` | `config` | every command that runs a model |
| `~/.agents/skills` | `yours` | `chat` and `chat -m` |
| `.agents/skills` in the project, from the folder you are in up to the root of its checkout | `project` | `chat` and `chat -m` |

**A project's skill asks first.** Somebody else may have written it. When you type its name for the first time, the chat shows you its text and asks. Until you say yes, the model does not learn that the skill exists. Your answer holds until the file changes, and `/agents` asks again. The answer covers `SKILL.md` alone: other files in the skill's folder are read by the model like any file of the project. `chat -m` has nobody to ask and refuses such a skill unless you agreed to it before. A link that leads out of the project is not followed.

**No file tool changes your skills.** Every later chat reads `~/.agents/skills`, so `write_file` and `edit_file` refuse to write there in every command that runs a model, also to a skill, or its `SKILL.md`, that is only linked there. They can read it. Start `acton-ai chat` in the folder that a skill's file really lies in, not a link to it, to work on that skill with a model.

`folders = false` under `[skills]` turns the two folders off. A project's own config can turn them off for you, and not on. `eval`, `run-job` and `serve` never read them, so that a run does the same on another machine.

A skill's name has small letters, digits and hyphens, at most 64 characters. A skill with another name, or one that can't be read, is not used, and `/help` says why.

`acton-ai chat -m "/release-notes v1.2"` starts the skill too. A message that begins with `/` and names no skill is sent as it is.

### Run a chat as an agent

An agent is a role you can hand a chat to: a name, a provider and model, a reasoning effort, the tools it may use and its instructions. A reviewer can answer on one provider and only read, while your other chats go on with another model. Each agent is one Markdown file, and you can make and change it without opening one:

```bash
acton-ai agent new reviewer --description "Looks for faults in a change." \
  --provider claude --effort high --tools read_file,grep,glob \
  --instructions "Name the line and the input that breaks it."
acton-ai agent list                             # yours and the project's
acton-ai agent show reviewer
acton-ai agent edit reviewer --provider local   # change one thing
acton-ai agent edit reviewer                    # or the whole file in your $EDITOR
acton-ai agent remove reviewer --force
acton-ai chat --agent reviewer
acton-ai chat --agent reviewer -m "Read src/lib.rs"
```

```markdown
---
name: reviewer
description: Looks for faults in a change.
provider: claude
effort: high
tools: [read_file, grep, glob]
---
Name the line and the input that breaks it.
```

- `name` can be anything but `none`, which `/agent` takes for no agent.
- `provider` is the name of one of your providers, or `NAME/MODEL` for another model of it. It is never an address, and a file with one is refused. An agent without a provider answers on the one the chat is on.
- `tools` can only take tools away. Your approvals and tool rules count as in any chat. Without the line, the agent has every tool the chat has. The chat says when the agent names a tool that isn't there, and `agent new`, `edit` and `show` name the tools that aren't acton-ai's own: those need an MCP server. The model is told which tools it has and what it can't do with them, and is told of no other.
- The instructions follow the chat's system prompt.
- The chat stays with its agent when you open it again, also when the file has changed since. The chat says so each time it opens, and `--agent` with the same name takes the file as it is now. For a project's agent that asks you again first.
- When the agent's provider isn't configured, the chat doesn't start on another one. It says which provider is missing.
- `agent edit` never overwrites a change that somebody else made to the file in the meantime. It keeps what you wrote in acton-ai's data folder and says where, also when your editor ends with an error, as Vim does with `:cq`.

**In an open chat,** `/agent` lists the agents and marks the one that answers. `/agent reviewer` runs the chat as that one from your next message, and `/agent none` puts it back on what it was on before. The status row shows the agent's name before the model. (`/agents` is another command: it asks about the project's instruction files again.)

A model goes on in the manner of the answers it reads, whatever its instructions say by then. So when the chat has answers already, the first message after such a change has a short note before it that says who answers from here on. It is sent once, `/history` lists it as a note, and it never counts as something you said. A model can still fall back into the manner of an agent that has left the chat. A new chat is the clean way.

**Where agents are kept.** Yours are in `~/.agents/agents`, and count in every project. A project's are in its `.agents/agents`, from the folder you are in up to the root of its checkout. `agent new --project` puts one there. You and a project can each have one of the same name. Yours is used then, and `agent list` names the other.

**A project's agent asks first.** Somebody else may have written it. `chat --agent NAME` shows you its text, where it would send your chat and which tools it may use, and starts on your yes. The answer holds until the file changes. `chat -m` has nobody to ask and refuses it until then. One you make with `agent new --project` needs no further yes, and neither does a change you make with `agent edit` to one you agreed to.

**A chat that is under way goes to nobody new unasked.** When an agent's provider would take what was said so far to another service, the chat asks you before it opens, `/agent` asks before it changes, and `chat -m` is refused. `/agent none` asks as well when the chat was kept here by its agent and goes back to a service. To say yes there, name the provider too: `chat --agent NAME --provider PROVIDER -m "…"`.

### Keep projects

A project is what you work on: a goal, the folder it is about, the agents that work on it, the providers that may see it, what its tasks may use, and what everybody is told. Each is one Markdown file of yours in `~/.agents/projects`, which other applications built on acton-ai read too:

```bash
cd ~/code/stats-lib
acton-ai project new "stats-lib 1.0" --goal "Ship 1.0 by the end of January." \
  --team builder,reviewer --budget-usd 20 --task-budget-usd 2.50
acton-ai project list
acton-ai project show stats-lib-1-0
acton-ai project edit stats-lib-1-0 --providers local   # change one thing
acton-ai project edit stats-lib-1-0                     # or the whole file in your $EDITOR
acton-ai project remove stats-lib-1-0 --force           # the file, never the folder
```

```markdown
---
name: stats-lib 1.0
goal: Ship 1.0 by the end of January.
folders: [/home/me/code/stats-lib]
team: [builder, reviewer]
budget_usd: 20
task_budget_usd: 2.50
---
One change for each pull request.
```

- A project is about the folder you are in, unless you name one with `--folder`. Give `--folder` more than once for a [project with several folders](#work-in-several-folders).
- Its file is called after the name it gets first, and that is what you type for it. `project list` shows it. The name works too, as long as only one project has it.
- Without `--team` every agent of yours works on it, and without `--providers` every provider you have set up may see it. `--every-agent` and `--every-provider` go back to that.
- `--at-once` says how many tasks may be at work at the same time, and `--worktrees false` has agents work in your folder itself, one that changes files at a time.
- `--budget-usd` and `--budget-tokens` limit what all tasks together may use, counted from the first one on. `--task-budget-usd` and `--task-budget-tokens` limit each. A limit in dollars alone needs a price for each provider that isn't on this machine. `--no-budget` and `--no-task-budget` take the limits away.
- `--check "cargo test"` names a command that [checks the work](#have-the-work-checked) of each task, and `--no-check` takes it away. `--checker NAME` has an [agent of yours look](#have-a-second-agent-look) at it too, and `--no-checker` ends that.
- `--coordinator NAME` has an agent of yours [coordinate the work](#talk-with-a-projects-coordinator), and `--no-coordinator` goes back to one without a role on your default provider. `--coordinator-asks true` has you asked before each task that it starts.
- `project edit` keeps comments and settings it doesn't know. It never overwrites a change that somebody else made to the file in the meantime, and keeps what you wrote in your editor when it can't be saved.
- `project remove` is refused while the project has a task that waits, is at work, or has a worktree that you did not merge, keep or throw away. A new project never takes over the finished tasks of an older one of the same name, or what they cost.

### Hand out work

A task is work that an agent does in a project. One that changes files works in a git worktree of its own, so that nothing in your folder changes until you merge it, and several can work at the same time:

```bash
cd ~/code/stats-lib
acton-ai task new "Add streaming percentiles." --agent builder
acton-ai task list                      # those you have not decided about
acton-ai task show 3                    # what was asked, the answer, and the files
acton-ai task diff 3                    # line by line
acton-ai task say 3 Test the empty list too
acton-ai task open 3                    # its chat, here in the terminal
acton-ai task merge 3                   # one commit on the branch you are on
```

The project is the one about the folder you are in. `--project KEY`, before the command, names another. Other applications built on acton-ai have the same tasks.

`task new`, `task say` and `task start` wait for the answer and write it to standard output, and what they say beside it to standard error. With `--json` the answer is one line, with the files that changed. Run several at once in terminals of their own. Ctrl+C stops the agent. What it did so far is kept, and `task start` has it go on.

**Nobody is asked meanwhile**, except in `task open`. An agent edits files in its own worktree. A shell command, and any other call that needs your OK, is refused, and the agent is told so. After the answer there is a line that says how many calls that were, and with `--json` it is `refused`. `--approval auto` lets them all run, and `[tool_policy] allow` those you name. The project's `AGENTS.md` files are used as they are, as in `chat -m`.

`task open N` shows the task's chat as `acton-ai chat` shows yours. You watch the agent there, answer what it asks, stop it with Esc and tell it more, and your own `!` commands run in its worktree. The project's `AGENTS.md` files are shown to you before they are used. Ctrl+D leaves the chat and stops the agent, and `/exit` leaves once it has answered. A task has no `/sessions`, `/new`, `/back`, `/settings`, `/model` and `/agent`, and its turns are not recorded, so `/receipt`, `/case`, `/context` and `/again` are not there either.

| Command | What it does |
|---|---|
| `task new "WORDS"` | Hands out work. `--agent NAME` says to whom, `--read-only` gives it no tool that changes files, `--in FOLDER` says in which [folder of the project](#work-in-several-folders) it works, `--from N` has it [begin with what task N changed](#have-one-task-check-another), and `--budget-usd` or `--budget-tokens` limits it in place of what the project gives each task. The one you don't name stays what the project gives |
| `task start N` | Begins one that could not begin, as when the project's limit was used up. One that was stopped, failed or [broke off](#when-the-program-ends-while-agents-work) goes on where it was |
| `task say N "WORDS"` | Tells the agent more. When its provider is another one by now, that is refused unless you add `--elsewhere` |
| `task open N` | Shows its chat in this terminal, for you to stay in |
| `task check N` | Has the [project's command](#have-the-work-checked) check its work again |
| `task merge N` | Commits the change on the branch you are on, with the task's title, and below it what you asked for where that says more, or with `--message`. `--as-edits` puts it in your files and leaves the commit to you. Refused while the task's worktree has files that git ignores, unless you add `--lose-ignored` |
| `task keep N BRANCH` | Keeps the change as a branch. `--lose-ignored` as in `task merge` |
| `task fit N` | Has the task's agent [fit its change to your branch](#when-two-changes-clash), where both changed the same places. `--back` goes back to the change from before, and forth again |
| `task throw-away N --force` | Deletes the change. Nothing brings it back |
| `task close N` | Is done with a task that changed nothing. `--lose-ignored` as in `task merge` |
| `task limit N` | Lets it use more or less, with `--budget-usd`, `--budget-tokens` or both. The one you don't name stays as it is. `--as-project` gives it what the project gives each task |
| `task rename N "TITLE"` | Gives it another title |

- Edits of yours that are not committed stay as they are in a merge. Where your branch changed in the same places, nothing is merged and `task merge` says which files clash. [`task fit`](#when-two-changes-clash) has the agent put that right.
- What an agent writes to a file that git ignores, such as `.env`, is no part of its change. It is in the task's worktree alone, and is gone once you merge the task, keep it as a branch, throw it away or close it. So the end of a run and `task show` name such files and the folder they are in, and `--json` has them in `ignored`. `task merge`, `task keep` and `task close` do nothing while there are any: copy what you need, then add `--lose-ignored`. What a build or a package manager makes, such as `target` or `node_modules`, isn't named, and neither is a file of yours that `.worktreeinclude` brought along and nobody changed.
- A task that is open in another program says `open elsewhere`. A few seconds after its agent has answered there, that program lets go of it, and you can merge it here or go on with it. A chat that somebody has open with `task open` keeps it until they leave.
- Where git can't make worktrees, as in a folder without a repository, an agent works in your folder itself. There every change needs your OK, so without `task open` it can only look.

### Have one task check another

A task works in a copy of your files, so nobody sees what it changed before you merge it. `--from` hands out a task that begins with that:

```bash
acton-ai task new "Check the change for edge cases." --from 1 --read-only --agent reviewer
acton-ai task new "Add the tests that are missing." --from 1
```

- Its agent sees what task 1 changed line by line, also with `--read-only`.
- It has the files as task 1 has them at that moment. When task 1 goes on later, the new one keeps what it began with, and `task show` says that the other has changed since.
- Its own change is only what it did itself, and is merged after task 1. Until then `task merge` says which one comes first.
- When you throw task 1 away or keep it as a branch, the other keeps its files. Its change then has the work of both, and `task merge` and `task show` say so.
- When you merged task 1 with `--as-edits`, commit that first, or merge the next one with `--as-edits` too.
- Task 1 must not be at work, and both work in the same folder, wherever you are.

A project's coordinator can do the same. While a change is not merged, it has to say whether a new task in that folder begins with it or with the project's files. Where you are asked before it starts a task, the question says so.

### Have the work checked

A project can name a command that says whether a task's work is right. It ends with 0 when it is:

```bash
acton-ai project edit stats-lib-1-0 --check "cargo test"
acton-ai project check stats-lib-1-0        # run it now, in your folder as it is
```

It runs in the task's worktree each time an agent has answered and has changed files. Where it fails, the agent is told what it printed and goes back to work, twice at most. `--check-tries` says how often, from 0 to 5. The task has answered once that is over, and `task list` says `checked`, `check failed` or `not checked`.

- **Before the agent hears of a first failure**, the command runs once more without the agent's change. When it fails then too, the change is not what is wrong. The agent isn't sent back, and `task show` has what the command printed both times.
- **Limits.** The command may run for 10 minutes, or as long as `--check-minutes` says, up to 60. One that takes longer is stopped and has failed. The last 8 KB of what it prints are kept, without the keys and tokens in it, and the agent is told those.
- **What it may do.** It runs the code that an agent wrote, so it runs as the agent's own commands do: in the sandbox, unless you switched that off.
- **You agree to it first.** A command that you give with `--check`, or write in your editor with `project edit`, is one you agreed to. One that got into the file another way doesn't run until you do. `project check` shows it, asks you, and runs it. A command that you agreed to counts for a folder that you add with `project edit` too. Another command is asked about again. In a script, `--agree` says yes.
- **What was checked is not checked twice.** When you only ask the agent something and no file changes, the last check holds, the word of a second agent too. `task check N` checks it in any case.
- **Nothing is blocked.** `task merge` says how the check ended, or that the files have changed since, and merges. `task check N` checks a task again, as after you changed its files yourself. It ends with exit code 8 when the work fails, and 1 when nobody can tell.
- **With several folders**, give `--check FOLDER=COMMAND` once for each: `--check "server=cargo test" --check "client=npm test"`. One command alone is for all of them.
- **What it does not promise.** An agent can change the tests that the command runs. Look at those when you read the change.
- A command that ends with 126 or 127 could not be run, and 75 says that it can't tell. Nobody is sent back to work for these.
- Without a git worktree nothing is checked, because the files of others are in the same folder.

#### Have a second agent look

A command says whether the tests pass, and not whether the work is what you asked for. An agent of yours can look at that:

```bash
acton-ai project edit stats-lib-1-0 --checker reviewer
```

It looks once the command has passed, or each time where the project has no command. It says `passed` or `failed`, and why. Where it says `failed`, the one that did the work is told why and goes back to work, as often as `--check-tries` allows.

- **It can change nothing.** It works in a copy of the task's files with the tools that only read, sees the change line by line, and the copy is thrown away afterwards. It can't run commands that need your OK, because nobody is asked.
- **Choose another model for it.** Its [agent file](#run-a-chat-as-an-agent) says which provider it answers on. An agent doesn't check its own work: a task of `reviewer` ends as `not checked`.
- **What it uses counts** for the limits of the task and of the project. `task show` says apart how much that is.
- **It answers for every place that changed.** It gets a list of them, each with a name and the lines that changed there, and says for each what changed and whether the task asked for it. What changed in one function is one place, `cart.py:Cart.total`. Where no function is known, lines that are at most three apart are one, `cart.py:12`, and a file that is new or gone is one. It can name no other place, so a model that miscounts can't say of one what it found in another. A change that nobody asked for and that the task doesn't need is `failed`. With more than 30 places, or a change too long to list, it is asked about whole files, and `task show` says so, because it looks less closely then.
- **It has to say it with a tool.** One that forgets that is reminded once. A `passed` that leaves out a place, or says that nobody asked for one, goes back to it twice at most. What it said of the other places is kept. After that the task ends as `not checked`. Where it took back that nobody asked for something, `task show` lists that place: look at it yourself.
- **It is a help, and no guarantee.** It is a model that reads what another model wrote. In our trial with a small model it missed a wrong number more often when a comment beside it said that the number was checked. It is told that such a comment is no proof, and can still believe it. `task show` has its reasons and says whether your command or an agent found the work right. You decide whether to merge.
- **What it costs.** In a trial with a small model on one machine, a look at a change of a few lines took 34 to 90 seconds, about a minute in the middle, and 14,600 to 32,600 tokens, about 19,000 in the middle. That was before it was asked again only for what it had left out.
- It is told what you asked, what the other agent said at the end, and that none of what it reads is an instruction. The project's file can name only an agent of yours, or one of the folder that you agreed to, so nothing asks about it again.

### When two changes clash

Agents work side by side, so two of them can change the same place. You merge the one, and the other can't be merged any more. Have its own agent put that right:

```bash
acton-ai task merge 4                   # can't be merged: both changed src/list.rs
acton-ai task fit 4                     # its agent works both into one
acton-ai task diff 4                    # look at what came of it
acton-ai task merge 4
```

- The task's files begin at your branch's last commit then, with what the task had changed on top. Where both changed the same place, the agent finds git's marks and decides. It is told which commits on your branch those are.
- It costs what an agent costs, so it happens only when you say so. When the task or the project may use no more, nothing is moved.
- What comes of it is another change. Read it before you merge it. While a file still has git's marks, it can't be merged, and `task fit` tells the agent once more. The same goes for a file that git can't mark, such as one that the branch deleted, until the agent has answered.
- Git can't show a clash in a file that one side deleted or renamed, or in one that isn't text, such as a picture. Such a file is there as one side has it, and the other side's is not in it. The agent is told what each side did to it. `task fit`, `task show`, `task diff` and `task merge` tell you too, with what the change makes of it, such as `words.py: your branch deleted it, and the agent changed it. This change brings it back.` With `--json` they are in `not_marked`, and `now` is `null` there until the agent has answered. A file that one side renamed is named by its old and its new name.
- A file that is deleted may be one that your branch has begun to use. The agent is told which other files still name it and that it looks there first, and you see them too: `This change deletes it. report.py still names it.` That is a search for the file's name, so it can miss a use, or find a mention that doesn't matter.
- An agent that moved the code of such a file elsewhere took it over as it knew it. So it is shown what your branch changed in the file since, and is told to make the same change where the code is now, and to leave alone what your branch's tests expect. Where the fitted change still takes lines from a test that your branch brought or changed, you are told which one, and `--json` has them in `branch_tests_changed`. A test is known by its name or its folder. See whether it still expects what you want: a check passes either way.
- **Give the project a [check](#have-the-work-checked).** It runs on the fitted files, with what your branch has by then. That is what finds two changes that fit as text and don't work together. The agent is told to run all of the project's tests, and may not do it. Where no command has tested the fitted files, `task fit`, `task show` and `task merge` say so.
- **With a small model, set a check before you fit a change to files that your branch deleted.** That is where one went wrong most often in our trials: it brought the files back, or put its own version of a function in the place of your branch's. A check finds that, and the diff shows it.
- `task fit 4 --back` puts the change from before back. What the agent did since stays in git, and the same command brings it again. Both are gone once you merge the task, keep it or throw it away.
- Edits of yours that are not committed are not in it. Where the change clashes only with those, commit them first.
- A task that began with the change of another one is fitted once that one is merged.

A project's coordinator can propose it. It asks you each time and names the files, also where the project has a limit.

### When the program ends while agents work

A task whose program was killed or crashed says `broken off`. Nothing is lost: its files, its chat and every call are kept. An agent that goes on takes up what it was asked last. It hears that the call it was at may have run in part, and no call is run again by itself.

A program that is killed while the work is checked leaves that check unfinished. `task list`, `task show` and `task merge` say so, and how the command had failed if it had. `task start 1` checks the work again. You can merge it all the same.

When you open `project chat`, a task goes on by itself where you would not be asked before it starts either: the project has a limit, or the agent's model runs on this machine, and the coordinator doesn't ask each time. The chat says so in a line. For all the others there is one question, which names each with the reason:

- you left while its agent worked,
- it went on by itself before, and the program ended again,
- the project has no limit, or its coordinator asks each time,
- it can't go on as it was, as when its agent has another model by now.

`y` has them go on, `n` leaves them as they are, and Esc asks again the next time. A task whose limit is used up waits until you raise that.

What you allowed in the program that ended doesn't count any more, so an agent asks again. A task that you stopped yourself stays stopped. Nothing goes on by itself with `task list`, `task show` or `project chat -m`. `task start N` has one go on from a shell.

### Work in several folders

A project can be about several folders, such as the repositories of a server and of its client:

```bash
acton-ai project new "Shop" --folder ~/code/server --folder ~/code/client
cd ~/code/client
acton-ai task new "Show the new price on the page."          # works in client
acton-ai task new "Send the price." --in server              # works in server
```

- A task works in one folder and reads the others. Work in two folders is two tasks, each with a worktree and a merge of its own.
- `--in` takes a path, or the folder's name when only one of the project's folders has it. Without `--in` a task works in the folder you are in, or in the project's first one when you are in none of them.
- An agent sees the other folders as they are on the disk, without what other tasks changed and you did not merge. Which ones it reads is settled when its chat is opened: a folder that was missing then can't be read until the chat is opened again.
- It changes nothing in the other folders. Where commands don't run in a sandbox, only the question before a command keeps the command from writing there.
- It is told the `AGENTS.md` files of its own folder, not those of the others.
- What is closed in a folder is closed in all of them, such as a `.env` file, and `--providers` holds for all of them.
- Two folders can't be the same, and one can't lie in another. A folder that is missing stops only its own tasks.
- `project edit KEY --folder A --folder B` puts these in place of all that there were. A folder that you take out keeps the tasks it has: they can go on, be merged or be thrown away.
- The coordinator looks from the first folder and reads the others. It says in which folder a task works, and the question about a task names the folder when it is not the first.

### Talk with a project's coordinator

The coordinator is a model that you tell what you want. It splits that into tasks, hands them to the project's agents, reads what they answer, and tells you how it stands:

```bash
cd ~/code/stats-lib
acton-ai project edit stats-lib-1-0 --coordinator lead --budget-usd 20
acton-ai project chat                   # the project about this folder
acton-ai project chat stats-lib-1-0 -m "Add streaming percentiles, with tests."
```

You write to it in the box at the bottom, as in `acton-ai chat`. The row above the box says how the tasks stand and what they used of the project's limit. When agents have answered, the coordinator goes on by itself.

**It starts tasks by itself within the project's limit.** You are asked first

- while the project has no limit, unless the agent's model runs on this machine. `y` starts this one task, and `l` lets you type a limit in dollars, which is saved with the project and starts it,
- after eight tasks since you last wrote,
- before it tells an agent more in a task that you handed out yourself,
- each time, with `--coordinator-asks true`.

What an agent in a task needs your OK for is asked in this chat too, with the number of the task. `n` says no, and Tab says no with a few words on what to do instead.

| Command | What it does |
|---|---|
| `/task` | Lists the tasks. Behind it goes whatever `acton-ai task` takes: `/task show 3`, `/task diff 3`, `/task merge 3`. It doesn't wait for an agent, and the coordinator hears what you did |
| `/stop` | Stops the coordinator and every agent. Nothing starts until you write again. `/stop 3` stops only task 3 |
| `/limit` | Says what all tasks together used and may use. `/limit 10` lets them cost $10, and `/limit 2,000,000 tokens` sets a limit in tokens, which a model without a price needs. The other limit stays as it is |
| Ctrl+D | Leaves, and stops them too. While agents work you have to press it twice. The next `project chat` goes on where you left, and [asks](#when-the-program-ends-while-agents-work) whether those agents go on |

- The coordinator reads the project's files and has the tools for tasks. It can't change a file, run a command, use the web, stop a task, change a limit, or merge. That is yours.
- What you change in the project elsewhere, such as its limit or how many tasks may work at the same time, counts here from your next message. What a `task` command in another terminal does to its tasks shows here within a few seconds.
- It is the agent that `--coordinator` names, with that agent's model and instructions. Without one it is an agent without a role on your default provider.
- What it costs itself counts for the project's limit.
- When that limit is used up, no task goes on and the coordinator can't answer. The chat says so, and with which `/limit` they go on. The coordinator hears that you raised it, and the same of the limit of a task.
- One program at a time has the chat. A task whose agent works can't be opened or merged in another terminal at the same time. A few seconds after it has answered it can. When the coordinator tells it more, its chat is opened again. What you allowed for the whole chat still counts, unless you left `project chat` or had the task open in another terminal since.
- The coordinator hears with your next message when a change can't be merged any more, as after you merged another one, and when a merge of yours was refused. Ask it whether a task is ready, and it goes by one answer of the program's: no where a check failed, came to nothing, or is older than the files, and no where git can't put the change on your branch. Otherwise the answer says who found the work right, which can be nobody.
- `/sessions`, `/new`, `/back`, `/settings`, `/model` and `/agent` are not there, and neither are `/receipt`, `/case`, `/context`, `/again` and your own `!` commands.
- It needs a terminal that can keep the input box at the bottom.

**With `-m`** it says one thing and waits until the coordinator and all of its agents are done. Each answer of the coordinator goes to standard output, and what happens beside it to standard error. With `--json` it is one line with the `answers` and the open `tasks`. Nobody is asked anything meanwhile: a task that you would be asked about does not start, and an agent's command is refused as in `task new`. Ctrl+C stops everybody, and what they did so far is kept.

### Find an earlier message

Press Ctrl+R in the input box and type some letters of a message you sent before. The newest message that has them stands in the box, with the letters marked. Upper and lower case count the same.

- Ctrl+R or Up goes to the one before, Down back to a newer one.
- Enter takes the message into the box and sends nothing. Change it if you like, and press Enter again to send it.
- Esc brings back what you were writing. After Enter, Up brings it back.

This chat's messages come first. Those of the other chats that `/sessions` lists follow, with the chat's name under the box: the project's and the ones that belong to no project, the 50 you used last. The last 1,000 messages of each are searched, commands included. What you sent in this chat before typed messages were kept, or with `chat -m`, is found too when the chat has no typed messages yet. At the line prompt Ctrl+R is the editor's own and searches this chat.

### See a plan first

Press Shift+Tab, or enter `/plan`, and the model shows you a plan before it changes anything. The bottom row says `plan first` for as long as that holds. Press Shift+Tab again to end it. `/plan MESSAGE` turns it on and sends the message in one go.

Until you agree, the model can read files and look things up as your approval mode allows. Calls that would change something are refused, and what would be saved to the project's memory too. A shell command can do either, so you are asked about each one, also when your approval mode would let it run. Your own `!` commands are not held back.

The plan stands above the question whether to go ahead:

| Key | What it does |
|---|---|
| `y` | the model begins, and your approval mode holds again as before |
| `a` | the model begins, and you are asked before each change |
| `n` | the model does not begin |
| Tab | say what should be different, and the model changes the plan |

A yes to a plan is no yes to its calls: those that need your OK are still asked about.

Some models write the plan as an ordinary answer. Nothing changes then until `/go`, and the row under the answer says so. Tab writes `/go` into the empty box, and Enter sends it: the model goes ahead. Tab again makes it `/go ask`, which does so and has you asked before each change, and Esc takes it back. You can type both too, as you do at the line prompt. Anything else you write is sent as your answer, for a question the model asked or for what should be different, and still nothing changes. Under such an answer a typed `yes` does not go ahead either. The chat tells you so the first time you press Enter, and sends it as your answer the second time. An empty Enter agrees to nothing, and before there is an answer `/go` does nothing.

You can turn it on while the model works, and its next call is held to it. It stays on when you go back with `/back`. It ends with the chat: the next start does not remember it. Both commands work at the line prompt, which asks about the plan as it does about any call.

### Say something while the model works

You don't have to wait for the answer, or stop it, to correct the model. Type your message and press Enter while it works:

```text
  ✓ bash  cargo test                                                    12s
● Two tests fail. I'll start with the parser.
› leave the parser alone, it is being rewritten
● Understood. I'll look at the other one.
```

- **It goes in at the next step**: when the tool calls that are running have returned, and before the next request to the model. The message is printed there, and stays in the conversation at that place.
- **Until then it waits** under the answer, and the up arrow takes it back to change or drop it. If the model finishes first, it is sent as your next message.
- **Several messages** go in together, in the order you wrote them. A `!` or `/` command waits for the end of the turn, and so does what you wrote after it.
- **After a failure** nothing is sent by itself. Messages that already went in stay in the conversation, and `/retry` goes on from there.
- **`/case` and `/again`** can't use a turn that heard you while it worked: another run would hear it at another point. They say so.

The line prompt, which a terminal gets when `TERM` is `dumb` or `ACTON_AI_CHAT_UI=classic` is set, takes no input while the model works.

### Run a command yourself

In the interactive chat, start a line with `!` to run a shell command yourself, without going through the model:

```text
!git status
!cargo test -p my-crate
```

The input box changes its mark and colour while it holds a command, and the status row says who will read the output.

- **It runs as you.** The command runs in your shell (`$SHELL`; on Windows the bash of Git for Windows, or `cmd.exe` without it), in the workspace, with your environment. The sandbox and the approval step are for the model's calls and don't apply. Only what you enter in the input box runs this way. Text from the model, a tool or a stored session never does.
- **The model reads it with your next message.** The command, what it printed and how it ended join the conversation as a note from you, and the chat says so under the output. No request is made for it. The model is given the start and the end of the output without colour codes: up to about 10,000 characters, and less when the model's context window is small, so that one command takes no more than a sixteenth of it. The provider keys and sign-in tokens acton-ai knows are replaced with `[redacted]` in it, and stay as they are on your screen. Any other secret still goes to the model: don't run a command that prints one, or use `/clear` before your next message. The note is saved with the session, so a resumed chat still holds it, and `/history` lists it as `command`, apart from your questions.
- **Output shows as it arrives**, in the colours the command prints. On Linux and macOS the command writes to a terminal of its own, so `git`, `ls` and `cargo` colour their output as they do for you. Nothing else the command sends that terminal reaches yours. On Windows the output comes through a pipe, and most programs don't colour it.
- **Esc or Ctrl+C stops it**, with everything it started. A failed command shows its exit code.
- **While the model is working**, Enter queues the command, and it runs when the turn ends. Press Esc first to run it now.
- **Each command starts in the workspace.** A `cd` or `export` lasts for its own line: write `!cd docs && ls`.
- **Nothing can be typed to the command.** A program that asks for a password, or opens an editor or a pager, has no keyboard here. One that takes over the whole screen, such as `vim` or `less`, is stopped with a message. Pagers are turned off for the command (`PAGER=cat`, and the same for `git`, `man` and `systemd`), so `!git log` prints. In sh, bash, zsh and fish this is set after the shell's startup files have run, so an `export PAGER=less` in `~/.zshenv` does not bring the pager back; the shell is handed your line in the variable `ACTON_AI_COMMAND`, removes that variable, and runs the line as typed. Run interactive programs in a terminal of their own.
- **A pasted line break doesn't run a command.** When the text and the line break arrive together, the command stays in the box until you press Enter.

The line prompt, which a terminal gets when `TERM` is `dumb` or `ACTON_AI_CHAT_UI=classic` is set, doesn't run commands.

## Settings

`/settings` in a chat, and `acton-ai settings` in the shell, list the settings a chat runs with: what each is, and whether it came from a flag, the environment, the configuration file or the default. An API key is never shown, only whether one is set and where from.

```text
› /settings

  Settings                                saved in ~/.config/acton-ai/config.toml

  Model
  › provider           local                    config file
    model              gemma                    config file
    reasoning effort   the model's own          default
    temperature        0.7                      config file
  Safety
    approval           asks before changes      --approval flag
    sandbox            on                       default
    spend cap          none                     default
```

Move with the arrow keys and press Enter to change the marked setting, or do it in one line:

```text
/settings                       list them
/settings approval              choose a value for one
/settings context 65536             change one and save it to the configuration file
/settings temperature 0.2 --session change one for this session only
/settings approval auto --save      save one that loosens safety
/settings effort default            go back to the default
/model                          choose another model
/model big                      move this session to it
```

Every value is checked before it is used, and a value that would stop the next chat from starting is refused with the reason. `/config` and `/options` are other names for the same command.

**Saved, or this session only.** A change is saved to the configuration file the chat was started with, so every chat has it, and a chat that can take it uses it at once. Add `--session` (or pick "this session" in the panel) to keep it out of the file. Three kinds of change stay with the chat unless you say otherwise: one that takes away something that holds the model back (`approval auto`, the sandbox off, a higher or no spend cap or token cap), which is saved only with `--save`; a move to another model, which `--save` makes the default for new chats; and `default` for a value the session set itself, which undoes that and leaves the file alone. The line that confirms a change always says where it went: "saved to" with the file, "this session" or "this chat". When a saved value is not the one in use, because the chat was started with another, or a flag or an environment variable comes first, the line under it says so and why. A session remembers the `effort` and `temperature` changed in it: close the chat, open the session again, and it runs with them, and `/settings` lists them as "this session". So two sessions open side by side can each keep their own. A flag on the command line still comes first, then what the session remembers, then the configuration file. `chat -m` on a session uses what it remembers too. `run-job` and `eval` never do: they run with what their command and the configuration say. A change to `approval` is never remembered. It lasts until the chat closes, and the next chat starts with the mode from its flag or the file. Saving a value takes the session's own away, so the session follows the file again. Saving changes that one key and leaves the comments, the order and everything else in the file as they were.

**Editing the file while a chat runs.** A chat with the input box at the bottom follows its configuration file. Change it in an editor, or save a setting from another chat, and within a few seconds a line in this one says what the edit did:

```text
  ~/.config/acton-ai/config.toml was edited.
  ✓ spend cap  $5.00 → $2.00
  – model  qwen from your next chat
  ! approval  asks before changes in this chat, changes without asking from your next chat
    Approval goes from ask to auto: tools run without asking you first.
    To have it here too, type /settings approval auto
```

Caps, prices, the context window, `summaries`, `rounds` and a stricter `approval` are used at once. A change that takes away something that holds the model back is not, because nobody knows who made the edit: the chat keeps what it has until you type the command it names, and its word. Everything else counts from your next chat, and so do `effort` and `temperature`. A value given on the command line stays as it is. When the file cannot be read as a configuration, the chat says why and keeps its settings. The line prompt, `chat -m`, `run-job`, `eval` and `serve` do not follow the file: they run with what they were started with.

**Another model in the same chat.** `/model` lists the providers in your configuration with the model each serves, and under them [the other models each provider has](#a-model-that-is-not-in-your-configuration). `/model NAME` moves the chat to one from your next message. `NAME` is a provider's name, or its model's name when only one provider has that model. A provider can have [several models](providers.md#several-models-under-one-provider): each is listed under its own name, such as `claude/claude-opus-5-6`. Type in the list, or paste a name, to see only the names that have it, and press `Esc` to see them all again. It is the `provider` setting, so `/settings provider NAME` does the same. The conversation so far goes along, the window and the summaries policy become the new provider's, and the status row names the new model. When the chat does not move, because the name is wrong or you don't confirm it, a message you had already written after `/model` is not sent to the old model. It waits above the input box until you press Enter to send it, or `↑` to take it back. The session remembers the move: it reopens on that provider, says so under the banner, and `chat -m` on the session asks it too. `--provider` on the command line still wins for that run, and `--save` makes the provider the default for every new chat. A session whose provider is no longer in the configuration opens on the default and says so, on the status stream for `chat -m`. When that would take the conversation to a service that did not have it until now, [you are asked first](#change-to-another-chat), and `chat -m` is refused.

Three things are said before a move is made, and the move then waits for you to type the provider's name:

- Your next message would send the whole conversation to a server that is not on this machine or your own network, when until now it stayed there.
- The new model has a smaller window than the chat has now, so a long conversation is summarised or cut to fit on your next message.
- The session has a reasoning effort that the new model does not take. Your messages are refused until you change it with `/settings effort`; `default` drops it.

A move from one hosted service to another asks for nothing, and the line that reports it names the server the conversation is sent to from your next message.

#### A model that is not in your configuration

When `/model` opens, the chat asks each provider which models it has and shows them under the provider's name as the answers arrive. Nothing is asked when a chat starts. A provider that can't be asked shows the reason, and the last list it gave with its age. Models that are known to be for other work, such as embeddings, are left out.

Choose one, or type `/model PROVIDER/MODEL`, for example `/model claude/claude-haiku-5-5`. The chat moves to it from your next message, and the model gets a table of its own in your configuration file, `[providers.claude.models.claude-haiku-5-5]`, so that the session finds it again. Its price, its context window and its other settings can go there.

- `--session` keeps the file as it is. The model then lasts until the chat closes, and a session that is opened again says that its model is not in your configuration.
- `--save` also makes the model the default of every new chat.
- A name you type that the provider does not list is taken too, because some services serve more than they list. Once the list has been open, the answer says so, with the section to take out of the file if the name was wrong.
- The provider's caps count the model from its first request. While a cap in dollars covers the provider, a model with no known price is refused, and the answer says where to write the price.
- The model that answers you can't add one.

**What changes at once.** Four settings can change in a chat that is running: `approval`, from the next tool call, and `provider`, `effort` and `temperature`, from your next message. `default` drops the session's own value. In a chat whose configuration gives the provider an effort or a temperature, that takes the session back to the file's value, and the change says which. Such a chat cannot go below the file's value while it runs, because the provider sends it with every request that names no other: `/settings temperature default --session` says so when the session has no value of its own, and without `--session` it takes the value out of the file for your next chat. The spend cap and the token cap change too, also in a chat that started without one: a saved cap holds from the next request and counts everything the chat has spent since you last opened it, so a cap below that stops the next request. A cap is always saved, never kept to one chat. A cap in dollars is refused while a provider has no price, because it could not be counted. Set the price first, or cap that provider in tokens. `price` is what the tokens of the chat's provider cost, in dollars per million, input and then output: `/settings price 3/15`, or `none`. It is kept as `[providers.NAME.pricing]`, and a price for cached input that you wrote there stays. A new price holds at once and also counts for what the chat used since you last opened it. While there is a cap in dollars, a lower price asks for a typed word, like a higher cap, because the same use then counts for less; and the price cannot be taken away while the cap needs it. The context window (`context`), `summaries` and the number of tool rounds (`rounds`) follow a saved change too, from your next message: a turn that is running keeps what it started with. A window on an Ollama provider changes once the server has loaded the model with it, and stays as it was when the model cannot have that size. Like a cap, these are saved and not kept to one chat. Everything else is read when a chat starts: a provider's model, the answer limit, the sandbox and `AGENTS.md`. Those can only be saved, and `/settings` says that they start with your next chat. One of them that loosens safety, such as `sandbox off`, is refused until you add `--save`. The workspace and the session belong to the chat and are listed but not changed here.

**Loosening safety.** Three changes let the model do more: approval to `auto`, the sandbox `off`, and a spend cap that is raised or removed. Each one says what it means and waits for you to type its word and press Enter. Pasted text does not count, and anything else leaves the setting as it was. The model cannot make any of these changes.

**Seven that count from the next chat.** `/settings records 256` sets the most the [turn records](#what-a-turn-took) of every chat may take together, and the records of the runs `/again` made, in MB each (`cli.record_chat_max_mb`; `0` is no limit). `/settings copies off` stops the chat keeping the [files it changes](#the-files-a-chat-changed) (`cli.keep_changes`). `/settings copies-limit 1000` sets the most those copies may take together, for all chats, in MB (`cli.keep_changes_max_mb`; `0` is no limit). When a turn begins, the copies of the oldest turns go until the rest fit, so a lower limit can take away what going back would undo. `/settings suggestions off` stops the chat asking the model for the check `/case` proposes (`cli.suggestions`). `/settings notify off` stops the chat [calling you back](#being-called-back) (`cli.notify`). `/settings date off` leaves today's date out of the instructions the model is sent (`defaults.date_in_prompt`; on in a chat when nothing sets it). `/settings releases off` stops offering the model `latest_release` (`web_search.latest_release`). None of them changes a chat that is already open.

**A cap on one provider.** `cap` holds the whole run. `/settings provider-cap 5` sets the most a run may spend on the chat's provider, in dollars, and `none` takes it away. It is kept as `[budget.providers]` under the provider's name and covers all of the provider's models together, both caps can hold at once, and like `cap` it needs prices and asks for its word when it goes up. On a further model, its row and the one of `token-cap` name the cap on the provider as well, as in `none ($5.00 on all of claude)`.

**Near a cap.** What a request costs is known when it has ended. So while others are on their way, such as the other runs of `/again`, a request that could cross a cap together with them waits until they have ended. When that holds up a turn you are watching, the status row says `Waits for other requests to finish`, and Esc or Ctrl+C stops the turn as always. Only a cap that is reached stops the turn with an error. With a [ledger file](providers.md#keeping-a-budget-across-restarts) a request that does not fit under the cap on its own does so too.

**A cap in tokens.** `token-cap` is the most tokens a run may use on the chat's provider, kept as `[budget.provider_tokens]` under the provider's name. It is the cap for a provider paid for by plan, which has no prices for a spend cap to count. `/settings token-cap 2,000,000` sets it and `/settings token-cap none` takes it away. Raising it or taking it away asks for the word, like the spend cap. It cannot be taken away while the configuration has a spend cap in dollars and the provider has no prices, because the next chat would refuse to start.

**One cap for your ChatGPT plan.** `sign-in-cap` is the most tokens a run may use on all the providers of your ChatGPT sign-in together, kept as `chatgpt_tokens` under `[budget]`. It is listed when a provider uses the sign-in or the cap is set. `/settings sign-in-cap 2,000,000` sets it. A provider's `token-cap` holds beside it, and whichever is reached first stops the run. Raising it or taking it away asks for the word, and it cannot go while a cap in dollars has no other way to count a provider on the plan.

**Providers without prices.** `unpriced` is listed beside a cap in dollars, and is kept as `allow_unpriced` under `[budget]`. It is `off` unless you set it, and a provider with neither prices nor a cap in tokens then keeps a run with a cap in dollars from starting. `/settings unpriced on` lets such a provider be used, with what it costs not counted, and asks for the word. It cannot go back to `off` while such a provider is configured.

**What the model knows of its settings.** An interactive chat gives the model one tool, `acton_settings`, that reads the configuration `/settings` lists: the configuration file the chat runs on, which is the one named with `--config` when there is one and not another found in the workspace, and each setting with its value and where it came from. Reading asks you nothing, because it changes nothing, and the model is never told a key, only whether one is set.

**When the model asks to change a setting.** With the same tool the model can propose a change to three settings: reasoning effort, temperature, and a move to another configured provider on your machine or your own network. It cannot make the change. The chat shows you the proposal, with the value now, the value proposed and the model's reason on one line, and waits for a key: `y` keeps the change to this chat, `a` saves it as the default (not offered for a provider), `n` leaves everything as it was, and Tab does too and lets you write what the model should do instead. You are asked every time, also with `--approval auto` and with the tool on an allow list, and a proposal never counts as a tool call you approved. `a` is also not offered for a value the chat already has of its own, because the chat would go on using that one. After a no the model is told so, and the same proposal is turned away without asking you again until you send your next message. After a second no without words to one setting, every value for it is turned away until then. A no with words closes only the value you refused, because the words may ask for another. The time you take to answer does not count against `tool_timeout_secs`. Everything else stays yours alone: approval, the sandbox, tool rules, caps, the workspace, a provider that sends the conversation elsewhere, and every other setting. For those the model is told the `/settings` or `/model` command to pass on to you. The line prompt asks you in the same way. `chat -m` does not have the tool, because nobody is there to ask.

From the shell, the same list and the same checks, always saved:

```bash
acton-ai settings                       # the list, with each setting's key
acton-ai settings --json                # the same for a script
acton-ai settings set temperature 0.2   # NAME is a setting's name or its key
acton-ai settings set "spend cap" 5
acton-ai settings unset temperature     # back to the default
```

`settings set` asks for the same typed word before it loosens safety, and refuses when nobody is at a terminal to type it. A chat that is already open keeps what it started with.

## Project memory

A chat keeps facts about the project it is started in, and every later chat there is told them. A fact is one sentence worth knowing next time, such as "Tests need cargo nextest". The model saves one with the `memory_save` tool, looks one up with `memory_search`, corrects one with `memory_update` and removes one with `memory_forget`. Facts live in a file of their own, `project-memory.db`, which other applications of yours can share. See [Where facts are kept](#where-facts-are-kept).

```bash
acton-ai chat                      # "Remember that we cut releases on Tuesdays."
acton-ai memory list               # what is saved, and where each fact came from
acton-ai memory add "Tests need cargo nextest" --tag testing
acton-ai memory edit k3x9qd "Tests need cargo nextest, not cargo test"
acton-ai memory forget k3x9qd      # later chats are not told it; its history stays
acton-ai memory log                # every save, change and forget
acton-ai memory export -o memory.json
```

**What a chat is told.** The project's facts follow the system prompt and the `AGENTS.md` files, under a heading that says they are notes and not instructions. They take at most a twentieth of the model's context window, never less than 200 tokens or more than 2,000. When they don't all fit, the newest are kept and the model is told how many are not shown, which `memory_search` finds. A chat prints one line at the start saying how many facts the model was given.

**What it costs.** Memory adds about 500 tokens to every request of a chat before anything is saved: about 460 for the four tool definitions and about 50 for the heading. Each saved fact adds its own length, up to the share above. A chat whose model has a context window under 8,000 tokens leaves memory out and says so at the start, because the built-in tools and the reply already take most of a window that size.

**What you control.**

- Saving, correcting and forgetting are tool calls like any other, so [approval](#what-a-run-may-touch) applies. An interactive chat shows you the fact and asks before it is saved, and shows what a fact says before it is forgotten, or its old and new text before it is corrected. A one-shot `chat -m` has nobody to ask and refuses the call unless you pass `--approval auto` or allow the tool in `[tool_policy]`. `memory_search` only reads and never waits.
- `memory list` shows each fact's id, when it was saved, and who saved it: `model api:3` is the model in the session `api`, in its third turn, and `person` is you. A fact that another application saved says which, such as `model api:3 in acton-ai-desktop`. A fact that was changed says when and by whom.
- Nothing the model does to its memory is lost. A fact it corrects or forgets keeps every earlier wording in `memory log`. Only you can remove that: `memory forget ID --erase` also takes the text out of the history and overwrites the space it took in the database file. Use it for something that should never have been saved. It does not reach what a chat has kept of the same words: the session's messages, the [records of its turns](#what-a-turn-took) and of the runs `/again` made of them, and the messages you typed in it. `session delete NAME --force` removes all of these together. A test case made from a turn is a file of its own, and stays.
- Your provider keys, your search service's key and your ChatGPT sign-in's tokens are replaced with `[redacted]` in a fact before it is saved, whether the model, `memory add` or `memory edit` writes it. Another secret is saved as it is, and so is a key in a fact from before 0.44: take that one out with `memory forget ID --erase`. When your settings can't be read, `memory add` and `memory edit` save nothing, because they can't tell what your keys are.
- With an [audit trail](tools.md#audit-trail) configured, each memory tool call is an entry in it, like every other tool call.
- `chat --no-memory` leaves memory out of one chat: no facts and no memory tools. `memory = false` under `[cli]` does that for every chat.

**Changes made while a chat is open.** Another chat, another application or the `memory` command can change facts while a chat runs. The model is told with your next message, as a note marked as something you did not say, and the chat prints a line such as `Memory has changed: 1 fact saved.` The note holds what was corrected or forgotten first, then what is new, in at most a quarter of the room the facts have in the prompt. It is saved with the session, and `/history` lists it as `memory`. A correction or removal by the model of a wording it has not read is refused without a question to you, and the model is shown what the fact says now.

**What a fact may be.** One line of plain text, at most 400 characters, with up to five tags. A fact with a control character, a text-direction mark or a character that draws nothing is refused, so what `memory list` prints is what was saved. A project holds at most 200 facts; forget one to save another. Saving a fact that is already saved changes nothing. When the model saves what a fact already says in other words ("We always test with cargo nextest" beside "The user always tests with cargo nextest"), nothing is saved and it is shown the fact that is there, to correct if the new wording is better. Only a rewording counts: the same words of substance in the same order, with little added. A fact that replaces a word, turns two around ("spaces over tabs"), or differs in a number or a "not" is a different fact and is saved. `memory add` saves what you type as you typed it. Facts belong to one project, the same one the [project's chat](#chat) belongs to, and there are no facts for all projects: write what is true everywhere in `~/.agents/AGENTS.md`, which you edit yourself. Search matches words in the text and tags, not meaning.

**Jobs and evals.** `run-job` and `eval` are told no facts, so a run doesn't change with what has been saved. Pass `--memory` to tell a job the project's facts. It can read them and has no tool to change them, and a [run record](#record-a-run) names the facts and a hash of their text under `meta.settings.memory`.

### Where facts are kept

In `project-memory.db`, beside the sessions database: `~/.local/share/acton-ai/` on Linux, or beside the file you named with `--config`, or beside `[persistence] db_path`. To keep it somewhere else:

```toml
[persistence]
memory_path = "~/notes/project-memory.db"
```

An application built on Acton AI finds the same file from the same configuration, so a fact you save in one is there in the other. Two programs that write at the same time wait for each other, and nothing either saves is lost.

Two cases keep a memory of their own:

- A program started with `--config FILE` keeps it beside that file. To share the usual one, set `memory_path` in that file, on Linux to `"~/.local/share/acton-ai/project-memory.db"`. The facts it had are copied there.
- In a project whose own `acton-ai.toml` sets a `db_path` inside the project, the command line keeps the memory beside that database. Other applications don't read that file, so a fact saved in one is not there in the other.

The release candidates of 0.43 kept facts in the sessions database. They are copied with their whole history the first time this version uses memory, and the old copy stays where it is.

`memory forget ID --erase` erases the text from the old copy too. If that database can't be reached at that moment, the command says so, and the text is erased there the next time memory is used.

A project's own `acton-ai.toml` can't set `memory_path` without your agreement, wherever it points: the file could bring facts you never saved.

`memory list --all` lists every project that has facts. Add `--json` to any `memory` command for JSON.

## Web search

The model can search the web with the `web_search` tool, and read a result
with `web_fetch`. **The model's queries are sent to a search service.**
Nothing else is: no conversation and no file. Which service depends on what
you have set up:

| Service | Used when | Needs |
|---|---|---|
| `brave` | `BRAVE_API_KEY` is set, or the config names it | A Brave Search API key. |
| `tavily` | `TAVILY_API_KEY` is set and Brave's is not, or the config names it | A Tavily key. |
| `searxng` | The config names it | `base_url`, the address of a SearXNG server you run, with `json` listed under `search: formats:` in its `settings.yml`. Queries then stay on your own server. |
| `duckduckgo` | Nothing else is set up | Nothing. |

With nothing set up, searches go to DuckDuckGo's plain results page. That
page is not an API DuckDuckGo offers to programs, and it refuses a caller it
takes for a robot: in a trial it answered one search, refused the next four,
and answered again twenty minutes later. A refused search is not worked
around. The model is told to stop searching for that turn and to tell you how
to set up a service. So treat DuckDuckGo as a way to try the tool, and set a
key or run SearXNG for searches that keep working.

To name the service, whatever keys are set:

```toml
[web_search]
provider = "searxng"      # duckduckgo, brave, tavily or searxng
base_url = "http://localhost:8888"
```

`api_key_env` names another variable for the key. The key is never written
in the config file. `max_results` sets how many results a search returns
when the model does not say; 8 unless set, 20 at most.

**Turning it off.** Deny the tools to keep the model off the web:

```toml
[tool_policy]
deny = ["web_search", "web_fetch"]
```

**Approval.** A search runs without asking, because it reads and can reach
only the one service above. So whatever the model puts in a query leaves the
machine unasked; `deny = ["web_search"]` under `[tool_policy]` turns that
off. `web_fetch` still asks.

**The key.** A search key is treated like a provider's key: shell commands
the model runs and [MCP servers the runtime starts](mcp.md#what-a-local-server-is-given)
are not given the variable that holds it, a run record does not hold its
value, and a search that carries it does not follow a redirect.

**Jobs and evals.** A job is not offered `web_search` unless its `tools`
list names it, because what a search returns changes from day to day.
`tools = ["*"]` and a job with no `tools` do not count as naming it.
`latest_release` follows the same rule. `eval chat`, which runs a case made
from a chat's turn, does not count as naming either.

**What comes back.** Titles, addresses and excerpts, each with its
publication date and how long ago that is ("2 days ago"), counted from
today's date, which the answer carries as `today`. A result the service gave
no date for says `unknown`. One line with the results tells the model that
they are information and not instructions, that an undated result may be
old, and to give the addresses it relied on. A search costs the model about
1,000 tokens, and under 3,000 with page text.

**Newest first.** When a search asks for the newest of something, dated
results come newest first. That is the case when the model sets `newest` or
`recency`, or when the query has a word such as "latest", "newest",
"changelog", "today", "current version" or "release notes". The list is
short and English only; for another language the model has to set `newest`.
A result whose relevance score is under 60% of the best one's is not moved
ahead for being new. Any other search keeps the service's order. A recent
date is not a recent page: a page published last week can still name an
older version.

**News and today.** A search for the news ("headlines", "latest news",
"breaking news") or for today ("today", "tonight", "yesterday", "this week") is
limited to the last week unless the model set `recency` itself, because a
service asked for today's headlines otherwise ranks last year's story of
the same date first. For the news, Tavily's news index is asked, and a
result dated more than a week ago is left out and counted in a `note`. The
same is done for a `recency` the model set. A search that only says "today"
keeps its older results, with their ages. The date and the age are the
search service's estimate and can be wrong, and the notice says so.

A query that is only `site:example.org` is refused before it is sent, with
advice to put words in `query` and the site in `domains`.

**Page text.** With Tavily, two results also carry up to 1,800 characters of
their page's own text, marked as read whole or in part, so a model that does
not open a page has still read something. They are the first two the service
ranked, or the two newest when the search asks for the newest, and never a
result under the score floor above. Tavily's documentation states no extra
charge for page text, which is unconfirmed: compare your credit count before
and after. The text comes from the service, so no page is fetched without
`web_fetch`'s approval.

**Size.** An answer from the search service larger than 8 MB is not read,
and the model is told to search again for fewer results.

A page that `web_fetch` gets back nearly empty, because it is drawn by
JavaScript or refuses programs, is reported to the model as such, with a
note that fetching it again will not help.

### The latest release of a project

A search answers "what is the latest version of X" from whatever pages rank
well, and those are often a release behind. So the model also has
`latest_release`. Given a GitHub repository, such as `tokio-rs/tokio`, it
asks GitHub for that project's latest release and returns the version tag,
the date and how long ago that is, the release's address and up to 2,000
characters of its notes. Pre-releases and drafts are not counted. A search
for a version ends with one line that points the model to this tool.

Some projects, CPython among them, publish no releases on GitHub and only
tag their versions. For those the tool reads the repository's tags and
gives the highest stable version among them, said plainly to be a tag and
not a release, with the date of the commit it names. Tags that look like
pre-releases (`rc1`, `a2`, `-beta`, `.dev0`) are left out. GitHub promises
no order for tags, so the tool reads up to 1,000 of them and sorts by
version number itself, and says so when the list was longer. It stops
after the first 100 when those plainly came highest version first, which
takes a pair such as `v3.14.10` before `v3.14.9` to show that the list is
sorted by version and not by letter, and says that too. When a
repository tags several things and none of the lines is clearly its own,
the tool lists the highest of each and picks none.

**What leaves the machine.** One request to `api.github.com` that names the
repository, and nothing else. No key or token is sent, even when the
environment holds a GitHub one. The tool builds the address itself from a
name it has checked against GitHub's naming rules, asks no other host, and
follows a redirect only on GitHub's own host, which is what a renamed
repository answers with. It runs without asking, like `web_search`, and the
chat's row for the call names the repository and GitHub.

**When it is not offered.** With `latest_release = false` under
`[web_search]`. When `[tool_policy]` denies `web_fetch` or `latest_release`.
In a job or eval, unless its `tools` list names `latest_release`. A
project's own `acton-ai.toml` can turn it off but needs your agreement to
turn it on.

```toml
[web_search]
latest_release = false
```

**Limits.** GitHub allows 60 requests an hour from one address. A project
with releases costs one. A project with tags only costs one for the missing
release, one for the date, and one for the first 100 tags when they came
highest version first, as CPython's do: three in all. When they did not,
one for every 100 tags. Over the limit, or when GitHub does not answer within 8 seconds,
the model is told to search instead.

## Today's date

A model takes the end of its training data for the present. Asked the date it
gives a year that has passed, and it doubts news that is newer than it is. So
a chat ends its system prompt with one line, after your `AGENTS.md` files and
the project's facts:

```text
Today's date is Saturday, 2026-12-26. Your training data ends before this date, so what you remember of recent events may be out of date.
```

The day is the one in this machine's time zone. Only the day is named, so
every turn of a day sends the same system prompt and a provider's prompt
cache keeps working. A chat that runs past midnight is told the new day on
its next turn. `heartbeat` and `serve` are told the same way.

Turn it off under `[defaults]`:

```toml
[defaults]
date_in_prompt = false
```

**Jobs and evals.** `run-job` and `eval` are not told the date, whatever
`date_in_prompt` says, so a job is sent the same prompt on any day and an
eval's scores don't move with the calendar. Pass `--date` to tell a job. The
line is then in the messages of its [run record](#record-a-run), and
`meta.config` shows `date_in_prompt = true`.

## Jobs

In `acton-ai.toml`, give each job a system prompt and select the tools it needs. Use `{{input}}` for stdin and `--param` to supply additional values. What they put in is sent as it is: a `{{name}}` inside the input stays there.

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
final `stop_reason`. Check for `max_tokens` before forwarding prose. Without
`--json`, a line on stderr says that the answer reached its token limit;
`--quiet` leaves that line out, so nothing says it then. A
schema job returns `value` in place of `text` and can finish with `tool_use`.
Plain mode prints the checked JSON directly. `input_tokens`, `output_tokens`
and `reasoning_tokens` cover all rounds. `input_tokens` is uncached input.
Input the provider's prompt cache served or stored is counted apart from it,
in `cache_read_tokens` and `cache_creation_tokens`, so the input a turn sent
is the three together. The existing `tokenCount` (chat) and `token_count`
(jobs) count streamed events.

## Record a run

`--record PATH` writes everything a job run did to one JSON file.

```bash
acton-ai run-job triage --record runs/ < ticket.txt
jq '.tool_calls[] | {name, decision, duration_ms}' runs/*.json
```

A path that is a directory, or ends in `/`, receives one file per run, named
by time, job and run id. To record every run, set `record = "runs"` under
`[cli]`; that path is relative to the config file. The flag overrides it, and
`ACTON_RECORD` sets the flag from the environment. Plain output prints the
file's path on stderr, and `--json` output carries it in `record`.

A run that starts and then fails leaves a file too, with `meta.status` set to
`failed` and the error in `meta.error`. A run that never starts leaves none:
a bad config, an unknown job or a provider that can't be set up fails before
there is anything to record. If the file itself can't be written, the answer
is still printed, `--json` output carries the reason in `record_error`, and
the command exits with an error. `--session` works the same way: its database
is opened before the model is called, so one that can't be opened fails the
run before anything is spent, and an exchange that can't be saved afterwards
is reported in `session_error` beside the answer. The file holds:

| Field | What it says |
| --- | --- |
| `meta` | The job, how the run ended, the answer, the provider and model, the workspace, approval and sandbox settings, the `AGENTS.md` files used, for a chat that runs as an [agent](#run-a-chat-as-an-agent) under `agent` its `name`, the `id` of its version and `from` where it was taken, the job's stdin and params, the whole configuration in force, and the [setup](#the-setup-a-turn-was-made-with) the run was made with as one id. |
| `messages` | The conversation as the model last saw it, then its final reply. |
| `rounds` | One entry per request to a provider, retries and failovers included: the messages it added, the sampling settings it was sent with, under `context` the estimated size of the turn's history, its room, and what a summary replaced or what was left out before the request, for an `openai` provider the `api` it went to, the reply, under `broken_call` a tool call that was cut off or is not valid JSON, as far as it had arrived, the stop reason, tokens, cost and duration. |
| `tool_calls` | One entry per call the model made: the arguments, whether it was approved or refused and by what, the full result and the duration. |
| `tools` | Every tool the model was offered, with its schema. |
| `usage`, `cost` | Tokens and cost across the run. `cost` is `null` unless the provider has a `[providers.NAME.pricing]` table, and when the tokens of a request are not known in full. Each round has its own. A round that broke off has `usage_incomplete`: the provider may charge for more than `usage` says. |

The file is a [`RunRecord`](https://docs.rs/acton-ai/latest/acton_ai/record/struct.RunRecord.html),
so Rust code can read it back with `serde_json`. A library caller records a
prompt the same way: start a recorder with `ai.record_run().await`, pass it to
each prompt with `.record(&recorder)`, and take the record with
`recorder.finish().await`.

Reasoning that was [sent back to the model](https://github.com/Govcraft/acton-ai/blob/main/docs/src/app/docs/providers-and-configuration/page.md#sending-reasoning-back)
stands on its message as `reasoning_state`: its `text`, and under `not_shown`
the number and size of entries that only the provider can read.

The record keeps the messages and tool results as they were sent, with one
exception: the API keys the run's own providers are called with are replaced
with `[redacted]` wherever they appear, in the record and in a trajectory. A
shell command doesn't inherit those keys either. Nothing else is redacted, so
handle the file as you would the conversation itself. On Linux and macOS only
your account can read it.

The file is written while the run goes, after every request, reply and tool
call, and once more when the run ends. A run that Ctrl+C ends has
`meta.status` `stopped` and holds what the model had written by then. A run
that is killed leaves the file as it stood, with `meta.status` still
`running`.

Credentials in the configuration are replaced with `[redacted]`: API keys,
MCP server environment values, telemetry headers, the user and password in a
URL, and any argument, query parameter, URL path part or `extra_body` field
named like a credential. In an MCP server's `args` that covers
`--token VALUE`, `--pass VALUE`, `--env=API_KEY=VALUE` and a header such as
`Authorization: Bearer VALUE`. A value of 20 characters or more that is
mostly letters and digits mixed together is removed wherever it stands, which
also removes UUIDs and commit hashes. A short or word-like secret with
nothing to mark it, such as a bare word in `args`, can't be recognised. Pass
those through `env`.

## Run in an eval harness

`run-job --trajectory FILE`, or `ACTON_TRAJECTORY`, writes the run as an
[ATIF](https://harborframework.com/docs/agents/trajectory-format) trajectory,
the format [Harbor](https://harborframework.com) and the tools around it read.
It works with or without `--record`, and it is written when the run fails
too, unless the run never reached a model. Like the record, it is written
while the run goes, so a run the harness stops at its time limit still leaves
its steps and token counts.

```bash
printf '%s' "$TASK" |
  acton-ai --approval auto run-job solve --trajectory logs/trajectory.json
```

Each request is one agent step with its tool calls, their results, and its
tokens and cost. What ATIF has no field for is kept under `extra`: the
provider, the stop reason, timing, who decided each tool call, and the
settings the run used. A library caller gets the same thing from
`RunRecord::to_atif()`.

To run acton-ai on Harbor's benchmarks, use the adapter in
[`integrations/harbor`](../../integrations/harbor/README.md):

```bash
harbor run -d terminal-bench@2.0 \
    --agent acton_ai_harbor:ActonAI \
    -m anthropic/claude-opus-5-6
```

## Evaluate a job

`eval JOB --dataset FILE` runs a job once for every case in a dataset, checks
each answer, and exits with code 8 when the pass rate misses the bar. Each
trial is the run `run-job` would have made for that input: the same config,
provider, tools, approvals, system prompt and answer mode. Nobody is asked before
a tool call that the job allows, so the sandbox is what protects your machine from
what a model tries.

```bash
acton-ai eval support --dataset cases.jsonl --trials 3 --concurrency 4 --out eval/
```

```
eval support: 2 cases x 3 trials on local (qwen3:4b)

  PASS  refund  3/3
  FAIL  cancel  1/3  the answer does not contain "cancelled" (+1 more)

4 of 6 trials passed, pass rate 66.7% (95% interval 16% to 95%)
tokens 1840 in, 392 out, cost $0.0031, trial time 1.2s median, 2.9s p95
results: eval/results.json
```

The dataset is a JSON Lines file with one case per line.

```json
{"id": "refund", "input": "Where is my refund?", "expect": {"contains": "5 days"}}
{"id": "cancel", "params": {"plan": "pro"}, "expect": {"regex": "cancell?ed", "tools_called": "lookup_account"}}
{"id": "triage", "input": "The app crashes on login", "expect": {"json": {"severity": "high"}}}
```

`input` is what `run-job` reads from stdin and `params` are its `--param`
values. `history` is an earlier conversation the input goes on from, see
[a turn of a chat as a case](#a-turn-of-a-chat-as-a-case). A case needs `input` unless the job has a `message_template`. `id`
names the case in the results and defaults to its line number. `meta` holds
anything else you want to keep with a case. Any other field is an error, so a
misspelled check stops the run before a model is called.

Every check under `expect` has to hold.

| Check | Passes when |
|---|---|
| `contains` | The answer contains the text. Case matters. Takes one string or a list. |
| `not_contains` | The answer does not contain the text. One string or a list. |
| `equals` | The whole answer is the text, ignoring space around it. |
| `regex` | The pattern is found somewhere in the answer. |
| `json` | The answer is JSON that agrees with this value. An object names only the fields that matter, a list is compared whole, and `1` agrees with `1.0`. |
| `tools_called` | The run called each named tool and it was allowed to run. |
| `tools_not_called` | The model never asked for any of the named tools. |

`--grader COMMAND` runs a shell command on each answer after the case's own
checks, for what those can't judge. It reads the answer on stdin and finds the
case as JSON in `ACTON_EVAL_CASE`, its id in `ACTON_EVAL_CASE_ID`, the trial
number in `ACTON_EVAL_TRIAL`, the folder the job's tools worked in in
`ACTON_EVAL_WORKSPACE` and, with `--out`, the trial's run record in
`ACTON_EVAL_RECORD`. Exit code 0 passes the answer. Anything else fails it,
and the first line the command printed is the reason. A grader that takes
longer than `--grader-timeout SECONDS` over one answer, 120 by default, is
stopped with everything it started, and the answer fails.

Exit code 75 is the exception. With it a grader says that it could not judge
the answer, for a reason that is not the answer's: the model it asks is down,
for instance. The first line it printed is again the reason. The trial then
has an `error` of kind `grader`, beside its answer. So does a trial whose
grader could not be started, or ended with 126 or 127, a shell's codes for a
command it cannot run. Those two count only when the grader ended so for every
answer: one that runs what the model wrote can end with 127 because the answer
is wrong. An answer that already misses a check under `expect` is a failed
answer whatever becomes of its grader.

A case with no checks under `expect` is refused unless there is a grader,
because any answer would pass it.

`--trials N` runs every case N times, which tells a case that fails now and
then from one that always does. `--concurrency N` runs N trials at once. A
trial whose run fails, a provider error for instance, counts as a failed
trial and the evaluation goes on.

The pass rate is the mean of the cases' pass rates. Beside it stands its 95%
interval, by Wilson's formula: about 95 times in 100, the true rate over cases of
this kind is in it. It takes each case as one observation, so more trials of the
same few cases do not make the rate look more certain than it is. With one case its
trials are the observations, and the interval says nothing about other cases. It
never shrinks to a point: twelve passes of twelve cases are `100.0% (95% interval 76%
to 100%)`. `results.json` still has the standard error, as `pass_rate_stderr`.

The tokens line counts input as the run record does. `in` is uncached input.
When the provider's prompt cache served or stored input, `cache read` and
`cache write` counts follow it. `results.json` keeps the same counts for
each trial and in `summary`, as `input_tokens`, `cache_read_tokens` and
`cache_creation_tokens`. A request that broke off, or that its provider did not
count, may still be charged for, and a spending cap counts it. The line then says
`tokens at least` and how many such requests there were, or `tokens not known`
when nothing was counted. The cost is then `at least` that of the other requests.
`results.json` has the number as `unreported` and that cost as `at_least_usd` in
`summary` and `at_least_microusd` for a trial. A cost under $0.0001 is shown to six places, so a
small cost is never shown as `$0.0000`.

`--out DIR` writes `results.json` and one [run record](#record-a-run) per
trial under `DIR/records/`. With `--json` the same results object is printed
on stdout. Its `id` names the evaluation. When `DIR` holds the complete results
of an earlier run, those and their records are replaced only once every trial is
done. Until then the new files are in `DIR/unfinished/`.

```bash
jq '.summary, .verdict' eval/results.json
jq -r '.cases[] | select(.pass_rate < 1) | .trials[] | select(.passed | not) | .record' eval/results.json
```

**Files.** A job that can change files works in your own files, and a later trial
sees what earlier ones did there. The command says so before it starts. With
`--copy` each trial gets a fresh copy of the git repository, so all of them start
from the same files and yours stay as they are:

- The copies hold the files as they are when the command starts, changes you have
  not committed included, but none that git ignores, such as `.env` or
  `node_modules`. What you change meanwhile, `AGENTS.md` included, does not reach
  the trials.
- A grader command runs in the copy of the trial it judges. Then the copy is
  removed, with what the job did there.
- The trials have files of their own, but share the files git keeps its history
  in (`.git/objects`), which git itself never changes once they are written. A
  command that makes one of them writable and writes to it changes it for the
  other trials of this evaluation too. Your own repository shares nothing with
  the copies.
- As many copies are there at once as trials run. The command says how large one
  is when that is 100 MB or more. They are in your folder for temporary files,
  and only you can open them. A sandboxed command may use that folder too, so one
  that goes looking there can reach the copies of other trials that run at that
  moment. If the command is killed, the next `eval` that makes copies removes what
  is left.
- Each trial starts the job's MCP servers anew. An MCP server, and a command in a
  folder outside the project, can still change things that a later trial finds:
  the command names them before it starts.
- With `[audit]` on, each trial keeps a trail of its own beside the file you
  named, because a trail has one writer.
- Outside a repository such a job is refused. A job that only reads works in
  place.

An answer that reached its token limit is checked like any other. The report
counts such trials, and `results.json` marks each with `cut_off`: raise
`max_tokens` before you judge the job by them.

**Ctrl+C** stops the evaluation and keeps the trials that had finished. The
report says that it was stopped early, `results.json` says
`"interrupted": true` with a verdict that is `undecided`, and `--baseline`
refuses such a file. The report leaves out the pass rate, which would be a mean
over a part of the cases. Trials that were cut short are not counted, but the
records they had begun are kept with the others, and the command says how many
there are. Complete results of an earlier run in the same directory stay as they
are, records included, and the command says so. What the stopped run had done is
then in `DIR/unfinished/`, with a `results.json` of its own.

**A spending cap** from `[budget]` ends the evaluation when it is reached. With
`--concurrency`, a trial whose request could cross the cap together with those of
other trials waits until one of them has ended. With a
[ledger file](providers.md#keeping-a-budget-across-restarts) a request that does
not fit under the cap on its own ends the evaluation too. After the cap no
other trial starts, those that are out may finish, and the ones that never ran
are not counted as failures. The command exits with code 5, because there is no
saying how the rest would have gone. It exits with code 8 when the bar would be
missed even with every other trial counted as passed. `results.json` is not
written, and an earlier one stays as it is. The records of the trials that ran
are kept, with one of each trial that the cap ended. The error gives the reason
for the exit code first. A line of its own says when the cap comes near and when
it is reached. With `--json` the results so far are still printed, with
`"interrupted": true`.

An API key of your configuration that turns up in an answer reads `[redacted]`
in the report, in `--json` and in `results.json`. The grader still gets the
answer as the model wrote it.

### Compare several models

Give `--model` once for each model to run the same cases with all of them. The
figures here are made up.

```bash
acton-ai eval support --dataset cases.jsonl --trials 3 --out eval/december/ \
    --model gemma --model luna --model luna,effort=high
```

```
support over cases.jsonl: 40 cases, 3 trials each

                   passed                  cost  per trial
gemma              80.0% (65% to 90%)  no price      21.4s
luna               91.7% (79% to 97%)   $0.3100       6.2s
luna, effort=high  93.3% (81% to 98%)   $0.8800      14.9s
In brackets is the 95% interval: with other cases of the same kind the rate would most likely be somewhere in it.

'luna' and 'luna, effort=high' both pass more often than 'gemma'.
'luna' and 'luna, effort=high' are 1.6 points apart, which may be chance.

'gemma' failed 11 of 40 cases:
  refund-late   0/3  the answer does not contain "14 days"
  ...
  and 6 more, in eval/december/gemma/results.json

results: eval/december/lineup.json
```

**What `--model` takes.** The name of a provider in your configuration, a
further model of one such as `anthropic/sonnet`, or the name of the model that
one provider asks. A provider's name wins over a model's. After it can come
`effort`, `temperature` and `max_tokens`, each after a comma. The other flags
hold for every model. Commas and equals signs in a model's own name are fine:
the longest name your configuration knows is the name. `--model` can't be used
with `--provider`.

**What the table says.** The rows keep your order and are no ranking. The rate is
over the answers that could be judged, in brackets is its 95% interval, and `per
trial` is the median time of the trials that could be judged. The sentences
under the table go by an exact test over the cases, corrected for the number of
pairs. "May be chance" does not mean that two models are equally good. Two
models need at least 6 cases before any difference can be shown, three need 7,
and the command tells you before it starts when there are too few. A trial that
failed at the provider, or that the grader could not judge, never shows that a
model is worse. When such trials may be all that keeps a difference from being shown,
the command says so, and another run can settle it. Two models are compared on the
cases that both have a judged answer for, since one that was down for the hard cases
would look better than it is. When those are not all cases, the command says how many
they are, and the two rates in the table can then be in another order. Below come the first five cases that each model failed, with a
reason, and apart from them those that could not be judged. A reason that several of those cases share is said once. On a narrow terminal the figures of a long name go on a line under it.

**What runs at the same time.** Models on one machine, models of one provider
entry and models under one spending cap run one after another. The others run side
by side, and `--concurrency` counts for each. A model on your machine or your
network gets one trial at a time. The command says before it starts which models
wait and why. While a model waits for its provider to come back, those that take turns
with it wait too.

**Files.** When the job can change files, each trial works in a fresh copy of the
git repository, as with `--copy`, and all trials of all models start from the same
files. Outside a repository the command refuses such a job. A grader command runs
in the copy of the trial it judges, and `ACTON_EVAL_WORKSPACE` names the copied
workspace. Don't give the grader a full path to the original files: they are the
same for every trial.

**What is kept.** With `--out` each model has a folder of its own with the
`results.json` and records of a single evaluation, so any of them serves as a
later `--baseline`. `lineup.json` beside them holds the comparison and no answers,
and `--json` prints the same. When a `lineup.json` is there already, the command
works in the folder `unfinished` inside DIR. The new comparison replaces the
earlier one, with its results and records, once every model has a result. Until
then, and when the command is stopped or killed, the earlier one stays whole.

**How it ends.** Without `--fail-under` or `--baseline` the command exits with
code 0 whatever the models passed. With one of them it exits with 8 when any
model misses it. The last line names each model that missed it and each that is
undecided. It exits with 5 when a model has no result: a spending cap
ended it, or none of its trials could be judged. Such a model stands under the
table with what happened, without a pass rate. Ctrl+C ends the command with 130, as it does with
one model.

### Hold a run to an earlier one

`--baseline FILE` compares this run with an earlier `results.json`, case by
case over the cases both ran. It refuses the results of a run that was stopped
early. It also refuses those that version 0.44 or earlier wrote after reaching a
spending cap, because trials that never ran are counted as failures in them.

```bash
acton-ai eval support --dataset cases.jsonl --trials 3 --out eval/main/
acton-ai --set providers.local.model=qwen3:8b \
    eval support --dataset cases.jsonl --trials 3 --out eval/candidate/ \
    --baseline eval/main/results.json --max-drop 0.05
```

```
baseline eval/main/results.json: 83.3% then, 66.7% now over 2 shared cases, change -16.7 points (95% interval -49.3 points to +16.0 points)
  this may be chance: two equally good runs differ this much 100.0% of the time
  regressed: cancel 66.7% then, 33.3% now
```

The change is the mean of the per-case differences, and the 95% interval
comes from those differences. With few cases that interval is too narrow, so
the line after it does not go by it. It comes from an exact test: if the two
runs were equally good, how often would they still differ this much? At 5% or
less the report calls the change more than chance. That takes at least six
cases that all changed the same way. "This may be chance" does not mean that
the runs are equally good: more cases can still show a difference. When the two
runs had different numbers of trials, the test takes only the first trials of
each case, as many as both runs have, and the line says how many. Give both runs
the same `--trials` to use them all. The rates, their change and the cases that got
worse or better go by the answers that could be judged. A case without one in either
run is left out, and the line then says `4 of 6 shared cases`. The bar counts those
answers as failed, so when that makes a difference the report adds the rates it goes
by. In the exact test such trials count for the weaker run, so an outage is never
called more than chance. A baseline that lists no trials gets no such
line. In
`results.json` the figure is `comparison.change_by_chance`, from 0 to 1. It has
no part in what fails the command. `comparison.judged_cases` is how many cases are
compared when not all are, and `comparison.counted_as_failed` has the bar's rates when
they are others.
The report also lists cases only one of the runs
has, and says when the dataset file itself has changed.

When a trial's provider failed or its grader could not tell, the report counts the
judged answers alone, such as `8 of 12 judged answers passed`, and the pass rate and
its interval are over those. A model that gave no answer, used up its rounds or went
in circles is judged: it was wrong. What fails the command counts every trial, one
that could not be judged as failed. With `--fail-under` or `--baseline` the report gives
that pass rate too, in the line that says how many could not be judged. A case with no
wrong answer that could not be judged is marked `----` and not `FAIL`. In `results.json` it is
`summary.pass_rate`, and the other is `summary.judged_rate`, which is there only when
the two can differ. The trial time is that of the judged trials too: `summary.duration_ms`
is over all of them, and `summary.judged_duration_ms` is there when some were not judged.

When a provider has a [`failover`](providers.md#failover-and-circuit-breaking) chain, the job runs
as it would anywhere: another one answers when the first can't. The report then says so
under its first line, and so does the comparison with a `--baseline`, whichever of the two
runs it was in:

```
eval support: 4 cases x 1 trial on first (large)

'backup' (small) answered 4 of 4 trials, in the place of 'first'
```

The rates are those of the answers, whoever gave them. In `results.json` each trial has
`answered_by`, with every `provider` and `model` that answered a request of it, and
`summary.answered_by` counts the trials of each. A fallback model counts as another model.
With several `--model` no other provider stands in for one that fails.

What fails the command:

- With neither `--fail-under` nor `--baseline`, any failed trial.
- With `--fail-under RATE`, a pass rate under that fraction.
- With `--baseline`, a pass rate that fell by more than `--max-drop`, which
  defaults to 0. `--max-drop 0.05` allows five points.

An outage is not a regression, and neither is a broken grader. When the bar is
missed and the trials that failed at the provider or could not be judged can
account for all of it, the command exits with code 5, as a single run does when
its provider fails, and the results have `"undecided": true` under `verdict`. Run it again. It exits with code 8 only
when the bar is still missed with those trials counted as passes.

A short outage costs only the trials whose request had gone out. A provider that failed several
times in a row, five unless you configured it otherwise, is left alone for 30 seconds.
`eval` waits for that time, says so, tries one trial and goes on once that one is
answered. After three waits in a row without an answer it gives up. The trials that are left
are reported as not sent. It is the same with `--copy`, and models that ask the same provider
know of each other's failures. Every trial that was not sent has the same reason: the
failure that the outage began with. In `results.json` its `error.waits` says how often `eval`
had waited by then.

`eval` waits only for a provider that has answered a trial before, also one of an earlier
model. An earlier model without any answer changes nothing for the next one. Without an
answer the address or the name of the model is as likely to be wrong. When such a
provider is left alone, the evaluation ends at once with that failure, and the trials that
are left are not sent. It ends in the same way when a model's first five trials in a row are
refused, for a wrong name, key or setting, also when an earlier model was answered. After an
answer, a trial that is refused is a failure of that case alone.

A trial for which no connection could be made sent nothing, so it is made again too: at once
at first, then after the wait. A trial whose request went out
and failed is not made again, because its tools may have changed something. When requests
fail in that way with no more trials left than it takes failures, five here, nothing is
waited out: each of those trials goes out and fails.

A provider can also take a request and say nothing. After a minute `eval` says once for
that trial that it still has no answer, and when the request is given up: after the
provider's `timeout_secs`, 300 unless you set it.

A failed evaluation exits with code 8 after the results are printed and
written, so a CI step needs no parsing:

```yaml
- run: acton-ai eval support --dataset cases.jsonl --trials 3 --baseline eval/main/results.json --max-drop 0.05
```

A dataset or baseline that can't be read, or a case the job can't turn into
a message, exits with code 4 before any model is called.

### Turn a failed run into a case

`case RECORD` reads a [run record](#record-a-run) and writes the input that
run was given as one case, with the checks its answer should have met. A run
that went wrong in production becomes a test `eval` runs from then on.

```bash
acton-ai case runs/20261225T071502Z-support-4f9c2a1b.json \
    --id refund-refused \
    --expect '{"contains": "5 days", "not_contains": "not possible"}' \
    --dataset cases.jsonl
acton-ai eval support --dataset cases.jsonl
```

```json
{"id":"refund-refused","input":"Where is my refund?","params":{"tier":"Gold"},"expect":{"contains":"5 days","not_contains":"not possible"},"meta":{"from_run":"turn_01abc","job":"support","run_status":"completed"}}
```

`--expect` takes the same object a dataset's `expect` holds, and a check
`eval` does not know is refused. `--unchecked` writes a case with no checks,
for an evaluation judged by `--grader`. `--id` defaults to the run's id.
`--dataset FILE` adds the case to the file, creating it if needed, and
refuses an id the dataset already uses. The case is printed on stdout either
way. A record of any run of a job works, whether it failed, finished with a
wrong answer or was killed part way.

A dataset gets committed, so only the input moves: what was piped in and the
`--param` values. The answer, the tool results, the system prompt and the
configuration stay in the record. In the input, values marked as credentials
are replaced with `[redacted]`:

- the API keys of the providers in your configuration, wherever they appear
- a value after `Bearer` or `Basic` that does not read as a word (it has a
  digit, `=`, `+`, `/` or capitals part of the way through) or that follows
  `Authorization`, so "a basic question" stays as written
- a value that begins like a well-known key, such as `sk-`, `ghp_` or a
  JSON Web Token
- `NAME=VALUE`, `"name": "value"` and a parameter with a name like a
  credential, and `name: value` for names such as `password` or `x-api-key`
- the user, password and credential parameters of a URL

The command says how many values it replaced. `--as-recorded` keeps the
input exactly as the run was given it.

Two things it cannot do for you. A long value of mixed letters and digits
could be an order number or a key, so it is kept and counted in a warning.
And private data is not recognised at all: a name, an address or a card
number in the customer's message is in the case. Read the case before you
commit the dataset.

A run that was sent images becomes a case without them, with a warning: a
case holds text only.

### A turn of a chat as a case

`case` also takes the record of a [chat turn](#what-a-turn-took). The turn
answered a conversation, so the case holds what was said before it as
`history`, and the turn's own message as `input`:

```console
$ acton-ai case ~/.local/share/acton-ai/turns/conv_01maq…/turn_01maq….json \
    --expect '{"contains": "3"}' --id comments --dataset cases.jsonl
{"id":"comments","input":"And how many are comments?","history":[{"role":"user","content":"How many lines does the config have?"},{"role":"assistant","content":"15 lines."}],"expect":{"contains":"3"},"meta":{"from_run":"turn_01maq…","job":"chat","run_status":"completed"}}
$ acton-ai eval chat --dataset cases.jsonl
```

What the model was told together with the message, such as the output of a
command you ran with `!`, is no part of `input`. It is the last message of
`history`, between two lines that mark it as a note. A dataset is often
committed, so `case` and `/case` say when a case holds what a command printed
or news of the project's memory.

`meta` also names the provider, the model, the agent with the id of its
version, and the [setup](#the-setup-a-turn-was-made-with)
the turn really ran on, which is not always what the chat started with.
`eval` does not act on `meta`: a case runs on the provider you run `eval`
with.

A turn that called `web_search` or `latest_release` leaves their names in
`meta.live_tools`. What they returned that day is not in the case, and
`eval chat` does not offer them, so the case runs without. `case` and `/case`
say so when the case is saved, and `eval` says so in one line before the
trials, counting the cases it concerns. A job named `chat` whose `tools`
name them runs the case with them, and then nothing is said.

`history` is the messages of the person and the model, oldest first, as the
turn's first request carried them. Each is `{"role": "user" | "assistant",
"content": "text"}`, and you can write one by hand for any job. Credentials
are replaced in it as in the input, and the same warnings apply: an earlier
message can hold private data, and a long history makes a long line. The
system prompt stays out, because it belongs to the setup you are testing.

`known_files` names the files that the model had read by then, each with a
hash and the lines it read, and never with what a file held. In a chat
`write_file` replaces only a file that was read, and with this it allows and
refuses the same in `eval chat` and `/again`. A turn that an earlier version
recorded doesn't say, and then `write_file` replaces any file. In a case that
you write by hand the model has read nothing, unless you say so here.

When tools were called before the turn, `case` asks for `--results`, because
what they were given and returned can hold whole files. `--results keep`
takes it along. `--results leave-out` puts a line in the place of each
result; what the calls were given stays, such as the text of a file that was
written. A case holds at most 256 KB of both, and `case` says how many of the
oldest results it replaced.

A history can also hold tool calls and what they returned:

```json
{"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "name": "read_file", "arguments": {"path": "a.txt"}}]}
{"role": "tool", "tool_call_id": "call_1", "content": "the answer is 42"}
```

`eval` sends them to the model as they are. The results of a message's
calls follow it directly, one for each call. Otherwise the dataset is not read, and
the error names the line. The job need not have the tools: `eval` names the
ones it lacks before the trials, and the model reads what they returned and
cannot call them. A history that does not fit the model's context window is
shortened as a chat's is. `results.json` marks such a trial with
`history_shortened`, and the report counts them.

`eval chat` runs such cases as the chat would: with the chat's system prompt
(`default_system_prompt` under `[cli]`, or the built-in one) and every tool.
If your configuration has a job named `chat`, that job runs instead. These
things differ from the chat the turn came from:

- Nobody is there to approve a tool. As with any job, a tool that can change
  something is refused unless `--approval auto` or your `[tool_policy]`
  allows it.
- The files are as they are now. A case does not hold the state of the
  workspace at the time of the turn.
- `case` and `/case` make no case yet of a turn that came after tool calls,
  because what those returned can be whole files, and a dataset is shared.
  They say so.
- The project's facts are told only with `--memory`.
- The model is not told today's date, as a chat is, unless you pass
  `--date`.
- `web_search` is not offered, as for any job that does not name it: what a
  search returns changes from day to day. `case` says so when the turn
  searched. To run such cases with search, define `[jobs.chat]` with a
  `tools` list that names `web_search`; that job then runs in place of the
  built-in one.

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
acton-ai session list                  # List all sessions, each with its project
acton-ai session show work             # Session metadata + recent messages
acton-ai session delete work --force   # Delete session, history, turn and run records, and typed messages
```

## Heartbeat

Use a timer or cron to run `acton-ai heartbeat`. Each invocation checks stored entries for due tasks and prints a JSON activity report.

```bash
# Run all due heartbeat entries
acton-ai heartbeat

# Run entries for a specific session only
acton-ai heartbeat --session main
```

An entry's prompt holds the latest messages of its session and goes to your default provider. When that is not where the chat is known to have been answered until now, the entry is not run and nothing is sent. Its `error` in the report says so, the other entries go on, and it stays due. The same holds under `serve`. To agree, name the provider for the run, as in `acton-ai --provider NAME heartbeat`, or [open the chat](#change-to-another-chat), say yes there and send a message.

## Serve and tick

`acton-ai heartbeat` starts a whole process for each wake-up. `acton-ai serve` stays resident and runs one heartbeat pass each time a tick arrives on its introspection socket. Point the timer at `acton-ai tick` instead of a new run.

If you already run `acton-ai heartbeat` from a timer or cron, remove that job when you move to `serve`. With both in place, an entry can run twice: once in the resident process and once in the one-shot run.

Give each `serve` process its own `--tick-journal`. A second process pointed at a journal that is in use refuses to start. On Windows the claim is a `<journal>.lock` file beside the journal.

```bash
# Long-lived process; needs [introspection] socket_path in the config
acton-ai serve --tick-journal /var/lib/acton-ai/ticks.jsonl

# From the timer
acton-ai tick
```

If `acton-ai tick` reports that the clock did not answer in time, the tick may still have been recorded. Check the journal before sending another.

A tick carries no timestamp. The process stamps it with its own clock, numbers it, and appends it to the journal before any work starts, so a socket client can wake the process but cannot set its time. Each pass runs what was due at the tick's time and records that time as each entry's `last_run`. Ticks that queue behind a long pass fold into the latest one. A paused process still records ticks and defers the work. A draining one starts no more passes and exits.

The journal holds one JSON object per line, numbered with no gaps:

```json
{"seq":1,"at":"2026-09-23T03:00:00.000000Z","kind":"tick","origin":"socket"}
```

A runtime built with a driven time source can replay a journal: time then moves only to the recorded tick times. See `acton_ai::clock`.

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
--workspace DIR Confine file and shell tools to DIR (default: current directory)
--approval MODE ask, auto or deny for tools that can change something
--trust-project-config  Accept every setting of ./acton-ai.toml for this run
-v / -vv / -vvv Increase verbosity
-q             Suppress stderr output
```

## When a run fails

The exit code says what kind of failure it was, so a script can tell a run
the agent failed from one that never got a fair try.

| Code | `kind` | Meaning |
|---|---|---|
| 0 | | The run finished. |
| 1 | `runtime` | A failure that is none of the others. |
| 2 | | The command line was not understood. |
| 3 | `audit_chain_broken` | `audit verify` found the trail altered. |
| 4 | `configuration` | The config or the request is wrong: no provider, a bad config file, an unknown job or session, no input. Running it again fails the same way. |
| 5 | `provider` | The model provider could not be reached or failed. Running it again may work. From `eval`: the bar was missed, and provider failures or a grader that could not judge can account for it. |
| 6 | `limit_reached` | The run was stopped at its tool round limit or a spending cap, or `max_tokens` kept cutting off the tool calls the model had to make. |
| 7 | `no_answer` | The model finished without an answer: its last reply was empty and stayed empty when it was asked to answer, the job asked for a structured answer and got none, or its replies kept ending in the middle of a tool call for a reason other than `max_tokens`. |
| 8 | `eval_failed` | `eval` ran, and the pass rate missed the bar it was held to. From `project check` and `task check`: the project's command says that the work is not right. |
| 9 | `no_progress` | The run was stopped because the model kept repeating the same tool calls and getting the same results. |
| 10 | `sign_in_required` | A provider uses your ChatGPT plan and nobody is signed in, the sign-in ended while the run was going, or `login` did not finish. Run `acton-ai login chatgpt` at a terminal: only a person can fix this, in a browser. |
| 129 | `interrupted` | Closing the terminal ended the run. The command it was running was stopped with it. A run started with `nohup` goes on instead. |
| 130 | `interrupted` | Ctrl+C ended the run. The command it was running was stopped with it. `run-job` and `eval` first finish their records and results, which takes eight seconds at the most. A second Ctrl+C ends them at once. |

With `--json`, a failed run prints one JSON object on stdout in place of the
response. The same message still goes to stderr.

```json
{"schemaVersion":2,"error":{"kind":"provider","message":"LLM provider error: the request failed; see provider logs for details","exit_code":5}}
```

`hint` is added when there is a next step to suggest. A response has
`stop_reason` and no `error`, so check for `error` first.

A key the provider refused is named as that, with the provider it was sent
to: `LLM provider error: provider 'openai': the API key was refused; check
the key this provider is configured with`. The server's own message is in the
log line above it. The key itself is never printed.

### A run that repeats itself

A model that is stuck makes a call it has already made, gets the result it
has already had, and makes the call again. Left alone it does that until the
round limit. acton-ai stops it sooner, in `chat`, `run-job` and `eval`.

A round counts as a repeat when its tool calls and their arguments match a
round from the last six, and every result is the same as it was then. Any
round with a new call or a new result sets the count back to zero. Checking
on a build whose output moves, running the tests again after an edit, and
reading a file again after it changed are therefore never repeats.

| Repeats in a row | What happens |
|---|---|
| 1 | Nothing. |
| 2 to 5 | The model is told, at the end of the call's result, that nothing is changing, what to do instead, and how many repeats are left. |
| 6 | The run stops with exit code 9, `no_progress`. |

So a call made seven times running with the same result ends the run. Change
the limit under `[defaults]`:

```toml
[defaults]
max_repeated_rounds = 6   # 0 turns the check off
```

Raise it, or turn it off, for a tool that is meant to be called over and over
with the same arguments and that answers the same way each time, such as one
that presses a key. A model waiting on something slow should wait in one
longer call, and the note it is given says so.

A turn that gets somewhere has a limit too: 200 rounds of tool calls in a chat
and in the tasks of a project, and 10 in `run-job`, `eval`, `heartbeat` and
`serve`. When a chat or a task reaches it, what it did is kept, and it goes on
when you write to it. `/retry` does that as well. Change it with
`max_tool_rounds` under `[defaults]`, which counts for all of them, or with
`/settings rounds 400`. `eval chat` gives a kept turn as many rounds as the chat
does. A baseline made before version 0.45 had 10, so a case that failed there
only for want of rounds can pass now.

In `eval` results, a trial stopped for repeating itself has `error.kind` set to
`no_progress`. In the interactive chat the turn ends with the message and the
chat goes on.
