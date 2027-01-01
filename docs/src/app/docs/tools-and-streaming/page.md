---
title: Tools and Streaming
---

Register tools in Rust or select them in a job. The runtime filters their definitions before each model request and checks each call again before execution.

## How LLM tool calling works

1. The runtime sends the conversation and the permitted tool definitions to the model.
2. The model can request one or more tool calls with a `ToolUse` stop reason.
3. The runtime checks each call against the tool policy and returns the result or refusal to the model.
4. `PromptBuilder::collect()` repeats the loop until the model finishes or reaches the configured round limit.

Some OpenAI-compatible servers repeat `finish_reason` when they send usage at the end of a stream. The client finalizes the pending tool calls once and still records the trailing usage.

## Selecting tools for a job

This job can read a file and make one edit per turn. Save it in `acton-ai.toml` and set the model and URL to match your server.

```toml
default_provider = "local"

[providers.local]
type = "openai-compatible"
base_url = "http://localhost:8080/v1"
model = "my-model"

[jobs.edit-prose]
system_prompt = "Read the file and apply the requested edit once."
message_template = "{{input}}"
tools = ["read_file", "edit_file"]

[tool_policy]
allow = ["read_file", "edit_file"]
deny = ["bash"]

[tool_policy.per_turn_caps]
edit_file = 1
```

```bash
echo "Change teh to the in draft.txt" | acton-ai run-job edit-prose
```

| Job configuration | Tools selected before policy checks |
| --- | --- |
| Omit `tools` | All built-ins and configured skill and MCP tools |
| `tools = ["*"]` | All built-ins |
| `tools = []` | No executable tools |
| `tools = ["read_file", "list_skills", "mcp__docs__search"]` | Only those names, assuming the skill tools and MCP server are configured |

An unknown name stops the job before the first model request. Use exact names for individual tools in a job.

A [schema-checked job](/docs/upgrading-to-0-40#run-a-job-with-a-prompt-and-schema-on-disk) also has a `structured_output` tool for its final answer. Its arguments are the result. Even with `tools = []`, the model can supply that answer without gaining access to any executable tools.

When a separate program decides whether to apply the action, use a [proposal job](/docs/running-jobs#return-one-proposed-action). The model sees a list of native tools. Acton validates the selected arguments and returns `tool_call` without dispatching any tool.

Policy rules accept an exact name or a prefix ending in `*`, such as `mcp__docs__*`. If you omit `allow`, every selected tool is eligible. An empty `allow` list hides all tools. A matching `deny` rule always wins. These rules also filter definitions for tools registered in Rust.

Per-turn caps and `on_tool_approval` hooks run at execution time, so those tools stay visible if the static rules allow them. The runtime checks the rules again even if a model requests a tool it never saw.

## Registering tools with `.tool()`

The simplest way to add a tool is the `.tool()` method on `PromptBuilder`. You provide a name, description, JSON schema for the input, and an async closure that executes the tool:

```rust
use acton_ai::prelude::*;
use serde_json::json;

let response = runtime
    .prompt("What is 42 * 17?")
    .system("Use the calculator for math.")
    .tool(
        "calculator",
        "Evaluates mathematical expressions",
        json!({
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The math expression to evaluate"
                }
            },
            "required": ["expression"]
        }),
        |args| async move {
            let expr = args["expression"].as_str().unwrap_or("0");
            // Your calculation logic here
            Ok(json!({"result": expr}))
        },
    )
    .on_token(|t| print!("{t}"))
    .collect()
    .await?;
```

## Registering tools with `.with_tool()`

When you have a pre-built `ToolDefinition`, use `.with_tool()`:

```rust
let calculator = ToolDefinition::new(
    "calculator",
    "Evaluates mathematical expressions",
    json!({
        "type": "object",
        "properties": {
            "expression": { "type": "string" }
        },
        "required": ["expression"]
    }),
);

let response = runtime
    .prompt("What is 2 + 2?")
    .with_tool(calculator, |args| async move {
        let expr = args["expression"].as_str().unwrap_or("0");
        Ok(json!({"result": calculate(expr)}))
    })
    .collect()
    .await?;
```

## Tool result callbacks with `.with_tool_callback()`

To observe tool execution results (for logging, UI updates, or debugging), use `.with_tool_callback()`:

```rust
let response = runtime
    .prompt("What is 42 * 17?")
    .with_tool_callback(
        calculator_definition,
        |args| async move {
            let expr = args["expression"].as_str().unwrap_or("0");
            Ok(json!({"result": calculate(expr)}))
        },
        |result| {
            match result {
                Ok(value) => eprintln!("[Calculator returned: {value}]"),
                Err(e) => eprintln!("[Calculator error: {e}]"),
            }
        },
    )
    .collect()
    .await?;
```

The callback receives `Result<&serde_json::Value, &str>` -- either the successful JSON result or the error message.

## Returning images from a tool

A tool returns JSON, and the model reads it as text. A tool that takes a screenshot, renders a chart or reads a scanned page can return images as well. Build the result with `ToolOutput`:

```rust
use acton_ai::prelude::*;
use acton_ai::tools::ToolOutput;

let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("llava")
    .with_tool(screenshot_definition(), |_args| async move {
        let png: Vec<u8> = take_screenshot().await?;
        Ok(ToolOutput::text("The page after login:")
            .image(Image::from_bytes("image/png", &png))
            .into())
    })
    .launch()
    .await?;
```

The model sees the text and the image. With Anthropic the image is part of the tool result. The OpenAI format has no place for an image in a tool result, so the tool message carries the text and the image follows in a user message.

MCP tools need no changes. A server that returns an image in its content already uses this shape, and the image now reaches the model as an image. It was previously sent as base64 text.

A few rules apply:

- Inline images must be JPEG, PNG, GIF or WebP. An image of another type is left out and the model is told so in a line of text. The rest of the result is delivered.
- `response.tool_calls`, tool callbacks, checkpoints, the run record and the audit trail hold the result as the JSON the tool returned, with image data as base64.
- Each image counts as a flat 1,600 tokens toward the context window, like an image in a prompt. See [Images and limits](/docs/providers-and-configuration#images-and-limits).
- The model has to accept images. A text-only model answers with the provider's error.

`ToolOutput` produces a JSON array of blocks: `{"type":"text","text":"..."}` and `{"type":"image","data":"<base64>","mimeType":"image/png"}`. A tool that builds this array itself gets the same treatment. A result is read this way only when it is an array whose every element has a `type` and at least one is an image block. Any other result is sent as text, as before.

## Tool execution rounds and `max_tool_rounds()`

By default, the tool execution loop runs for up to **10 rounds**. Each round is one LLM call that may request tool executions. If the LLM keeps requesting tools beyond this limit, `collect()` returns an error.

An agent that works on files takes more. The chats of the `acton-ai` command and the tasks of a [project](/docs/upgrading-to-0-44) get **200** where nobody named a number. Give your own application the same with `tool_rounds_unless_set`, which leaves the last word to `max_tool_rounds` under `[defaults]` in the person's configuration:

```rust
use acton_ai::prompt::CHAT_MAX_TOOL_ROUNDS;

let runtime = ActonAI::builder()
    .app_name("my-chat")
    .from_config()?
    .tool_rounds_unless_set(CHAT_MAX_TOOL_ROUNDS)
    .launch()
    .await?;
```

```rust
// Allow up to 20 tool rounds for complex tasks
let response = runtime
    .prompt("Analyze this project structure")
    .tool("read_file", ...)
    .tool("list_directory", ...)
    .max_tool_rounds(20)
    .collect()
    .await?;

// Limit to 3 rounds for simple tasks
let response = runtime
    .prompt("Quick calculation")
    .tool("calculator", ...)
    .max_tool_rounds(3)
    .collect()
    .await?;
```

### When a turn repeats itself

A model that is stuck makes a call it has already made, gets the result it has already had, and makes the call again. Without a check it does that until `max_tool_rounds`. Acton AI watches for it and stops the turn sooner.

A round counts as a repeat when its tool calls and their arguments match a round from the last six, and every result is the same as it was then. Any round with a new call or a new result sets the count back to zero, so these are never repeats:

- checking on a build whose output moves,
- running the tests again after an edit, since the edit was new,
- reading a file again after it changed.

On the second repeat in a row the model is told, at the end of the call's result, that nothing is changing and how many repeats are left. On the sixth, `collect()` returns an error whose kind is `ActonAIErrorKind::NoProgress`.

```rust
let result = runtime
    .prompt("Fix the failing test")
    .use_builtins()
    .max_tool_rounds(100)
    .max_repeated_rounds(6) // the default; 0 turns the check off
    .collect()
    .await;

match result {
    Err(error) if error.is_no_progress() => { /* the model was stuck */ }
    Err(error) if error.is_tool_rounds_exceeded() => { /* it was still working */ }
    other => { /* ... */ }
}
```

Set it for every prompt with `ActonAIBuilder::max_repeated_rounds` or `max_repeated_rounds` under `[defaults]`. Raise it, or turn it off, for a tool that is meant to be called over and over with the same arguments and that answers the same way each time. `TurnLifecycle::RoundsRepeating` is broadcast each time the model is told, for a UI that wants to show it.

A turn that ends with an empty reply is handled in a similar way. The model is asked to answer, up to twice, and a turn that still says nothing fails with `ActonAIErrorKind::EmptyAnswer` instead of returning an empty `response.text`.

A reply can also reach its token limit in the middle of a tool call. That call does not run. The model is told so and asked for a shorter one, up to twice in a row, and then the turn fails with `ActonAIErrorKind::ToolCallCutOff`. Its `reached_limit` says whether the provider named the token limit as the reason. Raise `max_tokens` for a job whose calls are long, such as one that writes whole files.

{% callout type="note" title="Tool calls in CollectedResponse" %}
After `collect()` completes, `response.tool_calls` contains a `Vec<ExecutedToolCall>` with every tool call that was executed during the conversation, including the arguments passed and the results returned (or errors).
{% /callout %}

## Running tools in parallel

A model can ask for several tools in one answer. They run one after another, in the order the model asked, unless you say that a tool's calls may overlap:

```rust
/// Looks up the current price of a stock.
#[tool(parallel)]
async fn stock_price(symbol: String) -> Result<f64, ToolError> {
    // ...
}

// The same for a tool you describe by hand
let search = ToolDefinition::new("search", "Searches the catalogue.", schema).parallel();
```

Mark a tool that only reads, or whose calls cannot get in each other's way. If you implement `Tool` yourself, return `true` from `parallel()`.

Neighbouring calls to parallel tools overlap, up to eight at a time. Any other call waits for them to finish and then runs alone. For example, when the model asks for two reads, a write and another read, the two reads overlap, the write follows, and the last read sees what was written.

- **Results** reach the model, and `response.tool_calls`, in the order the model asked. Events and `on_result` callbacks arrive as each call finishes.
- **Approval** is asked for one call at a time. A call waits for the decision on the one before it, so per-turn caps hold.
- **A strict audit trail** turns this off. It promises that each entry is stored before the next tool runs.

Of the built-in tools, `read_file`, `list_directory`, `glob`, `grep`, `calculate` and `get_context_remaining` run in parallel. MCP tools run alone.

## Limiting how long a tool runs

A tool may run for as long as it needs unless you set a limit. Set one for the whole runtime with `tool_timeout()` on the builder, or with `tool_timeout_secs` under `[defaults]` in your config file.

```rust
use std::time::Duration;

let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen2.5:7b")
    .tool_timeout(Duration::from_secs(300))
    .launch()
    .await?;

// This prompt allows less. Duration::ZERO would lift the limit instead.
let response = runtime
    .prompt("Quick lookup")
    .tool("search", ...)
    .tool_timeout(Duration::from_secs(10))
    .collect()
    .await?;
```

A tool that runs out of time is stopped, and the model is told so it can try something else. Whatever the tool did before then stands. Time spent waiting for an `on_tool_approval` hook does not count.

A tool that blocks its thread cannot be stopped. The turn moves on without it, and the tool keeps running until it returns.

## Safe defaults in one call

The `acton-ai` command line is safe to point at a project because of three defaults: tools confined to a workspace, shell commands and file writes in a sandbox that starts there, and a yes from a person before a call that can change something. An application gets the same three, in the same order, from one builder call:

```rust
use acton_ai::prelude::*;
use acton_ai::safe_defaults::SafeDefaults;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Must be the first line of `main`. See below.
    acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
    tokio::runtime::Runtime::new()?.block_on(run())
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let config = acton_ai::config::load()?;
    let runtime = ActonAI::builder()
        .app_name("my-app")
        .with_safe_defaults(
            config,
            SafeDefaults::new("/path/to/project").ask(|call| async move {
                // Show the call to a person and wait for the answer.
                ApprovalDecision::Declined { words: None }
            }),
        )?
        .launch()
        .await?;
    Ok(())
}
```

{% callout type="warning" title="Call run_if_sandbox_child() first in main" %}
The sandbox runs each shell command and file write in a second copy of your program. `run_if_sandbox_child()` turns that copy into the one-shot sandbox child, and returns at once in the application itself. A program that never makes the call would start its whole application again for every sandboxed tool call, so `launch()` fails with a configuration error that names the call.
{% /callout %}

It applies the configuration, sets the workspace, turns on `safe_defaults::default_sandbox()` when the file has no `[sandbox]` section and no sandbox was set on the builder before (on Unix), and adds the built-in tools. Without `ask`, a call that can change something is refused and the model is told why. `approve_everything()` lets every call run, and `builtin_tools([...])` offers only the named tools.

Who is asked is settled at launch, from the tool policy that is in force. An `allow` list is approval in writing and takes the place of asking, whether it is in `[tool_policy]` or on a policy given to `.tool_policy(..)`. A builder policy replaces the file's section, so a list in the file that was replaced approves nothing. With a list in force the hook from `ask` is left out, also when it would have refused. An `approval = "deny"` under `[cli]` comes before the list all the same: every call that can change something is refused. A front end that wants the last word gives its hook to `.on_tool_approval(..)`, which is always installed and is asked about every call the list lets through. After launch, `runtime.approval_in_force()` says which applies (`Asked`, `ChangesRefused`, `Allowlist` or `NotAsked`), and `runtime.sandbox_config()` returns the sandbox in force, or `None`.

### A chat with a person

`with_safe_defaults` holds the tools to a folder. An application that a person works in has more to close, and `safe_start` does both. The `acton-ai` command starts every chat and job with it:

```rust
use acton_ai::approval::desk::Approvals;
use acton_ai::safe_defaults::SafeStart;

let approvals = Approvals::as_configured();
let runtime = ActonAI::builder()
    .app_name("my-app")
    .safe_start(
        config,
        SafeStart::new("/path/to/project")
            .ask_through(&approvals)
            .own_files("/home/dana/.local/share/my-app")
            .sign_in("/home/dana/.config/my-app/chatgpt"),
    )?
    .launch()
    .await?;

for notice in runtime.safeguards().notices {
    println!("{notice}");
}
```

| What | File tools | Shell commands |
|---|---|---|
| ChatGPT sign-ins: the ones `sign_in_folders()` lists and each `sign_in` | Closed | Closed by the sandbox on Linux. Elsewhere, or with the sandbox off, each command is asked about when the folder is inside the one the tools work in. |
| What the person agreed to, and each `own_files` | Closed | Can be read. Can be changed where the sandbox lets a command write. |
| The `config.toml` of `acton-ai` and its desktop app, and each `settings_file` | Can be read, can't be changed | The same |
| Each folder of `also_reads` | Can be read, can't be changed | The sandbox on Linux keeps them from changing it. Elsewhere, or with the sandbox off, only the question before a command does. |

- **Keep keys in the environment.** The model can read a configuration file, so name a key's variable with `api_key_env` instead of writing the key there.
- **`approval = "auto"`** in the file doesn't count unless you call `follow_auto()`. Until then the desk asks.
- **A job, an evaluation or a service** adds `unattended()`. The same folders are closed. With a person there, a sign-in that could still be made during the chat counts as if it were there already, because an "always" given now would outlive it. `unattended()` leaves that out.
- **A chat without tools** starts with `SafeStart::without_tools()`. It leaves out the file's sandbox, tool rules, MCP servers and skills.
- **`own_files` never closes the folder the tools work in.** A folder of yours that holds it stays open, and `safeguards().left_open` names it. The sign-ins, the answers and the settings in it stay closed to the file tools. Only the sign-ins are closed to a shell command, which can change the others there.
- **`also_reads(folder)`** lets the tools read a second folder, such as the repository of the client while the work is on the server. They take whole paths there. The model isn't told of the folder, so name it in your prompt. What is closed stays closed in it too: `.env` files, sign-ins and your `own_files`. A folder that isn't there at the launch is left out, and `safeguards().also_read` names the others.
- **`runtime.safeguards()`** says what came of it: what keeps a command in, whether every command is asked about, and which paths are closed. With a hook of your own from `ask`, look at `shell_each_time` and don't offer an "always" for the shell when it is set. The desk is told by itself.
- **`WorkFolder::of(folder)`** says whether a folder is the home folder, the root, or one a sign-in is kept in, so that you can ask before you give a model tools there.

Not covered: MCP servers and tools of your own, which run outside the sandbox, and the sign-in of another program built on this library that keeps it in a folder of its own.

### Asking about a call

The hook from `ask` is given every call. `acton_ai::approval` has the parts that are the same in a terminal and a window:

- `needs_approval(tool_name)` is false only for tools that read, compute, or talk to the runtime itself.
- `question_parts(&call)` returns every argument as a labelled field, the ones that say what the call does first, such as `command` and `path`. For a file edit or a file write it also returns the change as rows that are removed, added or kept. The texts are compared as the model sent them, and each row is then made safe to show: control characters, direction marks, characters with no width and tag characters are replaced with `�`. A long value keeps its start and its end and says how much is missing. `Change::whole` says whether the person saw every line. `Change::replaces_file` is set for a file write: the rows are the whole new content and whatever the file holds now goes, so say that beside the rows.
- `QuestionParts::showing` says whether that is all of the call: `All`, `Shortened`, or `TooLong { bytes }` for a call that cannot be shown in full at all. Refuse the last one before asking anyone: `too_long_to_ask(name, &arguments, &limits)` gives the reason to deny it with, and `None` for every other call.
- `call_parts(name, &arguments, extent, &limits)` gives the same parts for any call, waiting, finished or read back from a saved conversation. `Extent::Whole` gives all of it, and `Limits` says where `Extent::Short` cuts. What is cut is there as data too, in `Field::cut` and `ChangeRow::cut`, for an application with its own words for it.
- `Change::added` and `Change::removed` count the lines, those left out among them. `Change::looks_the_same` is set when a line that goes and a line that comes read the same on screen and differ in a tab, a space at the end or a line break.
- `headline(&arguments)` returns the argument that says what a call does, and `outcome(&arguments, success, summary, output)` what came of it: an exit code, lines added and removed, matches found. Both are data, and the words are yours.
- `ApprovalDecision::Declined { words }` is a person's no. With `words`, what they wrote with it, the model acts on that at once, and may come back to the same call later and ask again. Without, the same call is refused for the rest of the turn without asking.
- `refusal::not_approved` and `refusal::unavailable` are the sentences the command line gives the model when a call does not run. Use them as the reason of `ApprovalDecision::deny` so the model reacts the same in your application.

A call that was refused ends like any other, with `success: false`. `refused` on `LLMStreamToolResult` and `ToolEnded` says why as data: `Refused::Declined { words }` for a person's no, `DeclinedAlready` for the same call sent again after it, and `Other` for a rule, a mode or a limit. Draw your own words from it: `summary` is written for a log.

### The approval desk

A hook of your own has to queue the questions, remember an "always", and notice that a turn was cancelled. The approval desk does that. It is one actor for each runtime. It rules on every call by the approval mode and puts one question at a time to an actor of yours:

```rust
use acton_ai::approval::desk::Approvals;
use acton_ai::safe_defaults::SafeDefaults;

let approvals = Approvals::as_configured().never_unasked();
let runtime = ActonAI::builder()
    .app_name("my-app")
    .with_safe_defaults(
        config,
        SafeDefaults::new("/path/to/project").ask_through(&approvals),
    )?
    .launch()
    .await?;

let (open, leash) = tokio::sync::watch::channel(());
approvals.staff_while(&window, leash).await;
```

- **The mode** is `[cli] approval` from the configuration: `ask`, `auto` or `deny`. A change made with `runtime.change_settings(..)` counts for the calls that come after it. `Approvals::new(ApprovalRules::new(mode))` starts with a mode of the program's own instead.
- **Too long to read.** A call that needs a yes and has more than 200,000 bytes of arguments is refused without a question. `CallAnswered::by` is then `DecidedBy::TooLong`.
- **Stricter than the mode.** `never_unasked()` asks where the mode is `auto`. `ask_each_time(tool)` asks about every call of one tool, with no "always". Nothing makes the desk looser than the mode.
- **A plan first.** `guard(conversation.id(), Guard::PlanFirst)` holds one conversation, and the agents it starts, to looking around until the person has read a plan. Tools that only read go on running. File writes, saved facts and proposed settings are refused with `DecidedBy::PlanFirst`. Every other call that needs a yes, a shell command among them, is asked about each time, also under `auto`, for a listed tool and after an "always"; only `web_fetch` stays with the mode. Give the conversation the tool to show its plan with: `PresentPlan::install(builder)`. Its call arrives as a `Question` like any other, with the text under `plan`. A yes ends the hold and the work goes on in the same turn; a no with words tells the model what to change. `Guard::EachChange` refuses nothing and asks about every change: set it before the yes when the person wants to see each step. `GuardChanged` is broadcast when it changes, and `Question::guard` has it for your wording. Set `Guard::Nothing` when the conversation closes. `guard` returns `false` when there is no desk to hold the calls back. `Approvals::held_to` says what a conversation is held to. A conversation that goes on after going back is held to the same. A chat session does the rest for you: send it `GuardChat` and read `View::guard`. `input::PlanWords` reads what a person types for it (`/plan`, `/go`, `/go ask`), and `Guard::turned_over` and `Guard::after_a_yes` say what the conversation is held to next.
- **A question** arrives as a `Question` message. Its `invocation` says which conversation and which turn the call came from. Answer with `Answered::new(ticket, answer)` through the reply envelope. Add `.saying(words)` to a no when the person wrote why, or what to do instead: the model reads it, and the turn's record and the audit trail keep it. The desk takes out of it every key the runtime uses and the tokens of a ChatGPT sign-in, as they are at that moment. Take the question down when its `leash` closes: the turn was cancelled. You don't have to answer it. The desk drops it and asks the next one, and an answer that still comes for it changes nothing.
- **Nobody there.** `staff_while` names the actor that answers until `open` is dropped. Then the open question, the calls behind it and every later one are refused, and the model is told that nobody could be asked, not that the person said no.
- **Several conversations.** `staff_conversation(conversation.id(), &window, leash)` names who answers for one conversation and the agents it delegates to. Each conversation then has its own open question, and dropping `open` refuses the questions of that one only.
- **Who decided** each call is broadcast as `CallAnswered`, before the call runs. `words` has what the person said with a no.

"Always" covers one tool in the conversation it was said in, and `deny` takes back every "always". With a `[tool_policy] allow` list in force, the listed tools run without a question under `ask` and `auto`. Under `deny` they are refused too.

For a run with nobody to ask, use `Approvals::refusing_by_default(tools)`. Where the configuration names no mode, it refuses every call that can change something except those by `tools`, or by the allow list. A `deny` that the configuration names, or that you give to `Approvals::new`, refuses those as well.

## Built-in tools

acton-ai ships with a set of ready-to-use tools. Enable them at the builder level:

```rust
// Enable all built-in tools
let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen2.5:7b")
    .with_builtins()
    .launch()
    .await?;

// Enable only specific tools
let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen2.5:7b")
    .with_builtin_tools(&["read_file", "write_file", "glob", "bash"])
    .launch()
    .await?;
```

### Available built-in tools

| Tool | Description |
|---|---|
| `read_file` | Read file contents with line numbers |
| `write_file` | Write content to files |
| `edit_file` | Make targeted string replacements in files |
| `list_directory` | List directory contents with metadata |
| `glob` | Find files matching glob patterns |
| `grep` | Search file contents with regex |
| `bash` | Execute shell commands |
| `calculate` | Evaluate mathematical expressions |
| `web_fetch` | Fetch content from URLs |
| `web_search` | Search the web for titles, addresses and excerpts |
| `latest_release` | The latest release of a project on GitHub |
| `get_context_remaining` | Estimate how much room remains in the context window |
| `update_plan` | Record the task plan and its progress |

### Auto-builtins vs manual builtins

When you use `.with_builtins()` or `.with_builtin_tools()`, the tools are **automatically enabled on every prompt**. You do not need to call `.use_builtins()` on each prompt:

```rust
// Auto-builtins (default with .with_builtins())
runtime.prompt("List files in src/").collect().await?;
// Built-in tools are already available ^
```

If you want builtins available but not auto-enabled, use `.manual_builtins()`:

```rust
let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen2.5:7b")
    .with_builtins()
    .manual_builtins()   // Opt out of auto-enable
    .launch()
    .await?;

// Now you must explicitly enable builtins per-prompt
runtime.prompt("List files")
    .use_builtins()      // Required when manual_builtins() is set
    .collect()
    .await?;
```

This is useful when you only want tools on certain prompts (e.g., coding tasks but not simple Q&A).

## The three streaming layers

acton-ai offers three ways to handle streamed LLM responses, from simplest to most powerful:

### Layer 1: Closure callbacks (PromptBuilder)

The simplest approach. Set callbacks directly on the `PromptBuilder`:

```rust
runtime
    .prompt("Tell me a story")
    .on_start(|_ctx| eprintln!("Thinking..."))
    .on_token(|token| print!("{token}"))
    .on_end(|_ctx, reason| eprintln!("\n[Done: {reason:?}]"))
    .collect()
    .await?;
```

- `on_start(|ctx| ...)` receives the context at the start of each round. When `ctx.starts_over` is true, the round is in the place of one that broke off or failed, and the tokens since the last `on_start` are not part of the answer.
- `on_token(|token| ...)` receives each answer fragment. Provider reasoning stays separate.
- `on_end(|ctx, reason| ...)` receives the same context and the round's stop reason.

This is sufficient for most applications, including terminal UIs and web streaming.

### Layer 2: Token target (actor messages)

Send tokens to another actor as `StreamToken` messages. This is used internally by `Conversation::send_streaming()` and is useful when you need to process tokens in an actor context:

```rust
runtime
    .prompt("Tell me a story")
    .token_target(my_actor_handle)   // Forward tokens as StreamToken messages
    .collect()
    .await?;
```

The target actor must have a handler registered for `StreamToken`.

### Layer 3: StreamHandler trait (custom actors)

For full control, implement the `StreamHandler` trait on your own actor. This gives you access to actor state during streaming:

```rust
use acton_ai::prelude::*;

#[acton_actor]
struct WordCounter {
    buffer: String,
    word_count: usize,
}

impl StreamHandler for WordCounter {
    fn on_start(&mut self, correlation_id: &CorrelationId) {
        self.buffer.clear();
        self.word_count = 0;
    }

    fn on_token(&mut self, token: &str) {
        self.buffer.push_str(token);
        self.word_count += token.split_whitespace().count();
    }

    fn on_end(&mut self, reason: StopReason) -> StreamAction {
        println!("Received {} words", self.word_count);
        StreamAction::Complete
    }
}
```

The `StreamAction` return value controls what happens after the stream:

| Action | Behavior |
|---|---|
| `StreamAction::Continue` | Keep the actor alive for more streams |
| `StreamAction::Complete` | Signal completion to any waiters |
| `StreamAction::Stop` | Stop the actor |

{% callout type="note" title="When to use which layer" %}
**Layer 1 (closures)** is right for 90% of use cases. Use **Layer 2 (token_target)** when you need actor-to-actor token forwarding. Use **Layer 3 (StreamHandler)** when you need custom stateful stream processing with full actor lifecycle control.
{% /callout %}

## Under the hood: broadcast-based streaming

All streaming in acton-ai works through the actor message broker. The `LLMProvider` actor broadcasts four message types:

- `LLMStreamStart` -- Stream has started (contains correlation ID)
- `LLMStreamToken` -- A single token (contains correlation ID and token text)
- `LLMStreamToolCall` -- A tool call request from the LLM
- `LLMStreamEnd` -- Stream has ended (contains correlation ID and stop reason)

The runtime subscribes a single `StreamCollector` at launch. Before dispatch, `collect()` registers the current round by correlation ID. The collector routes events for each round to the matching prompt. The prompt future runs its own callbacks and forwards tokens to any configured target actor.

## Lifecycle and shutdown

The provider actor manages request admission and tracks ongoing HTTP requests. Calling `runtime.shutdown().await?` cancels outstanding provider HTTP work. If your application needs the final response, await the prompt before shutting down.

## Next steps

- [Providers and Configuration](/docs/providers-and-configuration) -- Configure LLM providers and rate limits
- [The Two API Levels](/docs/two-api-levels) -- Understand when to use the high-level vs low-level API
- [Conversation Management](/docs/conversation-management) -- Automatic multi-turn history management
