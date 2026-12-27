# Tool policies and audit logs

Start with the [Rust quickstart](../../README.md#give-an-agent-a-rust-function). The examples below use `acton_ai::prelude::*` inside an async application. Fragments that refer to `runtime` assume you've launched an `ActonAI` instance.

## Define a tool

The default `derive` feature enables `#[tool]`. The macro uses the function name for the tool name, the required doc comment for the description, and the parameter types for its JSON Schema. An `Option<T>` parameter is optional. You can still call the Rust function directly in tests.

Register a generated tool with `.add_tool(...)`. Calls normally run in sequence. Mark a tool `#[tool(parallel)]` to let its calls overlap. See [the macro example](../../examples/tool_macro.rs) and the [manual registration guide](https://govcraft.github.io/acton-ai/docs/tools-and-streaming) for alternatives.

## Built-in tools

Use `.with_builtin_tools(&["read_file", "glob"])` on the builder to select individual tools. `.with_builtins()` includes all of the following.

| Tool | Description |
|------|-------------|
| `read_file` | Read file contents with line numbers |
| `write_file` | Write content to files |
| `edit_file` | Make targeted string replacements |
| `list_directory` | List directory contents with metadata |
| `glob` | Find files matching glob patterns |
| `grep` | Search file contents with regex |
| `bash` | Execute shell commands |
| `calculate` | Evaluate mathematical expressions |
| `web_fetch` | Fetch content from URLs |
| `web_search` | Search the web for titles, addresses and excerpts |
| `latest_release` | The latest release of a project on GitHub |
| `get_context_remaining` | Estimate how much of the conversation context window remains |
| `update_plan` | Record the plan for the current task and its progress |

`web_search` is how a model finds something it has no address for. It returns `{query, provider, today, results: [{title, url, snippet, published, age?, page?, page_read?}]}`, and the model reads a result in full with `web_fetch`. `published` is `unknown` when the service gave no date, and `age` counts it from `today`. `domains` limits a search to named sites, and `newest` puts dated results newest first, as does a query that asks for the latest of something. With Tavily two results carry up to 1,800 characters of their page's own text as `page`. A search for the news or for today is limited to the last week. It asks Brave or Tavily when their key is in the environment, the service `[web_search]` names when there is one, and otherwise DuckDuckGo, which refuses programs after a few searches; see [Web search](cli.md#web-search). The model's queries are sent to that service.

`latest_release` takes `repository` as `owner/name` and returns `{repository, tag, title?, url, today, published, age?, notes?, notes_read, notice}` from GitHub's public API, without a key. For a project that only tags its versions it returns the highest stable tag instead, with `kind: "tag"` and a `note` that says so. It is the tool for "what is the latest version of X", where a search is often a release behind. It asks only `api.github.com`, runs without approval, and is left out when `[web_search] latest_release = false` or when the policy denies `web_fetch`; see [The latest release of a project](cli.md#the-latest-release-of-a-project).

`web_fetch` returns a page's main content without its menus, 20,000 characters at a time: `read` says `whole` or `part`, and `next_start` is the `start` for the next piece. It does not run JavaScript. An HTML page of 2,000 bytes or more that reduces to fewer than 200 readable characters comes back with `success: false`, `nearly_empty: true` and a `note` that says fetching it again will not help and not to answer as if the page had been read. So does one with fewer than 1,000 readable characters when they ask for JavaScript or are under a hundredth of the download. The result gives the address the request ended at as `url`, and of the response's headers only `content-type`, `last-modified`, `location` and `retry-after`.

`web_fetch` reaches only public addresses. A host that is, or whose name leads to, this machine, a private network or a cloud machine's metadata address is refused, and so is a redirect to one. Behind a proxy (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`) the proxy looks names up, so there only addresses and `localhost` names are refused, and the proxy has to refuse the rest.

`update_plan` records a complete plan as `{steps: [{title, status}], note?}`. Provide at least two steps and mark at most one as `in_progress`. The runtime broadcasts `PlanUpdated` for each valid change. Chat displays a checklist, and `CollectedResponse::plan` holds the final plan.

## Tool approval policy

Rules apply to built-ins, Rust functions, and [MCP tools](mcp.md). The runtime checks the denylist first, then the allowlist, then per-turn caps. Use exact names or a single trailing `*` to match a prefix. Static rules hide excluded definitions from the model. The runtime still checks every call.

```rust
use acton_ai::prelude::*;

let ai = ActonAI::builder()
    .ollama("qwen3:4b-instruct")
    .with_builtins()
    .tool_policy(
        ToolPolicy::new()
            .allow(["read_file", "write_file", "glob", "grep", "mcp__docs__*"])
            .deny(["bash"])
            .cap_per_turn("read_file", 20),
    )
    .on_tool_approval(|invocation: ToolInvocation| async move {
        if invocation.tool_name == "write_file" {
            ApprovalDecision::deny("writes need a change ticket")
        } else {
            ApprovalDecision::Approve
        }
    })
    .launch()
    .await?;
```

An approval hook runs after the rules admit a call. It can approve, deny with a reason, or replace arguments with `ApprovalDecision::approve_with(..)`. A denied call sends the reason back to the model as a tool result and the turn continues.

Set rules in `acton-ai.toml` if you prefer. A builder hook can work with file-based rules. Rules set on the builder override file-based rules.

```toml
[tool_policy]
allow = ["read_file", "write_file", "glob", "grep", "mcp__docs__*"]
deny = ["bash"]

[tool_policy.per_turn_caps]
read_file = 20
```

## Process sandbox

The [process sandbox](https://govcraft.github.io/acton-ai/docs/secure-tool-execution) runs designated tools in a subprocess. On Linux you can also restrict paths with Landlock and system calls with seccomp. Choose `enforce` to require hardening. Grant access only to the paths your tool needs.

```toml
[sandbox]
hardening = "besteffort"    # "off" | "besteffort" | "enforce"

[sandbox.limits]
max_execution_ms = 30000
max_memory_mb = 256

# Example paths for a tool installed under the user's home directory.
[sandbox.paths]
read_exec = ["~/.local/bin", "~/.local/share/uv"]
read_write = ["~/.cache/uv"]
```

See [the subprocess example](../../examples/process_sandbox.rs) for the Rust setup.

## Audit trail

Enable the audit log with `.audit_to(path)` or an `[audit]` section. The runtime records tool decisions, including refusals and failures.

```toml
[audit]
path = "/var/log/acton-ai/audit.jsonl"
user = "acct:alice"
redact_patterns = ["password", "token", "api_key", "authorization"]
```

Entries include user, turn and conversation identifiers, redacted arguments, a result summary and response size, decision details, and duration. Redaction checks key names for a case-insensitive substring and replaces the entire matching subtree. Setting `redact_patterns` replaces the defaults. Review unstructured inputs separately.

A single actor writes the trail. It takes an exclusive advisory lock, stores the `TrailId` in a sidecar such as `audit.jsonl.trail`, and chains entries using the previous entry's BLAKE3 hash. On restart it checks the trail identity and continues the chain. A second writer fails to start. Read-only verification can run while the writer is active.

```bash
acton-ai audit verify                                   # the configured trail
acton-ai audit verify --file /var/log/acton-ai/audit.jsonl
acton-ai audit verify --json                            # for a monitoring check
```

Verification exits with `0` for a valid chain or `3` for a break. The report identifies the first discrepancy and includes the trail identity as `trail_id` in JSON.

The default `best_effort` mode queues entries asynchronously. Add `durability = "strict"` to the same `[audit]` section to wait for each entry to sync to disk before proceeding. If an append fails or the audit guard cannot get a response, the runtime refuses tools that haven't been declared idempotent. Use `ActonAI::audit_health()` for counts, status, and the last error. A transition to degraded health broadcasts `AuditHealthChanged`.

## Project instructions

Inspect instruction sources before adding them to a prompt. From the nearest checkout root to the working directory, `AgentInstructions::discover` reads files named `AGENTS.md`, then the user-level `~/.agents/AGENTS.md`. Use `discover_with_root` to supply a workspace boundary.

A project file that links to a file outside the workspace root is not read, and no file larger than `instructions::MAX_INSTRUCTION_FILE_BYTES` (64 KiB) is. The user-level file may be a link to anywhere. `left_out()` names each file that is there and was not used, with the reason; the other files are still in `layers()`. Show those to the person: the project may be missing instructions it relies on.

```rust
use acton_ai::prelude::*;

let instructions = AgentInstructions::discover("./packages/api")?;

for layer in instructions.layers() {
    println!("{:?}: {}", layer.scope, layer.path.display());
}

let turn_start_context = instructions.context_fragment();

runtime
    .prompt("Review this change")
    .system(turn_start_context)
    .context_sources(instructions.context_sources())
    .collect()
    .await?;
```

`context_sources` adds each layer's scope, resolved path, and content hash to the audit entry. The entry omits the file contents. In a conversation, give them for each turn with `TurnOptions::context_sources`.

A project's instructions come from whoever wrote the project. To ask the person before they are used in a chat, start an `InstructionFiles` actor: it reads the files before each message and gives you only those the person agreed to ([how](../src/app/docs/upgrading-to-0-44/page.md#instruction-files)). For anything else, keep the answers with the `Agreements` actor yourself. An answer covers the path, the text, and where a linked file leads, so a change to any of them asks again.

```rust
use acton_ai::agreements::{Agreements, Answer, CheckAgreement, FileShown};

// A file the project cannot write to. Several programs may share it.
let agreements = Agreements::spawn(&mut actors, config_folder.join("agreed-instructions")).await;

let mut agreed = Vec::new();
for layer in instructions.layers() {
    let shown = FileShown::from(layer);
    let state = agreements.ask(CheckAgreement { shown }).await?.result?;
    if layer.scope == InstructionScope::User || state.answer() == Some(Answer::Use) {
        agreed.push(layer.path.clone());
    }
}
let instructions = instructions.keeping(|layer| agreed.contains(&layer.path));
```

A state without an answer is `NeverAsked` or `ChangedSince`, which has the earlier answer and its date. Show the layer's text, and `leads_to` when it is a link, then send `RecordAnswer`. The library supplies no wording. An interactive `acton-ai chat` asks this way; [its other commands use the files without asking](cli.md#project-instructions).

To record a refusal before a prompt starts, call `record_refused_turn` with the size of the rejected prompt.

```rust
let prompt = "Review this change";
let receipt = runtime
    .record_refused_turn(
        TurnId::new(),
        None,
        "seat_entitlement",
        "seat entitlement expired",
        prompt.len() as u64,
    )
    .await?;
```

## Structured output

Use `.extract::<T>()` to get a typed result. Derive `serde::Deserialize` and `schemars::JsonSchema` on the result type. The runtime exposes a `structured_output` tool whose arguments match that schema. Other tools can run first. When deserialization fails, the model gets up to two chances to correct the arguments. A final mismatch returns an extraction error.

Most models can be forced to make that call. The newest Claude models refuse it: Fable 5.1 and 5.2, Opus and Sonnet 5.5 and 5.6. On those, the runtime asks for the arguments as the reply itself, through Anthropic's structured outputs, and reads the reply as the call. Your code sees no difference. Three things are worth knowing:

- Anthropic takes only a part of JSON Schema. The runtime sends your schema in the form it accepts and tells the model the rest, such as a `minimum`, in the description. The answer is still checked against your own schema or type.
- Some types have no such form: a map with free keys, a field of any type, and a type that contains itself. The model is then offered the tool and decides for itself whether to call it. Use a list of key and value pairs in place of a map to be sure of an answer. The same happens when Anthropic answers that a schema is too complex: the request is sent once more, with the tool offered. Fewer optional fields and less nesting avoid it.
- Anthropic can report that a reply did not fit the schema. That reply is discarded and the request is sent again, up to twice. You pay for each reply.

Run `cargo run --example structured_output` with a suitable provider. The [complete example](../../examples/structured_output.rs) includes the types, provider setup, and extraction call.
