# MCP tools and event subscriptions

Acton AI is a Model Context Protocol (MCP) client. Tools from external servers appear as `mcp__{server}__{tool}`. A [tool policy](tools.md#tool-approval-policy) can restrict which ones a model sees or calls.

## Connect to a server

Each `acton-ai.toml` entry needs either a `command` for a local process or a `url` for Streamable HTTP. These examples assume you have a local `docs-server` executable or a tracker that accepts a bearer token. Replace the sample names and addresses with your own.

```toml
[mcp_servers.docs]
command = "docs-server"
args = ["--stdio"]
env = { RUST_LOG = "info" }
tool_timeout_secs = 60
enabled_tools = ["search"]

[mcp_servers.tracker]
url = "https://tracker.example.org/mcp"
auth_token_env = "TRACKER_TOKEN"
```

### What a local server is given

A local server is a program, and it starts with the environment `acton-ai` was started in, with one exception. It is not given a variable that holds one of the runtime's own keys: a provider's API key or the web search key. Shell commands the model runs are denied the same variables. The variables are found by their value, so a key exported under two names is kept back under both.

A server that needs one of those variables asks for it by name:

```toml
[mcp_servers.docs]
command = "docs-server"
inherit_env = ["OPENAI_API_KEY"]
```

A variable set in the entry's `env` table is always given, with the value set there. Most servers need none of those variables, so nothing is printed when one is kept back. When such a server does not start, or its first tool call fails, the error ends with a sentence that names the server, the variable and the `inherit_env` line that gives it back. A server that is restarted is started the same way. The launch also writes that sentence to the log at info level, once per server. In Rust, read it with `ActonAI::mcp_launch_notices("docs")`, or take it as `LaunchEvent::McpNotice` from a `launch_reporter`.

This covers only the runtime's keys. Any other secret in your environment still reaches a local server, so start `acton-ai` without the ones a server should not have.

Use `cwd` to set a local server's working directory. The allowlist takes the server's original tool names. The agent sees `mcp__docs__search` for the first entry.

In Rust, a builder entry takes precedence over a config entry with the same server name.

```rust
use acton_ai::prelude::*;

let runtime = ActonAI::builder()
    .app_name("my-app")
    .ollama("qwen3:4b-instruct")
    .with_mcp_server(
        "docs",
        McpServerConfig::stdio("docs-server")
            .with_args(["--stdio"])
            .with_enabled_tools(["search"]),
    )
    .launch()
    .await?;

let response = runtime.prompt("Search the docs for refunds.").collect().await?;
runtime.shutdown().await?;
```

To show which server a tool belongs to, ask `McpTools::origin` instead of taking the name apart. Characters that a provider does not allow are replaced in the name, and a server's name can itself hold `__`.

```rust
if let Some(origin) = runtime.mcp().and_then(|mcp| mcp.origin("mcp__docs__search")) {
    println!("{} on {}", origin.tool, origin.server); // search on docs
}
```

A supervised actor owns each connection. If the server process exits or the transport drops, a call in progress can fail. The supervisor restarts the actor and the actor reconnects. Later calls resolve the current actor. Call `shutdown()` to close the sessions and stop child processes.

### When a server does not start

`run-job`, `eval`, `heartbeat`, `serve` and a chat given its message by a flag or a pipe stop with an error that names the server: their result would otherwise depend on what happened to be up. An interactive `chat` opens without the server and says so above its banner:

```text
Left out: MCP server 'docs' failed to connect: failed to spawn 'docs-server': No such file or directory (os error 2)
```

The servers start side by side. One that takes longer than 30 seconds is left out too, and its program is ended. A server left out is tried again the next time you start a chat. A `[skills]` path that is missing is treated the same way.

In Rust, a launch fails unless you call `start_without_what_failed()` on the builder. Each failure then comes to your `launch_reporter` as `LaunchEvent::McpServerFailed` or `LaunchEvent::SkillPathFailed`. Read them later with `McpTools::failed` and `SkillRegistry::skipped`. The second also lists single files that are no valid skill, which never fail a launch.

## Receive MCP events

Replace the tracker entry above with this one if your server advertises the
[SEP-3415 Events extension](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/seps/3415-events-extension.md).
Use the exact event name and arguments from its `events/list` catalog.
Event subscriptions opt that server into MCP 2026-07-28 discovery. Existing
tool-only entries keep their original handshake.

```toml
[mcp_servers.tracker]
url = "https://tracker.example.org/mcp"
auth_token_env = "TRACKER_TOKEN"
enabled_tools = []  # receive events only

[mcp_servers.tracker.events.issues]
name = "issue.opened"
arguments = { project = "docs" }
mode = "auto"
cursor_file = "./issues.cursor"
```

Register the callback **before launch** to receive the first batch. The
builder can also configure the same subscription directly.

```rust
use acton_ai::prelude::*;

let mut issues = EventSubscription::new("issue.opened");
issues.arguments.insert("project".into(), "docs".into());
issues.cursor_file = Some("./issues.cursor".into());
let ai = ActonAI::builder()
    .app_name("tracker")
    .ollama("qwen3:4b-instruct")
    .with_mcp_server("tracker", McpServerConfig::http("https://tracker.example.org/mcp")
        .with_auth_token_env("TRACKER_TOKEN")
        .with_enabled_tools(Vec::<String>::new())
        .with_event("issues", issues))
    .on_mcp_event(|event| match event.update {
        EventUpdate::Occurrence(issue) => println!("New issue event {}", issue.event_id),
        EventUpdate::Gap => eprintln!("Reconcile issues against the tracker"),
        EventUpdate::Error { error, .. } => eprintln!("Tracker error {error}"),
        _ => {}
    })
    .launch()
    .await?;
// Run the application, then release the subscriptions and connections.
ai.shutdown().await?;
```

Actors can also subscribe to `McpEvent` through the broker. Delivery advances
the cursor when the broker finishes forwarding to subscriber inboxes.
The broker does not retain earlier broadcasts for subscribers that join
later. Keep callbacks short. Treat payloads as untrusted data and decide explicitly
which fields to use in prompts or actions. Acton AI never invokes a tool
or sends a prompt just because an event arrived.

Use `auto` to prefer push and fall back to polling, or require `push` or
`poll`. For a signed webhook, use `mode = "webhook"` and add the following
table. Forward HTTPS POSTs to the indicated private port without changing
the path, headers or raw body.

```toml
[mcp_servers.tracker.events.issues.webhook]
url = "https://hooks.example.org/issues"
listen = "127.0.0.1:9081"
ttl_ms = 3600000
```

Cursor files are optional. Use a separate file for each subscription you
want to resume across process restarts. Give each webhook its own callback
route and loopback port. See the
[client guide](../../crates/acton-mcp/README.md#event-subscriptions) for replay,
authentication and delivery guarantees.
