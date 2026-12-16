# acton-mcp

Connect to Model Context Protocol servers from a Tokio application. Choose a
stdio child process or a streamable HTTP endpoint. Each call to `connect`
opens a fresh session and reads the configured bearer token from the environment
again. Use `with_client` to set the application's identity and capabilities.

```rust,no_run
use acton_mcp::{ConfigConnector, McpConnector, McpServerConfig};

async fn list_tools() -> Result<(), Box<dyn std::error::Error>> {
    let config = McpServerConfig::http("https://example.org/mcp")
        .with_auth_token_env("MCP_TOKEN");
    let connector = ConfigConnector::new("catalog", config);
    let session = connector.connect().await?;
    let tools = session.list_all_tools().await?;
    println!("{} tools available", tools.len());
    session.cancel().await?;
    Ok(())
}
```

The caller owns the returned rmcp session, reconnection policy, tool filtering
and call deadlines. Treat transport plans as sensitive because they may contain
credentials or environment variables. Only use trusted commands for stdio.

The default `tls` feature supports HTTPS using rmcp's reqwest backend.
To supply your own rustls provider, disable default features, enable
`tls-custom` and install the provider before connecting. With both features
disabled, use stdio or plain HTTP.

## Event subscriptions

This crate implements the client side of
[SEP-3415](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/seps/3415-events-extension.md)
on released `rmcp`. With subscriptions configured, the connector requests
MCP 2026-07-28 via `server/discover`. The peer must advertise
`io.modelcontextprotocol/events`. No `events/*` call is made without that
capability. Servers without subscriptions retain the usual tool handshake.

Use `ConfigConnector::with_event_discovery()` to negotiate Events without
subscribing. Pass `service.peer()` to `acton_mcp::events::list_events` to get
names, argument and payload schemas, and delivery modes across all pages.
Choose trusted subscriptions explicitly. Servers can designate arguments for
HTTP routing with `x-mcp-header`, so keep credentials out of arguments.

```rust,no_run
use acton_mcp::{ConfigConnector, EventSubscription, EventUpdate, McpConnector, McpServerConfig};

async fn watch() -> Result<(), Box<dyn std::error::Error>> {
    let config = McpServerConfig::stdio("tracker-mcp")
        .with_event("issues", EventSubscription::new("issue.opened"));
    let connector = ConfigConnector::new("tracker", config);
    let service = connector.connect().await?;
    let plan = connector.events().ok_or("missing subscriptions")?;
    let mut running = plan.start(&service, |event| async move {
        match event.update {
            EventUpdate::Occurrence(_) => println!("Received {}", event.name),
            EventUpdate::Gap => eprintln!("Reconcile with the event source"),
            EventUpdate::Error { error, .. } => eprintln!("{error}"),
            _ => return false,
        }
        true // Return true only after accepting the update.
    }).await?;
    let failure = running.failure().await;
    running.shutdown().await;
    service.cancel().await?;
    if let Some(error) = failure { return Err(error.into()); }
    Ok(())
}
```

`start` activates all configured subscriptions. Failure to activate one
closes the others. The callback receives updates in order within a
subscription and may run concurrently across subscriptions. A `false` result
ends that subscription without acknowledging the update. `failure()` reports
the first worker to stop with an error. Other workers continue until you call
`shutdown()`. Call it before cancelling the MCP service to cancel push streams
and unregister webhooks. Reuse the connector across reconnects.

| Mode | Behavior |
| --- | --- |
| `auto` | Prefer push if advertised, otherwise poll. Webhooks require explicit configuration. |
| `poll` | Drain a backlog immediately. Once caught up, wait for the larger of `nextPollMs` and `poll_floor_ms` (default 1000). Set `max_events` to suggest a page size. |
| `push` | Open one `events/stream` per subscription. Resume from the last cursor after three missed heartbeat intervals. |
| `webhook` | Register and refresh a signed callback. Set `WebhookConfig::ttl_ms` to suggest a lifetime. The grant determines the renewal deadline. |

### Replay and delivery

A new subscription starts at the current position. The client advances a
poll page only after every occurrence has been accepted. Heartbeats and
webhook grants can also advance the checkpoint. Set `max_age_ms` to bound
replay. A gap means the server skipped history. Reconcile against authoritative
state if needed. Missing or null cursors clear the saved position, so a
source without replay can lose events during an interruption.

By default the connector retains cursors in memory. To resume after process
exit, give each subscription a unique `cursor_file` in an existing private
directory. A checkpoint for a different endpoint, alias, name or argument
set fails closed. Use separate files for different principals. A bounded
in-memory history suppresses recent duplicates. Use the subscription identity
and `event_id` as an idempotency key for durable side effects.

### Signed webhooks

Call `EventSubscription::with_webhook` with a public HTTPS `url` and a
distinct loopback `listen` address for each subscription. Terminate TLS at
a reverse proxy and forward the original POST path, headers and body unchanged.
Use an authenticated MCP server. For HTTP registration, set `auth_token_env`
and use HTTPS (plain HTTP is allowed on loopback). A trusted stdio server
must provide its own principal.

The receiver generates a new 32-byte secret per registration session. It
checks Standard Webhooks v1 HMAC-SHA256 signatures over the original bytes,
enforces a five-minute timestamp window and verifies the subscription ID.
It echoes signed verification challenges, returns 503 for premature delivery
and waits for host acceptance before acknowledging an event. Payloads above
256 KiB are rejected. Treat all data as untrusted and protect logs, checkpoints
and event stores accordingly.
