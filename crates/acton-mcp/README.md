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
