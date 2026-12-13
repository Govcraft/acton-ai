//! Connect to MCP servers using Acton-AI's application identity.
use crate::config::McpServerConfig;
pub use acton_mcp::{
    detached, plan_transport, validate_transport_shape, ConnectFuture, McpConnector, McpService,
    TransportPlan,
};
use rmcp::model::{ClientCapabilities, ClientConfig, Implementation};
use std::sync::Arc;

/// Identity presented by the Acton-AI host during MCP initialization.
#[must_use]
pub fn client_info() -> ClientConfig {
    ClientConfig::new(
        ClientCapabilities::default(),
        Implementation::new(env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")),
    )
}

/// A reusable connector that identifies the client as Acton-AI.
#[derive(Debug, Clone)]
pub struct ConfigConnector(acton_mcp::ConfigConnector);

impl ConfigConnector {
    /// Configure a server without opening a connection.
    #[must_use]
    pub fn new(server_name: impl Into<String>, config: McpServerConfig) -> Self {
        Self(acton_mcp::ConfigConnector::new(server_name, config).with_client(client_info()))
    }

    /// Share the connector across supervisor restarts.
    #[must_use]
    pub fn shared(self) -> Arc<dyn McpConnector> {
        Arc::new(self)
    }
}

impl McpConnector for ConfigConnector {
    fn server_name(&self) -> &str {
        self.0.server_name()
    }

    fn connect(&self) -> ConnectFuture {
        self.0.connect()
    }
}
