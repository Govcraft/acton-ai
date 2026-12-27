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

    /// Negotiate [`crate::mcp::list_events`] before configuring subscriptions.
    #[must_use]
    pub fn with_event_discovery(self) -> Self {
        Self(self.0.with_event_discovery())
    }

    /// Share the connector across supervisor restarts.
    #[must_use]
    pub fn shared(self) -> Arc<dyn McpConnector> {
        Arc::new(self)
    }
}

impl McpConnector for ConfigConnector {
    fn events(&self) -> Option<&acton_mcp::EventPlan> {
        self.0.events()
    }

    fn server_name(&self) -> &str {
        self.0.server_name()
    }

    fn start_hint(&self) -> Option<String> {
        self.0.start_hint()
    }

    fn without_keys(&self, text: String) -> String {
        self.0.without_keys(text)
    }

    fn connect(&self) -> ConnectFuture {
        self.0.connect()
    }
}
