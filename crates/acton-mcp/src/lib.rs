#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod config;
mod connector;
mod error;
pub mod events;
mod reason;

pub use events::{
    EventDescriptor, EventError, EventMode, EventOccurrence, EventPlan, EventSubscription,
    EventUpdate, McpEvent, RunningEvents, WebhookConfig,
};

pub use config::{McpServerConfig, DEFAULT_MCP_TOOL_TIMEOUT_SECS};
pub use connector::{
    client_info, detached, plan_transport, validate_transport_shape, ConfigConnector,
    ConnectFuture, McpConnector, McpService, TransportPlan,
};
pub use error::{McpError, McpErrorKind};
pub use reason::why_request_failed;
