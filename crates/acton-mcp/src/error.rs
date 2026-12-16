//! Error types for MCP (Model Context Protocol) client operations.

use std::fmt;
use std::time::Duration;

/// Errors raised while talking to an MCP server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpError {
    /// The specific error that occurred.
    kind: Box<McpErrorKind>,
}

/// Specific MCP error cases.
///
/// Marked `#[non_exhaustive]` so new failure kinds can be added without
/// breaking downstream `match`es.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum McpErrorKind {
    /// The transport could not be established, or the MCP handshake failed.
    ConnectFailed {
        /// Configured name of the server.
        server: String,
        /// Why the connection failed.
        reason: String,
    },
    /// `tools/list` failed.
    ToolDiscoveryFailed {
        /// Configured name of the server.
        server: String,
        /// Why discovery failed.
        reason: String,
    },
    /// `tools/call` failed at the protocol or transport level.
    CallFailed {
        /// Configured name of the server.
        server: String,
        /// Remote (unprefixed) tool name.
        tool: String,
        /// Why the call failed.
        reason: String,
    },
    /// The server definition in configuration is not usable.
    InvalidConfig {
        /// Configured name of the server.
        server: String,
        /// What is wrong with it.
        reason: String,
    },
    /// A call exceeded its configured timeout.
    Timeout {
        /// Configured name of the server.
        server: String,
        /// Remote (unprefixed) tool name.
        tool: String,
        /// The deadline that elapsed.
        duration: Duration,
    },
    /// The server actor has no live connection right now.
    ///
    /// Produced when a tool call arrives while the connection is being
    /// (re-)established — for example in the window between a supervised
    /// restart and the restarted incarnation completing its handshake.
    NotConnected {
        /// Configured name of the server.
        server: String,
    },
    /// Discovery failed on an Events connection.
    EventDiscovery {
        /// Configured name of the server.
        server: String,
        /// Safe failure category, without the peer's message or headers.
        error: crate::EventError,
    },
}

impl McpError {
    /// Creates a new error with the given kind.
    #[must_use]
    pub fn new(kind: McpErrorKind) -> Self {
        Self {
            kind: Box::new(kind),
        }
    }

    /// Returns a reference to the error kind.
    #[must_use]
    pub fn kind(&self) -> &McpErrorKind {
        &self.kind
    }

    /// Creates a connect-failed error.
    #[must_use]
    pub fn connect_failed(server: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::new(McpErrorKind::ConnectFailed {
            server: server.into(),
            reason: reason.into(),
        })
    }

    /// Creates a tool-discovery-failed error.
    #[must_use]
    pub fn tool_discovery_failed(server: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::new(McpErrorKind::ToolDiscoveryFailed {
            server: server.into(),
            reason: reason.into(),
        })
    }

    /// Creates a call-failed error.
    #[must_use]
    pub fn call_failed(
        server: impl Into<String>,
        tool: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self::new(McpErrorKind::CallFailed {
            server: server.into(),
            tool: tool.into(),
            reason: reason.into(),
        })
    }

    /// Creates an invalid-config error.
    #[must_use]
    pub fn invalid_config(server: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::new(McpErrorKind::InvalidConfig {
            server: server.into(),
            reason: reason.into(),
        })
    }

    /// Creates a timeout error.
    #[must_use]
    pub fn timeout(server: impl Into<String>, tool: impl Into<String>, duration: Duration) -> Self {
        Self::new(McpErrorKind::Timeout {
            server: server.into(),
            tool: tool.into(),
            duration,
        })
    }

    /// Creates a not-connected error.
    #[must_use]
    pub fn not_connected(server: impl Into<String>) -> Self {
        Self::new(McpErrorKind::NotConnected {
            server: server.into(),
        })
    }

    /// The configured name of the server this error concerns.
    #[must_use]
    pub fn server(&self) -> &str {
        match self.kind.as_ref() {
            McpErrorKind::EventDiscovery { server, .. }
            | McpErrorKind::ConnectFailed { server, .. }
            | McpErrorKind::ToolDiscoveryFailed { server, .. }
            | McpErrorKind::CallFailed { server, .. }
            | McpErrorKind::InvalidConfig { server, .. }
            | McpErrorKind::Timeout { server, .. }
            | McpErrorKind::NotConnected { server } => server,
        }
    }

    /// Returns true when the error means the connection is unusable and the
    /// owning actor should be recycled by its supervisor.
    ///
    /// A protocol-level `CallFailed` from a live connection is *not* fatal —
    /// only losing the connection is.
    #[must_use]
    pub fn is_connection_fatal(&self) -> bool {
        matches!(
            self.kind.as_ref(),
            McpErrorKind::EventDiscovery { .. }
                | McpErrorKind::ConnectFailed { .. }
                | McpErrorKind::NotConnected { .. }
        )
    }
}

impl fmt::Display for McpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind.as_ref() {
            McpErrorKind::EventDiscovery { server, error } => {
                write!(f, "MCP server '{server}' event discovery failed: {error}")
            }
            McpErrorKind::ConnectFailed { server, reason } => {
                write!(f, "MCP server '{server}' failed to connect: {reason}")
            }
            McpErrorKind::ToolDiscoveryFailed { server, reason } => {
                write!(f, "MCP server '{server}' tool discovery failed: {reason}")
            }
            McpErrorKind::CallFailed {
                server,
                tool,
                reason,
            } => {
                write!(f, "MCP server '{server}' tool '{tool}' failed: {reason}")
            }
            McpErrorKind::InvalidConfig { server, reason } => {
                write!(f, "invalid MCP server configuration '{server}': {reason}")
            }
            McpErrorKind::Timeout {
                server,
                tool,
                duration,
            } => {
                write!(
                    f,
                    "MCP server '{server}' tool '{tool}' timed out after {} seconds",
                    duration.as_secs()
                )
            }
            McpErrorKind::NotConnected { server } => {
                write!(
                    f,
                    "MCP server '{server}' is not connected; the connection is being re-established"
                )
            }
        }
    }
}

impl std::error::Error for McpError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connect_failed_display_names_the_server() {
        let err = McpError::connect_failed("filesystem", "spawn failed: no such file");
        let message = err.to_string();
        assert!(message.contains("filesystem"));
        assert!(message.contains("no such file"));
    }

    #[test]
    fn call_failed_display_names_tool_and_server() {
        let err = McpError::call_failed("linear", "create_issue", "transport closed");
        let message = err.to_string();
        assert!(message.contains("linear"));
        assert!(message.contains("create_issue"));
        assert!(message.contains("transport closed"));
    }

    #[test]
    fn timeout_display_mentions_seconds() {
        let err = McpError::timeout("fs", "read", Duration::from_secs(45));
        assert!(err.to_string().contains("45"));
    }

    #[test]
    fn server_accessor_covers_every_kind() {
        assert_eq!(McpError::connect_failed("a", "x").server(), "a");
        assert_eq!(McpError::tool_discovery_failed("b", "x").server(), "b");
        assert_eq!(McpError::call_failed("c", "t", "x").server(), "c");
        assert_eq!(McpError::invalid_config("d", "x").server(), "d");
        assert_eq!(
            McpError::timeout("e", "t", Duration::from_secs(1)).server(),
            "e"
        );
        assert_eq!(McpError::not_connected("f").server(), "f");
    }

    #[test]
    fn only_connection_loss_is_fatal() {
        assert!(McpError::connect_failed("a", "x").is_connection_fatal());
        assert!(McpError::not_connected("a").is_connection_fatal());
        assert!(!McpError::call_failed("a", "t", "x").is_connection_fatal());
        assert!(!McpError::invalid_config("a", "x").is_connection_fatal());
    }
}
