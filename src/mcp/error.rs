//! Adapt MCP failures to the framework and tool error types.
use crate::error::{ActonAIError, ActonAIErrorKind};
use crate::tools::ToolError;
pub use acton_mcp::{McpError, McpErrorKind};

impl From<McpError> for ActonAIError {
    fn from(err: McpError) -> Self {
        // The kind names the server as well. Once is enough.
        let named = format!("MCP server '{}' ", err.server());
        let said = err.to_string();
        Self::new(ActonAIErrorKind::Mcp {
            server: err.server().to_string(),
            reason: said.strip_prefix(&named).unwrap_or(&said).to_string(),
        })
    }
}

impl From<McpError> for ToolError {
    fn from(err: McpError) -> Self {
        match err.kind() {
            McpErrorKind::Timeout {
                tool,
                duration,
                server,
            } => Self::timeout(format!("mcp__{server}__{tool}"), *duration),
            _ => Self::execution_failed(format!("mcp:{}", err.server()), err.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ToolErrorKind;
    use std::time::Duration;

    #[test]
    fn converts_into_acton_ai_error() {
        let err: ActonAIError = McpError::connect_failed("fs", "boom").into();
        assert!(matches!(err.kind, ActonAIErrorKind::Mcp { .. }));
        assert!(err.to_string().contains("fs"));
    }

    #[test]
    fn timeout_converts_into_tool_timeout() {
        let err: ToolError = McpError::timeout("fs", "read", Duration::from_secs(3)).into();
        match err.kind() {
            ToolErrorKind::Timeout {
                tool_name,
                duration,
            } => {
                assert_eq!(tool_name, "mcp__fs__read");
                assert_eq!(*duration, Duration::from_secs(3));
            }
            other => panic!("expected timeout, got {other:?}"),
        }
    }

    #[test]
    fn other_errors_convert_into_tool_execution_failure() {
        let err: ToolError = McpError::call_failed("fs", "read", "nope").into();
        assert!(matches!(err.kind(), ToolErrorKind::ExecutionFailed { .. }));
    }
}
