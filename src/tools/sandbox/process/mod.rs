//! Acton-AI tool adapters for [`acton_sandbox`].
//!
//! [`factory`] creates reusable [`ProcessSandbox`] handles. Each request
//! launches a child via the shared [`protocol`]. The [`runner`] selects
//! and executes one of the supported built-in tools.

pub mod config;
pub mod factory;
pub use acton_sandbox::protocol;
pub mod runner;
pub mod sandbox;

/// Apply the configured OS policy in a child process.
pub mod hardening {
    use super::config::ProcessSandboxConfig;
    use crate::tools::ToolError;

    /// Install the host application's sandbox policy on this thread.
    ///
    /// # Errors
    ///
    /// Returns a tool error when the requested policy cannot be enforced.
    pub fn apply(cfg: &ProcessSandboxConfig) -> Result<(), ToolError> {
        acton_sandbox::hardening::apply(&cfg.clone().into()).map_err(Into::into)
    }
}

impl From<acton_sandbox::SandboxError> for crate::tools::ToolError {
    fn from(error: acton_sandbox::SandboxError) -> Self {
        Self::sandbox_error(error.into_message())
    }
}

pub use config::{HardeningMode, ProcessSandboxConfig};
pub use factory::ProcessSandboxFactory;
pub use protocol::{Request, Response};
pub use sandbox::ProcessSandbox;
