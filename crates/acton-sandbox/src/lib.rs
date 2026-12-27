//! Run one operation per subprocess with a caller-supplied dispatcher.
//!
//! Call [`run_if_sandbox_child`] before initializing the application. The
//! child handles a single framed request, writes its response and exits.
//! A [`ProcessSandbox`] in the parent starts a new child for every request.
//! The child callback must reserve stdout for [`protocol`] frames.
//!
//! The default hardening mode is best effort. Linux builds with the
//! `sandbox-hardening` feature provide Landlock and seccomp. Unix builds
//! also apply resource limits. A working directory alone does not confine
//! file access. Callers must authorize operations and validate paths.

#![forbid(unsafe_code)]

mod command;
pub mod config;
#[cfg(target_os = "linux")]
pub mod hardening;
pub mod protocol;
pub mod runner;
mod sandbox;

/// Non-Linux stub so callers can invoke `hardening::apply(&cfg)` unconditionally.
#[cfg(not(target_os = "linux"))]
pub mod hardening {
    use super::config::ProcessSandboxConfig;
    use crate::SandboxError;

    /// No-op on non-Linux platforms.
    ///
    /// # Errors
    ///
    /// Never fails; returns [`Ok`] for API parity with the Linux implementation.
    pub fn apply(_cfg: &ProcessSandboxConfig) -> Result<(), SandboxError> {
        Ok(())
    }

    /// Whether this system can keep a process out of a folder: here, never.
    #[must_use]
    pub const fn system_confines() -> bool {
        false
    }
}

pub use command::{stop_all, RunningCommand};
pub use config::{resolved, HardeningMode, ProcessSandboxConfig};

pub use protocol::{Request, Response};
pub use runner::run_if_sandbox_child;
pub use sandbox::{Execution, ProcessSandbox};

/// Failure to configure, launch, or complete a sandbox operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxError(String);

impl SandboxError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// Returns the underlying diagnostic without the sandbox prefix.
    #[must_use]
    pub fn into_message(self) -> String {
        self.0
    }
}

impl std::fmt::Display for SandboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sandbox error: {}", self.0)
    }
}

impl std::error::Error for SandboxError {}
