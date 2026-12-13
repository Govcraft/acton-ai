//! Adapt the standalone process sandbox to Acton-AI's tool interface.

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::config::ProcessSandboxConfig;
use crate::tools::sandbox::traits::{Sandbox, SandboxExecutionFuture};

/// Run built-in tool invocations in a fresh child process.
#[derive(Debug)]
pub struct ProcessSandbox(acton_sandbox::ProcessSandbox);

impl ProcessSandbox {
    /// Use an executable that dispatches Acton-AI sandbox requests at startup.
    #[must_use]
    pub fn new(exe: PathBuf, config: ProcessSandboxConfig) -> Self {
        Self(acton_sandbox::ProcessSandbox::new(exe, config.into()))
    }
}

impl Sandbox for ProcessSandbox {
    fn execute(&self, code: &str, args: Value) -> SandboxExecutionFuture {
        self.execute_in(None, code, args)
    }

    fn execute_in(&self, root: Option<&Path>, code: &str, args: Value) -> SandboxExecutionFuture {
        let operation = self.0.execute_in(root, code, args);
        Box::pin(async move { operation.await.map_err(Into::into) })
    }

    fn destroy(&mut self) {
        self.0.destroy();
    }

    fn is_alive(&self) -> bool {
        self.0.is_alive()
    }
}
