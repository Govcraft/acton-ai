//! Factory that produces [`ProcessSandbox`] instances pointing at a fixed
//! executable path.
//!
//! Most callers build one of these via [`ProcessSandboxFactory::new`], which
//! resolves [`std::env::current_exe`] once and caches it. Tests and advanced
//! consumers can inject an arbitrary binary with [`ProcessSandboxFactory::with_exe`]
//! (useful with `env!("CARGO_BIN_EXE_<name>")`).

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::config::ProcessSandboxConfig;
use super::sandbox::ProcessSandbox;
use crate::tools::error::ToolError;
use crate::tools::sandbox::traits::{Sandbox, SandboxFactory, SandboxFactoryFuture};

/// Factory for constructing [`ProcessSandbox`] instances.
///
/// Cloning is cheap: a factory holds only the resolved executable path and
/// the sandbox configuration.
#[derive(Debug, Clone)]
pub struct ProcessSandboxFactory {
    exe: PathBuf,
    config: ProcessSandboxConfig,
    /// Whether `exe` is the running program itself, which is a sandbox
    /// child only if its `main` makes the guard call.
    own_program: bool,
}

impl ProcessSandboxFactory {
    /// Builds a factory that re-execs the currently running binary.
    ///
    /// # Errors
    ///
    /// Returns a [`ToolError`] if:
    /// - [`std::env::current_exe`] fails (rare, but can happen in sandboxed
    ///   environments that hide `/proc/self/exe`),
    /// - the resolved path cannot be canonicalized (e.g. the binary was
    ///   deleted after launch),
    /// - the supplied configuration is invalid per
    ///   [`ProcessSandboxConfig::validate`].
    pub fn new(config: ProcessSandboxConfig) -> Result<Self, ToolError> {
        let exe = std::env::current_exe().map_err(|err| {
            ToolError::sandbox_error(format!("failed to resolve current_exe: {err}"))
        })?;
        let mut factory = Self::with_exe(exe, config)?;
        factory.own_program = true;
        Ok(factory)
    }

    /// Whether a sandbox made here would start the whole application
    /// again: the worker is the running program, and its `main` never
    /// called [`run_if_sandbox_child`](super::runner::run_if_sandbox_child).
    #[must_use]
    pub fn lacks_child_guard(&self) -> bool {
        self.own_program && !super::runner::child_guard_was_called()
    }

    /// Builds a factory that re-execs an arbitrary binary.
    ///
    /// Useful in tests: `env!("CARGO_BIN_EXE_acton-ai")` gives a guaranteed
    /// path to the crate's binary without consulting `current_exe`.
    ///
    /// # Errors
    ///
    /// Returns a [`ToolError`] if the path cannot be canonicalized or the
    /// configuration fails validation.
    pub fn with_exe(exe: PathBuf, config: ProcessSandboxConfig) -> Result<Self, ToolError> {
        config.validate()?;
        let exe = canonicalize(&exe)?;
        Ok(Self {
            exe,
            config,
            own_program: false,
        })
    }

    /// Runs `tool` in `root`, and stops what it leaves in the background.
    /// Dropping the future stops all of it.
    pub(crate) async fn run_to_the_end(
        &self,
        root: &Path,
        tool: &str,
        args: Value,
    ) -> Result<Value, ToolError> {
        if self.lacks_child_guard() {
            return Err(ToolError::sandbox_error(super::runner::GUARD_MISSING));
        }
        let sandbox =
            acton_sandbox::ProcessSandbox::new(self.exe.clone(), self.config.clone().into());
        let sandbox = sandbox.leaving_nothing_behind();
        let ran = sandbox.execute_in(Some(root), tool, args).await;
        ran.map_err(Into::into)
    }

    /// Returns the resolved executable path.
    #[must_use]
    pub fn exe(&self) -> &Path {
        &self.exe
    }

    /// Returns the sandbox configuration.
    #[must_use]
    pub fn config(&self) -> &ProcessSandboxConfig {
        &self.config
    }
}

impl SandboxFactory for ProcessSandboxFactory {
    fn create(&self) -> SandboxFactoryFuture {
        let exe = self.exe.clone();
        let config = self.config.clone();
        let unguarded = self.lacks_child_guard();
        Box::pin(async move {
            if unguarded {
                // Starting the copy would run the application again, in the
                // workspace, with the tool call on its standard input.
                return Err(ToolError::sandbox_error(super::runner::GUARD_MISSING));
            }
            let sandbox: Box<dyn Sandbox> = Box::new(ProcessSandbox::new(exe, config));
            Ok(sandbox)
        })
    }

    fn is_available(&self) -> bool {
        self.exe.exists()
    }
}

fn canonicalize(path: &Path) -> Result<PathBuf, ToolError> {
    path.canonicalize().map_err(|err| {
        ToolError::sandbox_error(format!(
            "failed to canonicalize sandbox executable {}: {err}",
            path.display()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_rejects_invalid_config() {
        let mut bad = ProcessSandboxConfig::new();
        bad.env_allowlist.clear();
        let exe = std::env::current_exe().expect("test binary path");
        let err = ProcessSandboxFactory::with_exe(exe, bad).unwrap_err();
        assert!(err.to_string().contains("env_allowlist"));
    }

    #[test]
    fn with_exe_rejects_missing_binary() {
        let err = ProcessSandboxFactory::with_exe(
            PathBuf::from("/nonexistent/acton-ai-sandbox-factory-test"),
            ProcessSandboxConfig::new(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("canonicalize"));
    }

    #[cfg(unix)]
    #[test]
    fn with_exe_canonicalizes_symlinks() {
        // Build our own symlink to a binary guaranteed to exist (this test
        // binary) instead of assuming a path like `/bin/true`, which does
        // not exist on macOS.
        let exe = std::env::current_exe().expect("test binary path");
        let dir = tempfile::tempdir().expect("tempdir");
        let link = dir.path().join("sandbox-exe-link");
        std::os::unix::fs::symlink(&exe, &link).expect("symlink to test binary");

        let factory = ProcessSandboxFactory::with_exe(link.clone(), ProcessSandboxConfig::new())
            .expect("symlinked executable canonicalizes");
        assert!(factory.exe().is_absolute());
        assert_ne!(factory.exe(), link.as_path(), "symlink was not resolved");
        assert!(factory.is_available());
    }
}
