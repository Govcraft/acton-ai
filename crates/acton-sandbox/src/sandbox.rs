//! Parent-side sandbox implementation that runs each tool invocation in
//! a re-execed child process.
//!
//! The parent owns the timeout and the lifecycle of the child; the child is
//! a single-shot [`super::runner`] invocation. An operation that times out,
//! fails or is no longer waited for ends together with everything it
//! started, as [`RunningCommand`] describes.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::process::{ChildStdin, Command};
use tokio::time::timeout;

use super::command::RunningCommand;
use super::config::{HardeningMode, ProcessSandboxConfig};
use super::protocol::{read_response, write_request, Request};
use super::runner::env_vars;
use crate::SandboxError;

/// Owned operation, independent of the lifetime of the parent handle.
pub type Execution = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<Value, SandboxError>> + Send + Sync + 'static>,
>;

/// Runs each tool invocation in a re-execed child process.
///
/// The sandbox re-execs the current binary with `ACTON_AI_SANDBOX_RUNNER=1`
/// plus the configured resource/hardening env vars, writes a length-prefixed
/// JSON [`Request`] to the child's stdin, and reads a length-prefixed JSON
/// response from its stdout. The parent enforces the wall-clock timeout.
/// When it elapses, the operation fails or its future is dropped, the child
/// and everything it started are stopped. A successful operation keeps what
/// it left running in the background.
pub struct ProcessSandbox {
    /// Path to the binary to re-exec. Typically the current executable, but
    /// may be overridden in tests.
    exe: PathBuf,
    /// Configuration applied to every child spawned from this sandbox.
    config: ProcessSandboxConfig,
    /// Set to `true` by [`Self::destroy`] to refuse new operations.
    destroyed: AtomicBool,
    /// Whether a request that succeeded leaves nothing running either.
    leaves_nothing: bool,
}

impl std::fmt::Debug for ProcessSandbox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProcessSandbox")
            .field("exe", &self.exe)
            .field("config", &self.config)
            .field("destroyed", &self.destroyed.load(Ordering::Relaxed))
            .field("leaves_nothing", &self.leaves_nothing)
            .finish()
    }
}

impl ProcessSandbox {
    /// Creates a new sandbox wrapping the given executable and config.
    ///
    /// The executable must enter [`crate::run_if_sandbox_child`] before
    /// initializing its main runtime. Configuration is checked at execution.
    #[must_use]
    pub fn new(exe: PathBuf, config: ProcessSandboxConfig) -> Self {
        Self {
            exe,
            config,
            destroyed: AtomicBool::new(false),
            leaves_nothing: false,
        }
    }

    /// Builds the base [`tokio::process::Command`] with the runner env-var
    /// contract and stdio plumbing applied.
    fn build_command(&self) -> Command {
        let mut cmd = Command::new(&self.exe);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env_clear();

        for key in &self.config.env_allowlist {
            if let Ok(value) = std::env::var(key) {
                cmd.env(key, value);
            }
        }

        let timeout_ms = duration_to_millis(self.config.timeout);
        cmd.env(env_vars::RUNNER, "1")
            .env(env_vars::TIMEOUT_MS, timeout_ms.to_string())
            .env(env_vars::HARDENING, hardening_to_env(self.config.hardening));
        set_optional_u64_env(&mut cmd, env_vars::MEM_BYTES, self.config.memory_limit);
        set_optional_u64_env(&mut cmd, env_vars::CPU_SECS, self.config.cpu_limit_secs);
        set_optional_u64_env(&mut cmd, env_vars::FSIZE_BYTES, self.config.fsize_limit);
        set_path_list_env(
            &mut cmd,
            env_vars::READ_EXEC_PATHS,
            &self.config.read_exec_paths,
        );
        set_path_list_env(
            &mut cmd,
            env_vars::READ_WRITE_PATHS,
            &self.config.read_write_paths,
        );
        set_path_list_env(
            &mut cmd,
            env_vars::KEPT_OUT_PATHS,
            &self.config.kept_out_paths,
        );
        set_path_list_env(
            &mut cmd,
            env_vars::SHIELDED_PATHS,
            &self.config.shielded_paths,
        );
        set_path_list_env(
            &mut cmd,
            env_vars::UNWRITABLE_PATHS,
            &self.config.unwritable_paths,
        );

        cmd
    }

    /// Computes the absolute deadline in milliseconds-since-epoch used by
    /// the wire protocol. Saturating arithmetic avoids wraparound on the
    /// unlikely event of a 292-million-year timeout.
    fn absolute_deadline_ms(&self) -> u64 {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or(Duration::ZERO);
        now.saturating_add(self.config.timeout)
            .as_millis()
            .try_into()
            .unwrap_or(u64::MAX)
    }

    /// Run an operation from a fresh temporary directory.
    pub fn execute(&self, code: &str, args: Value) -> Execution {
        self.execute_in(None, code, args)
    }

    /// Run an operation from the supplied working directory, if given.
    /// Authorize access to the directory before calling this method.
    pub fn execute_in(&self, root: Option<&Path>, code: &str, args: Value) -> Execution {
        if self.destroyed.load(Ordering::Relaxed) {
            return Box::pin(async {
                Err(SandboxError::new("process sandbox has been destroyed"))
            });
        }

        if let Err(error) = self.config.validate() {
            return Box::pin(async move { Err(error) });
        }
        let mut cmd = self.build_command();
        let request = Request {
            tool_name: code.to_string(),
            args,
            deadline_ms: self.absolute_deadline_ms(),
        };
        let wall_clock = self.config.timeout;
        let leaves_nothing = self.leaves_nothing;

        // Allocate a per-invocation tempdir and point the child at it via
        // TMPDIR. The operation's future owns it, so it outlives the child.
        let tmp = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(err) => {
                return Box::pin(async move {
                    Err(SandboxError::new(format!(
                        "failed to create sandbox tempdir: {err}"
                    )))
                });
            }
        };
        cmd.env("TMPDIR", tmp.path());
        // Working directory for the child dispatcher. On Linux, Landlock
        // adds a write grant for this directory when hardening is enabled.
        match root {
            Some(root) => {
                cmd.current_dir(root);
                cmd.env(env_vars::ROOT, root);
            }
            None => {
                cmd.current_dir(tmp.path());
            }
        }

        Box::pin(async move {
            // Dropped on every way out but a successful result: the time
            // limit, a failure, and a caller that stopped waiting. Each of
            // them stops the child and everything it started.
            let run = async {
                let mut command = RunningCommand::spawn(&mut cmd)
                    .map_err(|err| SandboxError::new(format!("spawn failed: {err}")))?;
                // Open until the child has ended: to the child, its end is
                // that of this program.
                let _stdin = send_request(&mut command, &request).await?;
                let (stdout, stderr) = command.read_output().await.map_err(wait_failed)?;
                if stdout.is_empty() {
                    let status = command.finish_and_stop().await.map_err(wait_failed)?;
                    return Err(no_response(status, &stderr));
                }
                let value = parse_response(&stdout, &stderr)?;
                if leaves_nothing {
                    command.finish_and_stop().await.map_err(wait_failed)?;
                } else {
                    command.finish().await.map_err(wait_failed)?;
                }
                Ok(value)
            };
            let result = timeout(wall_clock, run).await.unwrap_or_else(|_| {
                Err(SandboxError::new(format!(
                    "sandbox execution exceeded timeout of {}ms",
                    duration_to_millis(wall_clock)
                )))
            });
            // The child's directory has to outlive the child.
            drop(tmp);
            result
        })
    }

    /// Stop what a request that succeeded has left running in the background.
    ///
    /// Without this it goes on, as a server does that a command started.
    /// What a failed request started is stopped in any case.
    #[must_use]
    pub const fn leaving_nothing_behind(mut self) -> Self {
        self.leaves_nothing = true;
        self
    }

    /// Prevent future invocations without affecting in-flight requests.
    pub fn destroy(&mut self) {
        self.destroyed.store(true, Ordering::Relaxed);
    }

    /// Whether this handle is open for new requests.
    #[must_use]
    pub fn is_alive(&self) -> bool {
        !self.destroyed.load(Ordering::Relaxed)
    }
}

/// Writes the request to the child's standard input, which is returned.
async fn send_request(
    command: &mut RunningCommand,
    request: &Request,
) -> Result<ChildStdin, SandboxError> {
    let mut stdin = command
        .take_stdin()
        .ok_or_else(|| SandboxError::new("child stdin was not piped"))?;
    let mut frame = Vec::new();
    write_request(&mut frame, request)
        .map_err(|err| SandboxError::new(format!("failed to frame request: {err}")))?;
    stdin.write_all(&frame).await.map_err(|err| {
        SandboxError::new(format!("failed to write request to child stdin: {err}"))
    })?;
    stdin
        .flush()
        .await
        .map_err(|err| SandboxError::new(format!("failed to write request to child: {err}")))?;
    Ok(stdin)
}

fn wait_failed(err: std::io::Error) -> SandboxError {
    SandboxError::new(format!("waiting for sandbox child failed: {err}"))
}

fn no_response(status: std::process::ExitStatus, stderr: &[u8]) -> SandboxError {
    let stderr = String::from_utf8_lossy(stderr);
    SandboxError::new(format!(
        "sandbox child produced no response (status: {status}, stderr: {stderr})"
    ))
}

fn parse_response(mut stdout: &[u8], stderr: &[u8]) -> Result<Value, SandboxError> {
    let response = read_response(&mut stdout).map_err(|err| {
        let stderr = String::from_utf8_lossy(stderr);
        SandboxError::new(format!(
            "failed to parse sandbox response: {err} (stderr: {stderr})"
        ))
    })?;

    response.result.map_err(SandboxError::new)
}

fn duration_to_millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

fn hardening_to_env(mode: HardeningMode) -> &'static str {
    match mode {
        HardeningMode::Off => "off",
        HardeningMode::BestEffort => "besteffort",
        HardeningMode::Enforce => "enforce",
    }
}

/// Carries one declared path list to the child.
///
/// An empty list sets nothing: the child treats an absent variable as "no
/// extra rules", which is the same thing and keeps the child's environment
/// free of noise. A list that cannot be joined is logged at `error` rather
/// than dropped quietly — [`ProcessSandboxConfig::validate`] already refuses
/// the separator that would cause it, so reaching here means the config
/// bypassed validation, and a silent narrowing of the ruleset is precisely
/// the failure mode this configuration exists to remove.
fn set_path_list_env(cmd: &mut Command, key: &str, paths: &[PathBuf]) {
    if paths.is_empty() {
        return;
    }
    match std::env::join_paths(paths) {
        Ok(joined) => {
            cmd.env(key, joined);
        }
        Err(err) => {
            tracing::error!(
                target: "acton_sandbox",
                "{key}: refusing to forward an unjoinable path list: {err}",
            );
        }
    }
}

fn set_optional_u64_env(cmd: &mut Command, key: &str, value: Option<u64>) {
    match value {
        Some(v) => {
            cmd.env(key, v.to_string());
        }
        None => {
            // Empty string is the contract for "limit disabled".
            cmd.env(key, "");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardening_to_env_maps_all_variants() {
        assert_eq!(hardening_to_env(HardeningMode::Off), "off");
        assert_eq!(hardening_to_env(HardeningMode::BestEffort), "besteffort");
        assert_eq!(hardening_to_env(HardeningMode::Enforce), "enforce");
    }

    #[test]
    fn duration_to_millis_saturates() {
        assert_eq!(duration_to_millis(Duration::from_millis(1500)), 1500);
        assert_eq!(duration_to_millis(Duration::ZERO), 0);
    }

    #[test]
    fn destroy_flips_is_alive() {
        let mut sb =
            ProcessSandbox::new(PathBuf::from("/bin/true"), ProcessSandboxConfig::default());
        assert!(sb.is_alive());
        sb.destroy();
        assert!(!sb.is_alive());
    }
}
