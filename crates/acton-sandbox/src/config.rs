//! Child process limits and filesystem access policy.

use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::SandboxError;

/// Default wall-clock timeout in seconds.
pub const DEFAULT_TIMEOUT_SECS: u64 = 30;

/// Default address-space ceiling enforced via `setrlimit(RLIMIT_AS/DATA)`
/// inside the child. 256 MiB keeps builtin tools comfortable without
/// allowing runaway allocations.
pub const DEFAULT_MEMORY_LIMIT: u64 = 256 * 1024 * 1024;

/// Default CPU-time ceiling (wall time is enforced separately by the parent
/// via `tokio::time::timeout`).
pub const DEFAULT_CPU_LIMIT_SECS: u64 = 30;

/// Default maximum file-size ceiling. 128 MiB is enough for typical artifact
/// writes while preventing log/temp file blowouts.
pub const DEFAULT_FSIZE_LIMIT: u64 = 128 * 1024 * 1024;

/// Environment variables forwarded to the child process by default.
///
/// Set [`ProcessSandboxConfig::env_allowlist`] to replace this list.
/// Include every variable the child needs, including `PATH` or `HOME`.
pub const DEFAULT_ENV_ALLOWLIST: &[&str] = &["PATH", "LANG", "LC_ALL", "HOME", "TMPDIR"];

/// OS-hardening policy applied on Linux with `sandbox-hardening` enabled.
/// Other builds skip Landlock and seccomp for every mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HardeningMode {
    /// Do not apply landlock/seccomp restrictions. Useful for local
    /// debugging; unsafe in production.
    Off,
    /// Apply hardening, but tolerate failures (e.g. kernels without
    /// landlock support) by logging a warning and continuing.
    ///
    /// `rename_all` spells this `besteffort`, which nobody writes by hand;
    /// the aliases accept the two spellings an operator actually reaches for
    /// rather than failing a deployment over a hyphen.
    #[default]
    #[serde(alias = "best-effort", alias = "best_effort")]
    BestEffort,
    /// Apply hardening, and abort child startup if any step fails.
    Enforce,
}

/// Resource limits and filesystem access rules for a child process.
///
/// Limits can be disabled independently with `None`. Timeouts are serialized
/// as seconds. Use [`Self::default`] for the standard limits and environment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProcessSandboxConfig {
    /// Wall-clock timeout enforced by the parent.
    #[serde(with = "duration_secs")]
    pub timeout: Duration,

    /// Address-space ceiling in bytes; `None` disables the limit.
    pub memory_limit: Option<u64>,

    /// CPU-time ceiling in seconds; `None` disables the limit.
    pub cpu_limit_secs: Option<u64>,

    /// Maximum file size the child may create, in bytes; `None` disables the
    /// limit.
    pub fsize_limit: Option<u64>,

    /// Environment variable names forwarded to the child process.
    pub env_allowlist: Vec<String>,

    /// OS-hardening policy.
    pub hardening: HardeningMode,

    /// Directories the hardened child may additionally read and execute
    /// from, beyond the system paths the ruleset always grants.
    ///
    /// This is where user-installed toolchains go: `~/.local/bin`,
    /// `~/.cargo/bin`, a pnpm or mise shim directory. Without an entry here
    /// a binary on `PATH` but outside `/usr`, `/bin` or `/sbin` is visible
    /// to the shell and refused by the kernel, which the tool reports as a
    /// bare `Permission denied`.
    ///
    /// Empty by default: the boundary widens only where an operator says so.
    /// Ignored when hardening is [`HardeningMode::Off`], and on platforms
    /// without landlock.
    pub read_exec_paths: Vec<PathBuf>,

    /// Directories the hardened child may additionally read and write,
    /// beyond `$TMPDIR` and the session root.
    ///
    /// Package-manager caches live here — `~/.cache/uv`, `~/.npm` — the
    /// directories a tool must write to before it can do anything useful.
    ///
    /// Empty by default, and subject to the same caveats as
    /// [`read_exec_paths`](Self::read_exec_paths).
    pub read_write_paths: Vec<PathBuf>,

    /// Directories the hardened child may never reach, even inside a
    /// directory it is otherwise given: a credential store under the
    /// session root, say.
    ///
    /// Landlock can only allow, so a directory that contains one of these
    /// is not granted whole. Its entries are granted one by one instead,
    /// leaving out the one that leads here. The child therefore cannot
    /// create an entry directly in a directory on the way down to a
    /// kept-out one, and does not see an entry made there after it started.
    ///
    /// One that does not exist when the child starts is not kept out.
    ///
    /// Ignored when hardening is [`HardeningMode::Off`], and on platforms
    /// without landlock: nothing keeps the child out there.
    pub kept_out_paths: Vec<PathBuf>,

    /// Directories whose names are handed to the tools the child runs, for
    /// them to refuse, in [`SHIELDED_PATHS`](crate::runner::env_vars::SHIELDED_PATHS).
    ///
    /// Nothing else about the child changes. A command it starts can reach
    /// them, and in return can create entries in the directories above
    /// them, which [`kept_out_paths`](Self::kept_out_paths) prevents.
    pub shielded_paths: Vec<PathBuf>,

    /// Files and directories whose names are handed to the tools the child
    /// runs, for them to read and not change, in
    /// [`UNWRITABLE_PATHS`](crate::runner::env_vars::UNWRITABLE_PATHS).
    /// As with [`shielded_paths`](Self::shielded_paths), nothing else about
    /// the child changes.
    pub unwritable_paths: Vec<PathBuf>,
}

impl Default for ProcessSandboxConfig {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
            memory_limit: Some(DEFAULT_MEMORY_LIMIT),
            cpu_limit_secs: Some(DEFAULT_CPU_LIMIT_SECS),
            fsize_limit: Some(DEFAULT_FSIZE_LIMIT),
            env_allowlist: DEFAULT_ENV_ALLOWLIST
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            hardening: HardeningMode::default(),
            read_exec_paths: Vec::new(),
            read_write_paths: Vec::new(),
            kept_out_paths: Vec::new(),
            shielded_paths: Vec::new(),
            unwritable_paths: Vec::new(),
        }
    }
}

impl ProcessSandboxConfig {
    /// Validates the configuration.
    ///
    /// # Errors
    ///
    /// Returns a [`SandboxError`] if:
    /// - `timeout` is zero,
    /// - `memory_limit` is `Some(0)`,
    /// - `cpu_limit_secs` is `Some(0)`,
    /// - `fsize_limit` is `Some(0)`,
    /// - `env_allowlist` is empty,
    /// - any declared sandbox path is relative, or contains the platform's
    ///   `PATH` separator (which the parent uses to carry the list to the
    ///   child, and so cannot appear inside one entry).
    pub fn validate(&self) -> Result<(), SandboxError> {
        if self.timeout.is_zero() {
            return Err(SandboxError::new(
                "process sandbox timeout must be greater than zero",
            ));
        }
        if let Some(0) = self.memory_limit {
            return Err(SandboxError::new(
                "process sandbox memory_limit must be greater than zero when set",
            ));
        }
        if let Some(0) = self.cpu_limit_secs {
            return Err(SandboxError::new(
                "process sandbox cpu_limit_secs must be greater than zero when set",
            ));
        }
        if let Some(0) = self.fsize_limit {
            return Err(SandboxError::new(
                "process sandbox fsize_limit must be greater than zero when set",
            ));
        }
        if self.env_allowlist.is_empty() {
            return Err(SandboxError::new(
                "process sandbox env_allowlist must not be empty",
            ));
        }
        validate_paths(&self.read_exec_paths, "read_exec_paths")?;
        validate_paths(&self.read_write_paths, "read_write_paths")?;
        validate_paths(&self.kept_out_paths, "kept_out_paths")?;
        validate_paths(&self.shielded_paths, "shielded_paths")?;
        validate_paths(&self.unwritable_paths, "unwritable_paths")?;
        Ok(())
    }
}

/// Checks one declared path list.
///
/// Pure, and deliberately strict. A relative path would be resolved against
/// whatever directory the child was started in — the session root, or a
/// throwaway tempdir — which is never what an operator writing
/// `~/.local/bin` meant, and would fail as an unexplained denial rather than
/// as a configuration error.
fn validate_paths(paths: &[PathBuf], field: &str) -> Result<(), SandboxError> {
    for path in paths {
        if !path.is_absolute() {
            return Err(SandboxError::new(format!(
                "process sandbox {field} entry '{}' must be an absolute path",
                path.display()
            )));
        }
        if path.as_os_str().to_string_lossy().contains(SEPARATOR) {
            return Err(SandboxError::new(format!(
                "process sandbox {field} entry '{}' must not contain '{SEPARATOR}'",
                path.display()
            )));
        }
    }
    Ok(())
}

/// The character [`std::env::join_paths`] uses to separate entries, and so
/// the one character a declared path may not contain.
const SEPARATOR: char = if cfg!(windows) { ';' } else { ':' };

/// Serde adapter that represents a [`Duration`] as whole seconds (`u64`).
mod duration_secs {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(value: &Duration, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u64(value.as_secs())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Duration, D::Error> {
        let secs = u64::deserialize(deserializer)?;
        Ok(Duration::from_secs(secs))
    }
}

/// Where `path` really is, also when its last parts do not exist yet: the
/// nearest folder above it that does is resolved, and the rest is added.
///
/// A kept-out folder may be made after the child starts, by a sign-in in
/// another window. Its place is kept out from the start.
#[must_use]
pub fn resolved(path: &std::path::Path) -> PathBuf {
    for above in path.ancestors() {
        if let Ok(real) = above.canonicalize() {
            return path
                .strip_prefix(above)
                .map_or_else(|_| real.clone(), |rest| real.join(rest));
        }
    }
    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_limits_and_relative_paths_are_rejected() {
        let invalid = [
            ProcessSandboxConfig {
                timeout: Duration::ZERO,
                ..Default::default()
            },
            ProcessSandboxConfig {
                memory_limit: Some(0),
                ..Default::default()
            },
            ProcessSandboxConfig {
                cpu_limit_secs: Some(0),
                ..Default::default()
            },
            ProcessSandboxConfig {
                fsize_limit: Some(0),
                ..Default::default()
            },
            ProcessSandboxConfig {
                env_allowlist: vec![],
                ..Default::default()
            },
            ProcessSandboxConfig {
                read_write_paths: vec!["relative".into()],
                ..Default::default()
            },
        ];
        for cfg in invalid {
            assert!(cfg.validate().is_err());
        }
    }

    #[test]
    fn partial_config_uses_defaults_and_serializes_timeout_in_seconds() {
        let cfg: ProcessSandboxConfig = toml::from_str("timeout = 45").unwrap();
        assert_eq!(
            cfg,
            ProcessSandboxConfig {
                timeout: Duration::from_secs(45),
                ..Default::default()
            }
        );
        assert!(cfg.validate().is_ok());
        assert!(toml::to_string(&cfg).unwrap().contains("timeout = 45"));
    }
}
