//! Acton-AI compatibility type for the standalone process sandbox.
//!
//! Keeping the public fields allows existing struct literals. The shared
//! config owns serialization, defaults, validation and enforcement.

use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::tools::ToolError;

pub use acton_sandbox::config::{
    HardeningMode, DEFAULT_CPU_LIMIT_SECS, DEFAULT_ENV_ALLOWLIST, DEFAULT_FSIZE_LIMIT,
    DEFAULT_MEMORY_LIMIT, DEFAULT_TIMEOUT_SECS,
};
use acton_sandbox::ProcessSandboxConfig as ProcessConfig;

/// Configuration for a [`ProcessSandbox`](super) instance.
///
/// All fields have sensible defaults; construct with `Default::default()` or
/// `ProcessSandboxConfig::new()` and customize with the builder methods.
///
/// ```
/// use acton_ai::tools::sandbox::ProcessSandboxConfig;
/// use std::time::Duration;
///
/// let cfg = ProcessSandboxConfig::new()
///     .with_timeout(Duration::from_secs(60))
///     .with_memory_limit(Some(512 * 1024 * 1024));
/// assert!(cfg.validate().is_ok());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "ProcessConfig", into = "ProcessConfig")]
pub struct ProcessSandboxConfig {
    /// Wall-clock timeout enforced by the parent.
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
    /// directory it is otherwise given. See
    /// [`acton_sandbox::ProcessSandboxConfig::kept_out_paths`].
    pub kept_out_paths: Vec<PathBuf>,

    /// Directories the file tools refuse by name and a shell command can
    /// reach. See [`acton_sandbox::ProcessSandboxConfig::shielded_paths`].
    pub shielded_paths: Vec<PathBuf>,

    /// Files and directories the file tools may read and not change. See
    /// [`acton_sandbox::ProcessSandboxConfig::unwritable_paths`].
    pub unwritable_paths: Vec<PathBuf>,
}

impl Default for ProcessSandboxConfig {
    fn default() -> Self {
        ProcessConfig::default().into()
    }
}

impl From<ProcessConfig> for ProcessSandboxConfig {
    fn from(config: ProcessConfig) -> Self {
        Self {
            timeout: config.timeout,
            memory_limit: config.memory_limit,
            cpu_limit_secs: config.cpu_limit_secs,
            fsize_limit: config.fsize_limit,
            env_allowlist: config.env_allowlist,
            hardening: config.hardening,
            read_exec_paths: config.read_exec_paths,
            read_write_paths: config.read_write_paths,
            kept_out_paths: config.kept_out_paths,
            shielded_paths: config.shielded_paths,
            unwritable_paths: config.unwritable_paths,
        }
    }
}

impl From<ProcessSandboxConfig> for ProcessConfig {
    fn from(config: ProcessSandboxConfig) -> Self {
        Self {
            timeout: config.timeout,
            memory_limit: config.memory_limit,
            cpu_limit_secs: config.cpu_limit_secs,
            fsize_limit: config.fsize_limit,
            env_allowlist: config.env_allowlist,
            hardening: config.hardening,
            read_exec_paths: config.read_exec_paths,
            read_write_paths: config.read_write_paths,
            kept_out_paths: config.kept_out_paths,
            shielded_paths: config.shielded_paths,
            unwritable_paths: config.unwritable_paths,
        }
    }
}

impl ProcessSandboxConfig {
    /// Creates a new configuration with default values.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the wall-clock timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets the address-space ceiling in bytes. Pass `None` to disable.
    #[must_use]
    pub fn with_memory_limit(mut self, limit: Option<u64>) -> Self {
        self.memory_limit = limit;
        self
    }

    /// Sets the CPU-time ceiling in seconds. Pass `None` to disable.
    #[must_use]
    pub fn with_cpu_limit_secs(mut self, limit: Option<u64>) -> Self {
        self.cpu_limit_secs = limit;
        self
    }

    /// Sets the file-size ceiling in bytes. Pass `None` to disable.
    #[must_use]
    pub fn with_fsize_limit(mut self, limit: Option<u64>) -> Self {
        self.fsize_limit = limit;
        self
    }

    /// Sets the environment allowlist.
    #[must_use]
    pub fn with_env_allowlist<I, S>(mut self, allowlist: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.env_allowlist = allowlist.into_iter().map(Into::into).collect();
        self
    }

    /// Sets the hardening mode.
    #[must_use]
    pub fn with_hardening(mut self, mode: HardeningMode) -> Self {
        self.hardening = mode;
        self
    }

    /// Sets the directories the hardened child may read and execute from.
    ///
    /// Paths must be absolute; [`validate`](Self::validate) refuses the rest
    /// rather than letting them resolve against whatever directory the child
    /// happened to land in.
    #[must_use]
    pub fn with_read_exec_paths<I, P>(mut self, paths: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        self.read_exec_paths = paths.into_iter().map(Into::into).collect();
        self
    }

    /// Sets the directories the hardened child may never reach, even
    /// inside one it is otherwise given. Paths must be absolute.
    #[must_use]
    pub fn with_kept_out_paths<I, P>(mut self, paths: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        self.kept_out_paths = paths.into_iter().map(Into::into).collect();
        self
    }

    /// Sets the directories the hardened child may read and write.
    ///
    /// Paths must be absolute, as for
    /// [`with_read_exec_paths`](Self::with_read_exec_paths).
    #[must_use]
    pub fn with_read_write_paths<I, P>(mut self, paths: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        self.read_write_paths = paths.into_iter().map(Into::into).collect();
        self
    }

    /// Validates the configuration.
    ///
    /// # Errors
    ///
    /// Returns a [`ToolError`] if:
    /// - `timeout` is zero,
    /// - `memory_limit` is `Some(0)`,
    /// - `cpu_limit_secs` is `Some(0)`,
    /// - `fsize_limit` is `Some(0)`,
    /// - `env_allowlist` is empty,
    /// - any declared sandbox path is relative, or contains the platform's
    ///   `PATH` separator (which the parent uses to carry the list to the
    ///   child, and so cannot appear inside one entry).
    pub fn validate(&self) -> Result<(), ToolError> {
        ProcessConfig::from(self.clone())
            .validate()
            .map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_policy_round_trip_preserves_every_field() {
        let config = ProcessSandboxConfig::new()
            .with_timeout(Duration::from_secs(11))
            .with_memory_limit(Some(128 * 1024 * 1024))
            .with_cpu_limit_secs(Some(7))
            .with_fsize_limit(None)
            .with_env_allowlist(["PATH"])
            .with_hardening(HardeningMode::Enforce)
            .with_read_exec_paths([std::env::temp_dir().join("bin")])
            .with_read_write_paths([std::env::temp_dir().join("cache")]);
        let shared = ProcessConfig::from(config.clone());
        assert_eq!(shared.read_exec_paths, config.read_exec_paths);
        assert_eq!(shared.read_write_paths, config.read_write_paths);
        assert_eq!(ProcessSandboxConfig::from(shared), config);
    }

    #[test]
    fn declared_paths_are_empty_by_default() {
        // The boundary widens only where an operator says so.
        let cfg = ProcessSandboxConfig::default();
        assert!(cfg.read_exec_paths.is_empty());
        assert!(cfg.read_write_paths.is_empty());
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn declared_paths_round_trip_through_the_builders() {
        let read_exec = std::env::temp_dir().join("acton-ai-tools");
        let read_write = std::env::temp_dir().join("acton-ai-cache");
        let cfg = ProcessSandboxConfig::new()
            .with_read_exec_paths([read_exec.clone()])
            .with_read_write_paths([read_write.clone()]);

        assert_eq!(cfg.read_exec_paths, vec![read_exec]);
        assert_eq!(cfg.read_write_paths, vec![read_write]);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn a_relative_declared_path_is_refused() {
        // It would resolve against whatever directory the child landed in,
        // and fail later as an unexplained denial instead of a config error.
        let err = ProcessSandboxConfig::new()
            .with_read_exec_paths(["scripts/bin"])
            .validate()
            .expect_err("a relative path must not validate");

        let message = err.to_string();
        assert!(
            message.contains("read_exec_paths") && message.contains("absolute"),
            "the error must name the field and the reason, got: {message}"
        );
    }

    #[test]
    fn a_declared_path_containing_the_separator_is_refused() {
        // The parent carries these to the child as one joined variable, so a
        // separator inside an entry has no unambiguous reading.
        let offending = if cfg!(windows) {
            "C:\\tools;more"
        } else {
            "/opt/to:ols"
        };
        let err = ProcessSandboxConfig::new()
            .with_read_write_paths([offending])
            .validate()
            .expect_err("an embedded separator must not validate");

        assert!(
            err.to_string().contains("read_write_paths"),
            "the error must name the field, got: {err}"
        );
    }

    #[test]
    fn defaults_match_constants() {
        let cfg = ProcessSandboxConfig::default();
        assert_eq!(cfg.timeout, Duration::from_secs(DEFAULT_TIMEOUT_SECS));
        assert_eq!(cfg.memory_limit, Some(DEFAULT_MEMORY_LIMIT));
        assert_eq!(cfg.cpu_limit_secs, Some(DEFAULT_CPU_LIMIT_SECS));
        assert_eq!(cfg.fsize_limit, Some(DEFAULT_FSIZE_LIMIT));
        assert_eq!(
            cfg.env_allowlist,
            vec![
                "PATH".to_string(),
                "LANG".to_string(),
                "LC_ALL".to_string(),
                "HOME".to_string(),
                "TMPDIR".to_string(),
            ]
        );
        assert_eq!(cfg.hardening, HardeningMode::BestEffort);
    }

    #[test]
    fn hardening_mode_default_is_best_effort() {
        assert_eq!(HardeningMode::default(), HardeningMode::BestEffort);
    }

    #[test]
    fn hardening_mode_serde_uses_lowercase() {
        let on = serde_json::to_string(&HardeningMode::Off).unwrap();
        assert_eq!(on, "\"off\"");
        let be = serde_json::to_string(&HardeningMode::BestEffort).unwrap();
        assert_eq!(be, "\"besteffort\"");
        let enforce = serde_json::to_string(&HardeningMode::Enforce).unwrap();
        assert_eq!(enforce, "\"enforce\"");

        let parsed: HardeningMode = serde_json::from_str("\"enforce\"").unwrap();
        assert_eq!(parsed, HardeningMode::Enforce);
    }

    #[test]
    fn builders_mutate_expected_fields() {
        let cfg = ProcessSandboxConfig::new()
            .with_timeout(Duration::from_secs(90))
            .with_memory_limit(Some(128 * 1024 * 1024))
            .with_cpu_limit_secs(Some(60))
            .with_fsize_limit(Some(1024))
            .with_env_allowlist(["FOO", "BAR"])
            .with_hardening(HardeningMode::Enforce);
        assert_eq!(cfg.timeout, Duration::from_secs(90));
        assert_eq!(cfg.memory_limit, Some(128 * 1024 * 1024));
        assert_eq!(cfg.cpu_limit_secs, Some(60));
        assert_eq!(cfg.fsize_limit, Some(1024));
        assert_eq!(
            cfg.env_allowlist,
            vec!["FOO".to_string(), "BAR".to_string()]
        );
        assert_eq!(cfg.hardening, HardeningMode::Enforce);
    }

    #[test]
    fn builder_can_disable_limits() {
        let cfg = ProcessSandboxConfig::new()
            .with_memory_limit(None)
            .with_cpu_limit_secs(None)
            .with_fsize_limit(None);
        assert!(cfg.memory_limit.is_none());
        assert!(cfg.cpu_limit_secs.is_none());
        assert!(cfg.fsize_limit.is_none());
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn validate_accepts_default() {
        assert!(ProcessSandboxConfig::default().validate().is_ok());
    }

    #[test]
    fn validate_rejects_zero_timeout() {
        let cfg = ProcessSandboxConfig::new().with_timeout(Duration::ZERO);
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("timeout"));
    }

    #[test]
    fn validate_rejects_zero_memory_limit() {
        let cfg = ProcessSandboxConfig::new().with_memory_limit(Some(0));
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("memory_limit"));
    }

    #[test]
    fn validate_rejects_zero_cpu_limit() {
        let cfg = ProcessSandboxConfig::new().with_cpu_limit_secs(Some(0));
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("cpu_limit_secs"));
    }

    #[test]
    fn validate_rejects_zero_fsize_limit() {
        let cfg = ProcessSandboxConfig::new().with_fsize_limit(Some(0));
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("fsize_limit"));
    }

    #[test]
    fn validate_rejects_empty_env_allowlist() {
        let cfg = ProcessSandboxConfig::new().with_env_allowlist(Vec::<String>::new());
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("env_allowlist"));
    }

    #[test]
    fn config_serde_roundtrip_via_toml() {
        let cfg = ProcessSandboxConfig::new()
            .with_timeout(Duration::from_secs(45))
            .with_memory_limit(Some(64 * 1024 * 1024))
            .with_cpu_limit_secs(Some(20))
            .with_fsize_limit(Some(4096))
            .with_env_allowlist(["PATH", "HOME"])
            .with_hardening(HardeningMode::Enforce);
        let serialized = toml::to_string(&cfg).unwrap();
        let parsed: ProcessSandboxConfig = toml::from_str(&serialized).unwrap();
        assert_eq!(parsed, cfg);
    }

    #[test]
    fn config_deserializes_with_missing_fields_using_defaults() {
        // Empty table should produce the default config thanks to
        // #[serde(default)].
        let cfg: ProcessSandboxConfig = toml::from_str("").unwrap();
        assert_eq!(cfg, ProcessSandboxConfig::default());
    }

    #[test]
    fn duration_serializes_as_seconds_in_toml() {
        let cfg = ProcessSandboxConfig::new().with_timeout(Duration::from_secs(120));
        let rendered = toml::to_string(&cfg).unwrap();
        assert!(rendered.contains("timeout = 120"));
    }
}
