//! Child-side entry point for the process sandbox.
//!
//! The parent spawns the same binary with `ACTON_AI_SANDBOX_RUNNER=1` set; the
//! binary's `main` detects that env var and calls [`run_child`] before the normal
//! application runtime starts. The child dispatches one request and exits.
//!
//! Contract between parent and child:
//!
//! - Parent sets `ACTON_AI_SANDBOX_RUNNER=1`, plus the `ACTON_AI_SANDBOX_*`
//!   env vars documented in [`env_vars`].
//! - Parent writes one length-prefixed [`Request`] to stdin, and keeps stdin
//!   open until it is done with the child. When it closes before, the parent
//!   was killed, and the child ends with everything it started.
//! - Child applies resource limits, then OS hardening, then dispatches the
//!   request to the in-process tool executor.
//! - Child writes one length-prefixed [`Response`] to stdout and exits.
//!   Exit code `0` means the child completed its lifecycle (regardless of
//!   whether the tool succeeded); `1` means the child itself failed before
//!   it could produce a response.

use std::io::{self, BufWriter};
use std::path::PathBuf;
use std::time::Duration;

use super::config::{HardeningMode, ProcessSandboxConfig, DEFAULT_ENV_ALLOWLIST};
use super::hardening;
use super::protocol::{read_request, write_response, Request, Response};

/// Names of the environment variables the parent sets for the child.
pub mod env_vars {
    /// Signals to the binary entry point that it should run in sandbox mode.
    pub const RUNNER: &str = "ACTON_AI_SANDBOX_RUNNER";
    /// Wall-clock timeout in milliseconds. Informational — the parent owns
    /// the true timeout via `tokio::time::timeout`.
    pub const TIMEOUT_MS: &str = "ACTON_AI_SANDBOX_TIMEOUT_MS";
    /// Address-space / virtual-memory ceiling in bytes.
    pub const MEM_BYTES: &str = "ACTON_AI_SANDBOX_MEM_BYTES";
    /// CPU-time ceiling in seconds.
    pub const CPU_SECS: &str = "ACTON_AI_SANDBOX_CPU_SECS";
    /// Maximum file size the child may create, in bytes.
    pub const FSIZE_BYTES: &str = "ACTON_AI_SANDBOX_FSIZE_BYTES";
    /// Hardening mode: `"off"`, `"besteffort"`, or `"enforce"`.
    pub const HARDENING: &str = "ACTON_AI_SANDBOX_HARDENING";
    /// Working directory that the dispatcher should use for path validation.
    ///
    /// Absent means unconfined, which for the child amounts to the
    /// throwaway directory it was started in.
    pub const ROOT: &str = "ACTON_AI_SANDBOX_ROOT";
    /// Extra directories the landlock ruleset grants read+execute on,
    /// joined with the platform's `PATH` separator.
    pub const READ_EXEC_PATHS: &str = "ACTON_AI_SANDBOX_READ_EXEC_PATHS";
    /// Extra directories the landlock ruleset grants read+write on, joined
    /// with the platform's `PATH` separator.
    pub const READ_WRITE_PATHS: &str = "ACTON_AI_SANDBOX_READ_WRITE_PATHS";
    /// Directories the landlock ruleset grants nothing on, whatever else
    /// contains them, joined with the platform's `PATH` separator.
    pub const KEPT_OUT_PATHS: &str = "ACTON_AI_SANDBOX_KEPT_OUT_PATHS";
    /// Directories the dispatched tools are asked to refuse by name, joined
    /// with the platform's `PATH` separator. The ruleset ignores them.
    pub const SHIELDED_PATHS: &str = "ACTON_AI_SANDBOX_SHIELDED_PATHS";
    /// Paths the tools in the child may read and not change, joined like the
    /// others.
    pub const UNWRITABLE_PATHS: &str = "ACTON_AI_SANDBOX_UNWRITABLE_PATHS";
}

/// Handle a child invocation before starting the rest of the application.
///
/// In a parent process this immediately returns. The child applies the
/// configured policy, calls `dispatch` once and exits. The dispatcher must
/// reserve stdout for the response frame.
pub fn run_if_sandbox_child(dispatch: impl FnOnce(Request) -> Response) {
    if std::env::var(env_vars::RUNNER).ok().as_deref() == Some("1") {
        run_child(dispatch);
    }
}

/// Handle one child request unconditionally and exit the process.
///
/// Call [`run_if_sandbox_child`] instead in applications that use the same
/// entry point for the parent and child.
pub fn run_child(dispatch: impl FnOnce(Request) -> Response) -> ! {
    let cfg = load_config_from_env();

    if let Err(err) = apply_rlimits(&cfg) {
        exit_with_error(&format!("sandbox: failed to apply resource limits: {err}"));
    }

    if let Err(err) = hardening::apply(&cfg) {
        // hardening::apply already consults cfg.hardening to decide between
        // error-out and warn-and-continue; if it returns Err, we must abort.
        exit_with_error(&format!("sandbox: hardening failed: {err}"));
    }

    let request = match read_request(&mut io::stdin().lock()) {
        Ok(req) => req,
        Err(err) => exit_with_error(&format!("sandbox: failed to read request: {err}")),
    };

    end_with_the_parent();
    let response = dispatch(request);
    emit_response(&response);

    std::process::exit(0);
}

/// Ends this process with the commands it runs once the parent is gone.
///
/// A parent that is killed can stop nothing any more, and a command that
/// goes on would write in files that somebody else works with by then.
#[cfg(unix)]
fn end_with_the_parent() {
    use nix::sys::signal::{killpg, Signal};
    use nix::unistd::getpgrp;

    let watch = || {
        // Nothing comes any more but the end, or an error that means it.
        let _ = io::copy(&mut io::stdin().lock(), &mut io::sink());
        // Also what made a group of its own, as `timeout 60 make` does.
        super::stop_all();
        // The parent made this group for the child: it and what it left in
        // the background go too.
        let _ = killpg(getpgrp(), Signal::SIGKILL);
        std::process::exit(1);
    };
    let watching = std::thread::Builder::new()
        .name("parent".to_string())
        .spawn(watch);
    if let Err(err) = watching {
        eprintln!("sandbox: a command may outlive the program: {err}");
    }
}

/// On Windows the parent's job object ends with it, and the child with that.
#[cfg(not(unix))]
fn end_with_the_parent() {}

/// Reconstructs a [`ProcessSandboxConfig`] from the env-var contract set by
/// the parent.
///
/// Missing values fall through to the defaults defined in [`super::config`];
/// malformed values use those same defaults.
fn load_config_from_env() -> ProcessSandboxConfig {
    let mut cfg = ProcessSandboxConfig::default();

    if let Some(ms) = parse_u64(env_vars::TIMEOUT_MS) {
        cfg.timeout = Duration::from_millis(ms);
    }
    cfg.memory_limit = parse_optional_u64(env_vars::MEM_BYTES, cfg.memory_limit);
    cfg.cpu_limit_secs = parse_optional_u64(env_vars::CPU_SECS, cfg.cpu_limit_secs);
    cfg.fsize_limit = parse_optional_u64(env_vars::FSIZE_BYTES, cfg.fsize_limit);

    if let Ok(raw) = std::env::var(env_vars::HARDENING) {
        cfg.hardening = parse_hardening_mode(&raw).unwrap_or(cfg.hardening);
    }

    // The env allowlist was used by the parent to decide what to forward;
    // the child just defaults it back to the canonical list for any code
    // paths that inspect it. (Hardening does not consume it.)
    cfg.env_allowlist = DEFAULT_ENV_ALLOWLIST
        .iter()
        .map(|s| (*s).to_string())
        .collect();

    // These two, by contrast, the child *does* consume: hardening builds the
    // landlock ruleset from them, and only the parent knows what the
    // operator configured.
    cfg.read_exec_paths = parse_path_list(env_vars::READ_EXEC_PATHS);
    cfg.read_write_paths = parse_path_list(env_vars::READ_WRITE_PATHS);
    cfg.kept_out_paths = parse_path_list(env_vars::KEPT_OUT_PATHS);

    cfg
}

/// Reads one `PATH`-style list from the environment.
///
/// An unset variable yields no paths.
fn parse_path_list(key: &str) -> Vec<PathBuf> {
    std::env::var_os(key)
        .as_deref()
        .map(split_path_list)
        .unwrap_or_default()
}

/// Splits one `PATH`-style list into paths.
///
/// Pure, so the contract is testable without touching process-global
/// environment state. Empty entries — which [`std::env::split_paths`]
/// happily produces from a trailing separator, or from an empty variable —
/// are dropped rather than becoming a landlock rule for the current
/// directory.
fn split_path_list(raw: &std::ffi::OsStr) -> Vec<PathBuf> {
    std::env::split_paths(raw)
        .filter(|path| !path.as_os_str().is_empty())
        .collect()
}

fn parse_u64(key: &str) -> Option<u64> {
    std::env::var(key).ok().and_then(|v| v.parse::<u64>().ok())
}

/// Reads an `Option<u64>` from the environment. An unset variable leaves the
/// existing value untouched; an explicitly empty value means "disable the
/// limit" (`None`); any other value is parsed as `Some(u64)` with malformed
/// inputs falling back to the existing value.
fn parse_optional_u64(key: &str, fallback: Option<u64>) -> Option<u64> {
    optional_limit(std::env::var(key).ok().as_deref(), fallback)
}

fn optional_limit(raw: Option<&str>, fallback: Option<u64>) -> Option<u64> {
    match raw {
        Some("") => None,
        Some(value) => value.parse().ok().or(fallback),
        None => fallback,
    }
}

fn parse_hardening_mode(raw: &str) -> Option<HardeningMode> {
    match raw {
        "off" => Some(HardeningMode::Off),
        "besteffort" => Some(HardeningMode::BestEffort),
        "enforce" => Some(HardeningMode::Enforce),
        _ => None,
    }
}

/// Applies OS resource limits to the current process.
///
/// On Windows this is a no-op (no `setrlimit`).
#[cfg(unix)]
fn apply_rlimits(cfg: &ProcessSandboxConfig) -> Result<(), String> {
    use rlimit::Resource;

    if let Some(bytes) = cfg.memory_limit {
        // RLIMIT_AS covers the full virtual-memory footprint on Linux and is
        // enforced there, so failure to apply it is fatal. macOS rejects any
        // finite RLIMIT_AS with EINVAL; RLIMIT_DATA is the closest knob it
        // has and is applied best-effort — the wall-clock deadline remains
        // the hard backstop on that platform.
        #[cfg(target_os = "macos")]
        let _ = rlimit::setrlimit(Resource::DATA, bytes, bytes);
        #[cfg(not(target_os = "macos"))]
        set_limit(Resource::AS, bytes, "RLIMIT_AS")?;
    }
    if let Some(secs) = cfg.cpu_limit_secs {
        set_limit(Resource::CPU, secs, "RLIMIT_CPU")?;
    }
    if let Some(bytes) = cfg.fsize_limit {
        set_limit(Resource::FSIZE, bytes, "RLIMIT_FSIZE")?;
    }
    Ok(())
}

#[cfg(unix)]
fn set_limit(resource: rlimit::Resource, value: u64, label: &str) -> Result<(), String> {
    rlimit::setrlimit(resource, value, value).map_err(|err| format!("{label}: {err}"))
}

#[cfg(not(unix))]
fn apply_rlimits(_cfg: &ProcessSandboxConfig) -> Result<(), String> {
    Ok(())
}

fn emit_response(resp: &Response) {
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    if let Err(err) = write_response(&mut writer, resp) {
        // Nothing to do other than crash — the parent will see a missing
        // frame and surface it as a sandbox error.
        eprintln!("sandbox: failed to write response: {err}");
        std::process::exit(1);
    }
}

fn exit_with_error(message: &str) -> ! {
    let resp = Response::err(message.to_string());
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    // Best-effort: if writing fails we've already lost the channel.
    let _ = write_response(&mut writer, &resp);
    eprintln!("{message}");
    std::process::exit(1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_list_splits_on_the_platform_separator() {
        let sep = if cfg!(windows) { ";" } else { ":" };
        let raw = format!("/opt/tools{sep}/home/dev/.local/bin");
        assert_eq!(
            split_path_list(std::ffi::OsStr::new(&raw)),
            vec![
                PathBuf::from("/opt/tools"),
                PathBuf::from("/home/dev/.local/bin"),
            ],
        );
    }

    #[test]
    fn an_empty_path_list_yields_no_rules() {
        // A trailing separator, or a variable set to nothing at all, must
        // not become a rule for the child's current directory.
        let sep = if cfg!(windows) { ";" } else { ":" };
        assert!(split_path_list(std::ffi::OsStr::new("")).is_empty());
        assert_eq!(
            split_path_list(std::ffi::OsStr::new(&format!("/opt/tools{sep}"))),
            vec![PathBuf::from("/opt/tools")],
        );
    }

    #[test]
    fn optional_limits_parse_disabled_specified_and_invalid_values() {
        assert_eq!(optional_limit(Some(""), Some(42)), None);
        assert_eq!(optional_limit(Some("123"), Some(42)), Some(123));
        assert_eq!(optional_limit(Some("not-a-number"), Some(42)), Some(42));
        assert_eq!(optional_limit(None, Some(42)), Some(42));
    }

    #[test]
    fn parse_hardening_mode_handles_all_variants() {
        assert_eq!(parse_hardening_mode("off"), Some(HardeningMode::Off));
        assert_eq!(
            parse_hardening_mode("besteffort"),
            Some(HardeningMode::BestEffort)
        );
        assert_eq!(
            parse_hardening_mode("enforce"),
            Some(HardeningMode::Enforce)
        );
        assert_eq!(parse_hardening_mode("BOGUS"), None);
    }
}
