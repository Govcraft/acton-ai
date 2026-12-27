//! Linux-specific OS hardening for the process sandbox child.
//!
//! This module is only compiled on Linux. Callers on other platforms get a
//! no-op `apply` shim from [`super`] so they can invoke
//! `super::hardening::apply(cfg)` unconditionally.
//!
//! When the `sandbox-hardening` feature is enabled we install:
//!
//! - a **landlock** ruleset that confines the child to read-only access on
//!   standard system paths (`/usr`, `/lib`, `/lib64`, `/bin`, `/sbin`,
//!   `/etc`, `/sys/kernel`, `/proc`), read/write access on a handful of
//!   character devices (`/dev/null` and friends, without which no
//!   subprocess can be spawned at all), plus read/write access on `$TMPDIR`
//!   and the current working directory — which for a confined call is the
//!   root the parent handed it, and otherwise a throwaway directory, plus
//!   whatever [`ProcessSandboxConfig::read_exec_paths`] and
//!   [`ProcessSandboxConfig::read_write_paths`] declare;
//! - a **seccomp** filter that returns `EPERM` for a small set of dangerous
//!   syscalls (`ptrace`, `keyctl`, `mount`, `umount2`, `reboot`,
//!   `kexec_load`, `init_module`, `finit_module`, `delete_module`, `bpf`,
//!   `perf_event_open`).
//!
//! Each step is best-effort. When [`crate::HardeningMode::BestEffort`] is in
//! effect, individual failures are logged and execution continues. When
//! [`crate::HardeningMode::Enforce`] is in effect, any failure propagates as a
//! [`SandboxError`]. [`crate::HardeningMode::Off`] short-circuits the
//! entire routine.
//!
//! Note what the built-in list does *not* cover: anything a user installed
//! under their home directory. A `uv`, `cargo` or `pnpm` on `PATH` at
//! `~/.local/bin` is found by the shell and then refused by the kernel,
//! surfacing as a bare `Permission denied` with no hint of landlock in it.
//! That is what the declared path lists are for, and why they are honest
//! configuration rather than an inferred default: widening the boundary is
//! the operator's call.
//!
//! This module is reachable only when `target_os = "linux"`: its parent
//! declares it as `#[cfg(target_os = "linux")] pub mod hardening;`. On
//! other platforms, [`super`] provides a no-op `apply` stub with the same
//! signature.

#[cfg(feature = "sandbox-hardening")]
use super::config::HardeningMode;
use super::config::ProcessSandboxConfig;
use crate::SandboxError;

/// Apply Landlock and seccomp policy on the calling thread.
///
/// # Errors
///
/// Returns an error when an installation step fails in enforce mode.
#[cfg(feature = "sandbox-hardening")]
pub fn apply(cfg: &ProcessSandboxConfig) -> Result<(), SandboxError> {
    if cfg.hardening == HardeningMode::Off {
        return Ok(());
    }
    apply_landlock(cfg)?;
    apply_seccomp(cfg)?;
    Ok(())
}

/// Hardening is disabled in this build. This function always succeeds.
#[cfg(not(feature = "sandbox-hardening"))]
pub fn apply(_cfg: &ProcessSandboxConfig) -> Result<(), SandboxError> {
    Ok(())
}

/// Whether this system can keep a process out of a folder, asked of the
/// kernel itself.
///
/// Making a set of rules asks the kernel whether it has landlock, and limits
/// nothing: only a set that a process takes on for itself does that.
#[cfg(feature = "sandbox-hardening")]
#[must_use]
pub fn system_confines() -> bool {
    use landlock::{
        Access as _, AccessFs, CompatLevel, Compatible as _, Ruleset, RulesetAttr as _, ABI,
    };

    Ruleset::default()
        .set_compatibility(CompatLevel::HardRequirement)
        .handle_access(AccessFs::from_all(ABI::V1))
        .and_then(Ruleset::create)
        .is_ok()
}

/// Whether this build can keep a process out of a folder. Without hardening
/// it cannot.
#[cfg(not(feature = "sandbox-hardening"))]
#[must_use]
pub const fn system_confines() -> bool {
    false
}

#[cfg(feature = "sandbox-hardening")]
fn apply_landlock(cfg: &ProcessSandboxConfig) -> Result<(), SandboxError> {
    use std::path::Path;

    use landlock::{Access, AccessFs, Ruleset, RulesetAttr, RulesetStatus, ABI};

    // The newest file rights this ruleset knows how to grant. The first
    // version of landlock cannot refuse `truncate(2)` or a rename across
    // directories, so pinning to it left a child able to empty a file it
    // could not open. The landlock crate drops whatever the running kernel
    // is too old to enforce, so asking for more than it has is safe: an
    // older kernel gets the boundary it can give, never an error.
    //
    // Stops at V3 on purpose. Later versions add rights over network ports
    // and device ioctls, which this ruleset neither grants nor means to
    // refuse.
    let abi = ABI::V3;
    let read_paths: &[&str] = &[
        "/usr",
        "/lib",
        "/lib64",
        "/bin",
        "/sbin",
        "/etc",
        "/sys/kernel",
    ];
    // Character devices a spawned process cannot do without: `/dev/null`
    // alone is opened by every `Stdio::null()` redirect, so without it the
    // child cannot start a subprocess at all. These are granted file-level
    // read+write, which for a character device is the whole of its use.
    let device_paths: &[&str] = &[
        "/dev/null",
        "/dev/zero",
        "/dev/full",
        "/dev/random",
        "/dev/urandom",
    ];

    // Process metadata a shell and the tools it runs read routinely
    // (`/proc/self/*`, `/proc/meminfo`); read-only, and only where it exists.
    let proc_paths: &[&str] = &["/proc"];

    let read_access = AccessFs::from_read(abi);
    // `Truncate` because a shell opens `> /dev/null` with `O_TRUNC`, which a
    // kernel that enforces the right would otherwise refuse.
    let device_access = AccessFs::ReadFile | AccessFs::WriteFile | AccessFs::Truncate;
    let rw_access = AccessFs::from_all(abi);

    let mut ruleset = match Ruleset::default()
        .handle_access(AccessFs::from_all(abi))
        .and_then(Ruleset::create)
    {
        Ok(rs) => rs,
        Err(err) => {
            return hardening_failure(cfg, format!("landlock: failed to create ruleset: {err}"));
        }
    };

    // Resolved once: a kept-out directory is compared by where it really
    // is, so a link to it, or to a directory above it, is no way in.
    let kept_out: Vec<std::path::PathBuf> = cfg
        .kept_out_paths
        .iter()
        // One that does not exist keeps nothing out: there is nothing in
        // it, and splitting the folders above it would cost the child the
        // right to create files there for no gain.
        .filter_map(|path| path.canonicalize().ok())
        .collect();
    let file_access = AccessFs::from_file(abi);
    let grant = |ruleset: &mut landlock::RulesetCreated,
                 path: &Path,
                 access: landlock::BitFlags<AccessFs>,
                 label: &str|
     -> Result<(), SandboxError> {
        for granted in grants(path, &kept_out) {
            let access = if granted.is_dir() {
                access
            } else {
                access & file_access
            };
            add_landlock_rule(cfg, ruleset, &granted, access, label)?;
        }
        Ok(())
    };

    for path in read_paths.iter().chain(proc_paths) {
        let path = Path::new(path);
        if !path.exists() {
            continue;
        }
        grant(&mut ruleset, path, read_access, "read")?;
    }

    for path in device_paths {
        let path = Path::new(path);
        if !path.exists() {
            continue;
        }
        add_landlock_rule(cfg, &mut ruleset, path, device_access, "device")?;
    }

    // Directories the operator declared. A read grant carries `Execute` with
    // it under `AccessFs::from_read`, so one entry covers both finding a
    // binary and running it.
    for path in &cfg.read_exec_paths {
        if !declared_path_exists(path, "read_exec_paths") {
            continue;
        }
        grant(&mut ruleset, path, read_access, "read-exec")?;
    }

    let mut rw_paths: Vec<String> = Vec::new();
    if let Ok(tmp) = std::env::var("TMPDIR") {
        rw_paths.push(tmp);
    } else {
        rw_paths.push("/tmp".to_string());
    }
    if let Ok(cwd) = std::env::current_dir() {
        rw_paths.push(cwd.to_string_lossy().into_owned());
    }

    for path in &rw_paths {
        let path = Path::new(path);
        if !path.exists() {
            continue;
        }
        grant(&mut ruleset, path, rw_access, "rw")?;
    }

    for path in &cfg.read_write_paths {
        if !declared_path_exists(path, "read_write_paths") {
            continue;
        }
        grant(&mut ruleset, path, rw_access, "read-write")?;
    }

    match ruleset.restrict_self() {
        Ok(status) => {
            if status.ruleset == RulesetStatus::NotEnforced {
                return hardening_failure(
                    cfg,
                    "landlock: kernel reports ruleset not enforced".to_string(),
                );
            }
            Ok(())
        }
        Err(err) => hardening_failure(cfg, format!("landlock: restrict_self failed: {err}")),
    }
}

/// What to grant so that everything under `root` is reachable except the
/// `kept_out` directories, which are given as their real paths.
///
/// Landlock allows a directory and all below it, and cannot take one back.
/// So a root that contains a kept-out directory is not granted: each of its
/// entries is, and the entry that leads to the kept-out directory is opened
/// up the same way. A root that is a kept-out directory, or lies inside
/// one, grants nothing.
///
/// A link is never granted. A rule is made by opening the path, which
/// follows a link, so a link to a directory above a kept-out one would
/// grant it whole. Nothing is lost: what a link points at is reached by
/// its real path, and is granted or not there.
///
/// Reads the directories on the way down, and no others.
#[must_use]
pub fn grants(root: &std::path::Path, kept_out: &[std::path::PathBuf]) -> Vec<std::path::PathBuf> {
    let Ok(real) = root.canonicalize() else {
        return Vec::new();
    };
    if kept_out.iter().any(|kept| real.starts_with(kept)) {
        return Vec::new();
    }
    if !kept_out.iter().any(|kept| kept.starts_with(&real)) {
        return vec![real];
    }
    let Ok(entries) = std::fs::read_dir(&real) else {
        return Vec::new();
    };
    let mut granted = Vec::new();
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_symlink() {
            continue;
        }
        let path = entry.path();
        if kind.is_dir() {
            granted.extend(grants(&path, kept_out));
        } else {
            granted.push(path);
        }
    }
    granted
}

/// Whether a path an operator declared is actually there.
///
/// A missing entry is a typo or a tool that was never installed, not a
/// hardening failure: the ruleset that results is *narrower* than asked for,
/// so it cannot widen the boundary. It is warned about rather than skipped
/// in silence, because an unexplained `Permission denied` later is exactly
/// the failure this configuration exists to prevent — and it is warned about
/// in every mode, so `enforce` does not abort a whole deployment over a
/// directory that has not been created yet.
#[cfg(feature = "sandbox-hardening")]
fn declared_path_exists(path: &std::path::Path, field: &str) -> bool {
    if path.exists() {
        return true;
    }
    tracing::warn!(
        target: "acton_sandbox",
        "landlock: {field} names '{}', which does not exist; skipping the rule",
        path.display(),
    );
    false
}

#[cfg(feature = "sandbox-hardening")]
fn add_landlock_rule<A>(
    cfg: &ProcessSandboxConfig,
    ruleset: &mut landlock::RulesetCreated,
    path: &std::path::Path,
    access: A,
    label: &str,
) -> Result<(), SandboxError>
where
    A: Into<landlock::BitFlags<landlock::AccessFs>>,
{
    use landlock::{PathBeneath, PathFd, RulesetCreatedAttr};

    let display = path.display();
    match PathFd::new(path) {
        Ok(fd) => {
            if let Err(err) = ruleset.add_rule(PathBeneath::new(fd, access)) {
                hardening_failure(
                    cfg,
                    format!("landlock: failed to add {label} rule for {display}: {err}"),
                )?;
            }
            Ok(())
        }
        Err(err) => hardening_failure(cfg, format!("landlock: failed to open {display}: {err}")),
    }
}

#[cfg(feature = "sandbox-hardening")]
fn apply_seccomp(cfg: &ProcessSandboxConfig) -> Result<(), SandboxError> {
    use std::convert::TryInto;

    use seccompiler::{apply_filter, BpfProgram, SeccompAction, SeccompFilter, TargetArch};

    let arch: TargetArch = match std::env::consts::ARCH {
        "x86_64" => TargetArch::x86_64,
        "aarch64" => TargetArch::aarch64,
        other => {
            return hardening_failure(
                cfg,
                format!("seccomp: unsupported target architecture: {other}"),
            );
        }
    };

    // Syscall numbers are architecture-dependent. Resolve them via libc's
    // pre-resolved constants. `libc` is a Linux-only, feature-gated dep.
    let denied: &[i64] = &[
        libc::SYS_ptrace,
        libc::SYS_keyctl,
        libc::SYS_mount,
        libc::SYS_umount2,
        libc::SYS_reboot,
        libc::SYS_kexec_load,
        libc::SYS_init_module,
        libc::SYS_finit_module,
        libc::SYS_delete_module,
        libc::SYS_bpf,
        libc::SYS_perf_event_open,
    ];

    let rules = denied
        .iter()
        .map(|nr| (*nr, Vec::new()))
        .collect::<std::collections::BTreeMap<_, _>>();

    let filter = match SeccompFilter::new(
        rules,
        SeccompAction::Allow,
        SeccompAction::Errno(libc::EPERM as u32),
        arch,
    ) {
        Ok(f) => f,
        Err(err) => {
            return hardening_failure(cfg, format!("seccomp: failed to build filter: {err}"));
        }
    };

    let program: BpfProgram = match filter.try_into() {
        Ok(p) => p,
        Err(err) => {
            return hardening_failure(cfg, format!("seccomp: failed to compile filter: {err}"));
        }
    };

    if let Err(err) = apply_filter(&program) {
        return hardening_failure(cfg, format!("seccomp: apply_filter failed: {err}"));
    }

    Ok(())
}

#[cfg(feature = "sandbox-hardening")]
fn hardening_failure(cfg: &ProcessSandboxConfig, message: String) -> Result<(), SandboxError> {
    match cfg.hardening {
        HardeningMode::Enforce => Err(SandboxError::new(message)),
        HardeningMode::BestEffort => {
            tracing::warn!(target: "acton_sandbox", "{}", message);
            Ok(())
        }
        HardeningMode::Off => Ok(()),
    }
}

#[cfg(all(test, feature = "sandbox-hardening"))]
mod tests {
    use super::*;

    #[test]
    fn apply_off_is_ok() {
        let cfg = ProcessSandboxConfig {
            hardening: HardeningMode::Off,
            ..Default::default()
        };
        assert!(apply(&cfg).is_ok());
    }

    #[test]
    fn apply_does_not_panic_when_off() {
        // Installing landlock/seccomp in the test process would permanently
        // restrict the test runner. HardeningMode::Off exercises the
        // dispatch path without touching the kernel. End-to-end coverage
        // lives in an integration test that spawns a child process.
        let cfg = ProcessSandboxConfig {
            hardening: HardeningMode::Off,
            ..Default::default()
        };
        assert!(apply(&cfg).is_ok());
    }
}
