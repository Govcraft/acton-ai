//! Writing a run's record to disk.
//!
//! The record itself is the library's [`RunRecord`]: every request, every
//! tool call, timing and cost. This module decides where the file goes and
//! fills in what only the CLI knows — which job ran, how it ended, and the
//! provider, settings and configuration it ran under — so that the file on
//! its own is enough to explain the run and to run it again.

use crate::cli::error::CliError;
use crate::cli::runtime::CliRuntime;
use crate::cli::trust::Trust;
use crate::config::CliFileConfig;
use crate::messages::StopReason;
use crate::record::{RunRecord, RunRecorder};
use crate::types::TurnId;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// A record being kept for one run.
pub(super) struct Recording {
    /// What the prompt writes into.
    pub(super) recorder: RunRecorder,
    /// The run's identity, which is also its turn's.
    pub(super) id: TurnId,
    /// Where the record goes, when it was asked for.
    record: Option<PathBuf>,
    /// Where the ATIF trajectory goes, when it was asked for.
    trajectory: Option<PathBuf>,
}

/// The files a finished run left behind.
#[derive(Debug, Default)]
pub(super) struct Written {
    /// The run record.
    pub(super) record: Option<PathBuf>,
    /// The ATIF trajectory.
    pub(super) trajectory: Option<PathBuf>,
}

impl Written {
    /// One line per file, for the terminal.
    pub(super) fn lines(&self) -> Vec<String> {
        [("record", &self.record), ("trajectory", &self.trajectory)]
            .into_iter()
            .filter_map(|(what, path)| {
                path.as_ref()
                    .map(|path| format!("{what}: {}", path.display()))
            })
            .collect()
    }
}

impl Recording {
    /// Starts a record when a flag or the config asks for one.
    ///
    /// A flag wins and is read relative to the current directory. The
    /// config's path is relative to the config file, like every other path
    /// in it. A directory receives one record per run, named so that a
    /// plain listing sorts by time. The trajectory is always a single file.
    pub(super) async fn plan(
        record: Option<&Path>,
        trajectory: Option<&Path>,
        cli: Option<&CliFileConfig>,
        config_dir: &Path,
        job: &str,
        rt: &CliRuntime,
    ) -> Option<Self> {
        let target = match (record, cli.and_then(|cli| cli.record.as_deref())) {
            (Some(path), _) => Some(path.to_path_buf()),
            (None, Some(path)) => Some(config_dir.join(path)),
            (None, None) => None,
        };
        if target.is_none() && trajectory.is_none() {
            return None;
        }
        let id = TurnId::new();
        let record = target.map(|target| {
            if names_a_directory(&target) {
                target.join(file_name(job, &id))
            } else {
                target
            }
        });
        Some(Self {
            recorder: rt.ai.record_run().await,
            id,
            record,
            trajectory: trajectory.map(Path::to_path_buf),
        })
    }

    /// Takes the record, complete or not, and writes the files that were
    /// asked for. Returns where they went.
    ///
    /// A run that never reached a model has a record and no trajectory.
    pub(super) async fn finish(self, meta: &RunMeta<'_>) -> Result<Written, CliError> {
        let Self {
            recorder,
            record: record_path,
            trajectory: trajectory_path,
            ..
        } = self;
        let mut record: RunRecord = recorder.finish().await.map_err(|error| {
            CliError::configuration(format!("could not read the run record: {error}"))
        })?;
        // The settings each request was sent with include the provider's
        // own request fields, which is one more place a credential can sit.
        let sent = record
            .rounds
            .iter_mut()
            .filter_map(|round| round.sampling.as_mut())
            .chain(record.sampling.as_mut());
        for sampling in sent {
            sampling.extra_body =
                crate::cli::commands::config::scrub_extra_body(&sampling.extra_body);
        }
        record.meta = serde_json::to_value(meta).map_err(|error| {
            CliError::configuration(format!("could not describe the run: {error}"))
        })?;

        let mut written = Written::default();
        if let Some(path) = record_path {
            write_whole(&path, "run record", &record)?;
            written.record = Some(path);
        }
        if let (Some(path), Some(trajectory)) = (trajectory_path, record.to_atif()) {
            write_whole(&path, "trajectory", &trajectory)?;
            written.trajectory = Some(path);
        }
        Ok(written)
    }
}

/// Writes `value` as pretty JSON, whole or not at all: beside its final
/// name first, then moved into place, so a reader never finds half a file.
fn write_whole(path: &Path, what: &str, value: &impl Serialize) -> Result<(), CliError> {
    let failed = |error: &dyn std::fmt::Display| {
        CliError::configuration(format!(
            "could not write the {what} to '{}': {error}",
            path.display()
        ))
    };
    let mut body = serde_json::to_vec_pretty(value).map_err(|error| failed(&error))?;
    body.push(b'\n');

    let directory = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    std::fs::create_dir_all(directory).map_err(|error| failed(&error))?;
    let mut partial = path.to_path_buf().into_os_string();
    partial.push(format!(".{}.partial", std::process::id()));
    let partial = PathBuf::from(partial);
    write_private(&partial, &body)
        .and_then(|()| std::fs::rename(&partial, path))
        .map_err(|error| {
            let _ = std::fs::remove_file(&partial);
            failed(&error)
        })
}

/// Writes a file that only its owner can read.
///
/// A record holds everything the run saw: prompts, file contents, command
/// output. On a shared machine that is not for other accounts to read, so
/// the file does not take the looser mode a new file usually gets.
fn write_private(path: &Path, body: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;

    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    // A file left behind by an earlier attempt keeps the mode it had.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    file.write_all(body)
}

/// An existing directory, or a path written like one.
fn names_a_directory(path: &Path) -> bool {
    path.is_dir()
        || path
            .as_os_str()
            .to_string_lossy()
            .ends_with(std::path::MAIN_SEPARATOR)
        || path.as_os_str().to_string_lossy().ends_with('/')
}

/// `20261225T101500Z-<job>-<id>.json`: sorts by time, says what ran, and
/// cannot collide with a run that started in the same second.
fn file_name(job: &str, id: &TurnId) -> String {
    let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%SZ");
    let job: String = job
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let id = id.to_string();
    let short = &id[id.len().saturating_sub(8)..];
    format!("{stamp}-{job}-{short}.json")
}

/// What the CLI knows about a run that the prompt loop does not.
#[derive(Serialize)]
pub(super) struct RunMeta<'a> {
    /// The run's id. The audit trail and the lifecycle events carry the
    /// same value as the turn id.
    pub(super) id: String,
    pub(super) acton_ai_version: &'static str,
    pub(super) command: &'static str,
    pub(super) job: &'a str,
    pub(super) status: RunStatus,
    /// The message the command failed with.
    pub(super) error: Option<String>,
    pub(super) stop_reason: Option<StopReason>,
    /// The answer as `--json` reports it: `text`, `value` or `tool_call`.
    pub(super) answer: Option<serde_json::Value>,
    pub(super) provider: ProviderMeta,
    pub(super) settings: Settings,
    pub(super) input: Input<'a>,
    pub(super) config: ConfigMeta,
    pub(super) platform: Platform,
}

/// How the command ended.
#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub(super) enum RunStatus {
    Completed,
    Failed,
}

/// The provider the run was addressed to. Each round names the one that
/// actually served it, which failover can make a different one.
#[derive(Serialize)]
pub(super) struct ProviderMeta {
    name: String,
    #[serde(rename = "type")]
    kind: Option<String>,
    model: Option<String>,
    base_url: Option<String>,
}

/// The switches that decide what a run may do.
#[derive(Serialize)]
pub(super) struct Settings {
    max_tool_rounds: usize,
    workspace: PathBuf,
    approval: crate::config::ApprovalMode,
    sandbox: bool,
    /// The `AGENTS.md` files that joined the system prompt: path and
    /// content hash. Their text is in the first message.
    instruction_files: Vec<crate::audit::ContextSource>,
}

/// What the operator fed the job.
#[derive(Serialize)]
pub(super) struct Input<'a> {
    pub(super) params: BTreeMap<&'a str, &'a str>,
    pub(super) stdin: Option<&'a str>,
}

/// The configuration in force, credentials removed.
#[derive(Serialize)]
pub(super) struct ConfigMeta {
    /// The config file that was loaded, when one was.
    file: Option<PathBuf>,
    /// The whole configuration after `--set` and `--unset`, as
    /// `acton-ai config --json` prints it.
    effective: crate::config::ActonAIConfig,
}

#[derive(Serialize)]
pub(super) struct Platform {
    os: &'static str,
    arch: &'static str,
}

impl ProviderMeta {
    pub(super) fn of(rt: &CliRuntime, requested: Option<&str>) -> Self {
        let name = requested
            .unwrap_or_else(|| rt.ai.default_provider_name())
            .to_string();
        let configured = rt.effective_config().providers.get(&name);
        Self {
            kind: configured.map(|provider| provider.provider_type.clone()),
            model: rt.ai.provider_model(&name).map(str::to_string),
            base_url: configured.and_then(|provider| provider.base_url.clone()),
            name,
        }
    }
}

impl Settings {
    pub(super) fn of(rt: &CliRuntime, trust: &Trust, max_tool_rounds: usize) -> Self {
        Self {
            max_tool_rounds,
            workspace: trust.workspace.clone(),
            approval: trust.approval,
            sandbox: rt.ai.sandbox_config().is_some(),
            instruction_files: rt.context_sources(),
        }
    }
}

impl ConfigMeta {
    pub(super) fn of(rt: &CliRuntime, file: Option<&Path>) -> Self {
        Self {
            // Absolute, so the record still says which file after it has
            // been moved away from the directory the run started in.
            file: file.map(|path| std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())),
            effective: rt.effective_config().clone(),
        }
    }
}

impl Platform {
    pub(super) const fn current() -> Self {
        Self {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_is_one_that_exists_or_is_written_with_a_trailing_slash() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(names_a_directory(dir.path()));
        assert!(names_a_directory(Path::new("runs/")));
        assert!(!names_a_directory(&dir.path().join("run.json")));
    }

    #[test]
    fn file_names_sort_by_time_and_survive_odd_job_names() {
        let id = TurnId::new();
        let name = file_name("nightly/report v2", &id);
        assert!(name.ends_with(".json"), "{name}");
        assert!(name.contains("-nightly_report_v2-"), "{name}");
        assert_eq!(name.find('T'), Some(8), "{name}");
        assert!(!name.contains('/'), "{name}");
    }
}
