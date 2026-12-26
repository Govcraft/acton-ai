//! Writing a run's record to disk.
//!
//! The record itself is the library's [`RunRecord`]: every request, every
//! tool call, timing and cost. This module decides where the file goes and
//! fills in what only the CLI knows — which job ran, how it ended, and the
//! provider, settings and configuration it ran under — so that the file on
//! its own is enough to explain the run and to run it again.
//!
//! The files are written by the library's record writer, while the run goes
//! as well as when it ends, so a run that is killed leaves them as they
//! stood.

use crate::cli::runtime::CliRuntime;
use crate::cli::trust::Trust;
use crate::config::CliFileConfig;
pub(super) use crate::record::meta::{
    ConfigMeta, EvalRef, Input, Platform, ProviderMeta, RunMeta, RunStatus, Settings,
};
pub(super) use crate::record::writer::{write_whole, Recording, Written};
use crate::record::writer::{Files, LiveSecrets};
use crate::record::MemoryUse;
use crate::types::TurnId;
use std::path::{Path, PathBuf};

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
        let files = Files {
            record,
            trajectory: trajectory.map(Path::to_path_buf),
            secrets: rt.record_secrets().await,
            live: LiveSecrets::of(&rt.ai),
        };
        Some(Self::start(&rt.ai, id, files).await)
    }

    /// Starts a record for one run among many, which the caller reads when
    /// the run is over. `record` is the file it is also written to.
    pub(super) async fn of_one(record: Option<PathBuf>, rt: &CliRuntime) -> Self {
        let files = Files {
            record,
            trajectory: None,
            secrets: rt.record_secrets().await,
            live: LiveSecrets::of(&rt.ai),
        };
        Self::start(&rt.ai, TurnId::new(), files).await
    }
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

impl ProviderMeta {
    pub(super) fn of(rt: &CliRuntime, requested: Option<&str>) -> Self {
        let name = requested.unwrap_or_else(|| rt.ai.default_provider_name());
        Self::from_config(&rt.ai, rt.effective_config(), name)
    }
}

impl Settings {
    pub(super) fn of(
        rt: &CliRuntime,
        trust: &Trust,
        max_tool_rounds: usize,
        memory: Option<MemoryUse>,
    ) -> Self {
        Self {
            max_tool_rounds,
            workspace: trust.workspace.clone(),
            approval: trust.approval,
            sandbox: rt.ai.sandbox_config().is_some(),
            instruction_files: rt.context_sources(),
            memory,
            tool_history: None,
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
