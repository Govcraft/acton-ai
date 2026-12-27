//! Where the record of a run goes.
//!
//! The record itself is the library's: every request, every tool call,
//! timing and cost, what the job was and the configuration it ran under. It
//! is written while the run goes as well as when it ends. This module
//! decides which file that is, from a flag or the configuration.

use std::path::{Path, PathBuf};

use crate::job::JobInput;
use crate::types::TurnId;

/// The files a run is to leave.
pub(super) struct RecordTo {
    record: Option<PathBuf>,
    trajectory: Option<PathBuf>,
}

impl RecordTo {
    /// Where the run `id` of `job` leaves its record and its trajectory. A
    /// directory receives one record per run, named so that a plain listing
    /// sorts by time. The trajectory is always a single file.
    pub(super) fn decide(
        record: Option<&Path>,
        trajectory: Option<&Path>,
        job: &str,
        id: &TurnId,
    ) -> Self {
        let record = record.map(|target| {
            if names_a_directory(target) {
                target.join(file_name(job, id))
            } else {
                target.to_path_buf()
            }
        });
        Self {
            record,
            trajectory: trajectory.map(Path::to_path_buf),
        }
    }

    /// Whether anybody asked for a file.
    pub(super) const fn asked(&self) -> bool {
        self.record.is_some() || self.trajectory.is_some()
    }

    /// Has the run on `input` leave them.
    pub(super) fn laid_on(&self, mut input: JobInput) -> JobInput {
        if let Some(file) = &self.record {
            input = input.record_to(file);
        }
        if let Some(file) = &self.trajectory {
            input = input.trajectory_to(file);
        }
        input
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
