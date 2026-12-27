//! Where the files of saved conversations lie.

use std::path::{Path, PathBuf};

use super::RecordsConfig;

/// The folders that hold what is kept of conversations beside their
/// session database.
///
/// Every program that opens the same database finds the same files when it
/// takes the names from here: a chat had in the `acton-ai` command has its
/// receipts, and its typed messages, in a desktop application too.
///
/// Each folder holds a file or a folder for each conversation, named by
/// its [`ConversationId`](crate::types::ConversationId). Nothing here looks
/// at the disk or makes a folder.
///
/// ```
/// use acton_ai::record::ChatFiles;
///
/// let files = ChatFiles::beside("/home/me/app/sessions.db");
/// assert_eq!(files.turns, std::path::Path::new("/home/me/app/turns"));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChatFiles {
    /// The [records of turns](super::TurnRecords).
    pub turns: PathBuf,
    /// The [runs](crate::again) made of them again, for
    /// [`RunsConfig`](crate::again::RunsConfig).
    pub runs: PathBuf,
    /// The [files kept](crate::kept_files) before a turn changed them, for
    /// [`KeptFilesConfig`](crate::kept_files::KeptFilesConfig).
    pub kept_files: PathBuf,
    /// The [typed messages](crate::input::TypedMessages).
    pub typed: PathBuf,
}

impl ChatFiles {
    /// The folders beside `database`, where the `acton-ai` command has
    /// them. To put one elsewhere, set its field.
    #[must_use]
    pub fn beside(database: impl AsRef<Path>) -> Self {
        let beside = database
            .as_ref()
            .parent()
            .filter(|folder| !folder.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        Self {
            turns: beside.join("turns"),
            runs: beside.join("again"),
            kept_files: beside.join("kept"),
            typed: beside.join("typed"),
        }
    }

    /// What a [`TurnRecords`](super::TurnRecords) looks after: the records
    /// of turns, and the runs made of them.
    #[must_use]
    pub fn records(&self) -> RecordsConfig {
        RecordsConfig::new(&self.turns).with_runs(&self.runs)
    }

    /// All four, for a [`RecordsRemover`](super::RecordsRemover) that is
    /// alone with the sessions in its runtime.
    ///
    /// Where a [`KeptFiles`](crate::kept_files::KeptFiles) or a
    /// [`TypedMessages`](crate::input::TypedMessages) runs beside the
    /// sessions, it removes its own files.
    #[must_use]
    pub fn to_remove(&self) -> RecordsConfig {
        self.records()
            .with_kept_files(&self.kept_files)
            .with_typed(&self.typed)
    }

    /// All of them.
    #[must_use]
    pub fn all(&self) -> [&Path; 4] {
        [&self.turns, &self.runs, &self.kept_files, &self.typed]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_database_named_without_a_folder_is_in_this_one() {
        let files = ChatFiles::beside("sessions.db");
        assert_eq!(files.typed, Path::new("./typed"));
        assert_eq!(files.records().runs.as_deref(), Some(Path::new("./again")));
    }
}
