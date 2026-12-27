//! What is kept about configuration files, apart from the files.
//!
//! Two things: a lock for each file that was ever changed, so that two
//! programs changing one file take turns, and what the person agreed to in
//! a project's own file. Neither is kept beside the configuration.

use std::path::{Path, PathBuf};

/// The folder of locks, under the folder that holds them.
const LOCKS: &str = "config-locks";

/// The file of agreements, under the folder that holds it.
const AGREED: &str = "agreed-project-configs";

/// Where the locks and the agreements are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ConfigRecords {
    /// The folder of locks, or why there is none.
    pub(crate) locks: Result<PathBuf, String>,
    /// The file of agreements. `None` where the platform has no
    /// configuration folder.
    pub(crate) agreed: Option<PathBuf>,
}

impl ConfigRecords {
    /// The person's own: the locks in their data folder, which only they
    /// can write to and which does not move with `TMPDIR`, the agreements
    /// in their configuration folder.
    #[must_use]
    pub(crate) fn own() -> Self {
        Self {
            locks: dirs::data_dir()
                .map(|data| data.join("acton-ai").join(LOCKS))
                .ok_or_else(|| "this machine names no data directory to keep one in".to_string()),
            agreed: crate::config::xdg_config_dir().map(|folder| folder.join(AGREED)),
        }
    }

    /// Both in `folder`.
    #[must_use]
    pub(crate) fn kept_in(folder: &Path) -> Self {
        Self {
            locks: Ok(folder.join(LOCKS)),
            agreed: Some(folder.join(AGREED)),
        }
    }

    /// Both in `folder` where one is named, else the person's own.
    #[must_use]
    pub(crate) fn kept_in_or_own(folder: Option<&Path>) -> Self {
        folder.map_or_else(Self::own, Self::kept_in)
    }
}

impl Default for ConfigRecords {
    fn default() -> Self {
        Self::own()
    }
}
