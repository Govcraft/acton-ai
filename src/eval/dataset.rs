//! The dataset of an evaluation and which file it was.

use std::path::Path;

use super::error::{EvalError, EvalErrorKind, EvalFile};
use super::results::DatasetInfo;
use crate::case::Dataset;

/// A dataset read from its file.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DatasetFile {
    /// The cases.
    pub dataset: Dataset,
    /// Which file it was, as the results say it.
    pub info: DatasetInfo,
}

impl DatasetFile {
    /// Reads the dataset at `path`.
    ///
    /// This reads the file on the calling thread. In an actor or a task,
    /// call it through `tokio::task::spawn_blocking`.
    ///
    /// # Errors
    ///
    /// When the file cannot be read, or a line of it is no case.
    pub fn read(path: &Path) -> Result<Self, EvalError> {
        let wrong = |kind| EvalError::new(EvalFile::Dataset, path, kind);
        let bytes = std::fs::read(path).map_err(|error| {
            wrong(EvalErrorKind::NotRead {
                why: error.to_string(),
            })
        })?;
        let text = std::str::from_utf8(&bytes).map_err(|error| {
            wrong(EvalErrorKind::NotText {
                why: error.to_string(),
            })
        })?;
        let dataset =
            Dataset::parse(text).map_err(|error| wrong(EvalErrorKind::NotADataset(error)))?;
        Ok(Self {
            info: DatasetInfo {
                path: path.display().to_string(),
                blake3: blake3::hash(&bytes).to_hex().to_string(),
                cases: dataset.cases.len(),
            },
            dataset,
        })
    }
}
