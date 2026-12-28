//! Why an evaluation's files cannot be used.

use std::fmt;
use std::path::{Path, PathBuf};

use super::lineup::LINEUP_LAYOUT;
use super::results::RESULTS_LAYOUT;
use crate::case::CaseError;

/// Why a dataset or the results of an evaluation cannot be read.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct EvalError {
    /// What the file was opened as.
    pub file: EvalFile,
    /// The file.
    pub path: PathBuf,
    /// What is wrong with it.
    pub kind: EvalErrorKind,
}

/// What an evaluation reads a file as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvalFile {
    /// The cases to run.
    Dataset,
    /// The results of an earlier run, to compare with.
    Baseline,
    /// The results of a run, to look at.
    Results,
    /// The results of a line-up, to look at.
    Lineup,
}

impl EvalFile {
    /// The layout this version reads such a file in.
    pub(super) const fn layout(self) -> u32 {
        match self {
            Self::Lineup => LINEUP_LAYOUT,
            _ => RESULTS_LAYOUT,
        }
    }
}

/// What is wrong with a file of an evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvalErrorKind {
    /// It cannot be read.
    NotRead {
        /// Why, in the system's words.
        why: String,
    },
    /// The dataset is not UTF-8 text.
    NotText {
        /// Why, in the decoder's words.
        why: String,
    },
    /// The dataset holds something that is no case.
    NotADataset(CaseError),
    /// It is not the results of an evaluation.
    NotResults {
        /// Why, in the parser's words.
        why: String,
    },
    /// It sets several evaluations side by side, as a line-up's
    /// `lineup.json` does. Each of them has results of its own.
    IsALineup {
        /// Their files, those that it names.
        results: Vec<PathBuf>,
    },
    /// The earlier run was stopped before it was done, so it is no measure
    /// for another.
    Interrupted,
    /// The earlier run reached a spending cap, and the trials after it are
    /// counted as failures though they never ran. Version 0.44 and earlier
    /// wrote such files. Its pass rate is too low to be a measure for
    /// another.
    ReachedACap,
    /// It has another layout than this version reads, which is
    /// [`RESULTS_LAYOUT`], or [`LINEUP_LAYOUT`] for a line-up. A higher number was
    /// written by a later version of acton-ai.
    OtherLayout {
        /// The layout it says it has.
        found: u32,
    },
}

impl EvalError {
    pub(super) fn new(file: EvalFile, path: &Path, kind: EvalErrorKind) -> Self {
        Self {
            file,
            path: path.to_path_buf(),
            kind,
        }
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let path = self.path.display();
        match (self.file, &self.kind) {
            (EvalFile::Dataset, EvalErrorKind::NotRead { why }) => {
                return write!(f, "could not read the dataset '{path}': {why}")
            }
            (EvalFile::Dataset, EvalErrorKind::NotText { .. }) => write!(f, "dataset '{path}' ")?,
            (EvalFile::Dataset, _) => write!(f, "dataset '{path}': ")?,
            (EvalFile::Baseline, _) => write!(f, "baseline '{path}': ")?,
            (EvalFile::Results, _) => write!(f, "results '{path}': ")?,
            (EvalFile::Lineup, _) => write!(f, "line-up '{path}': ")?,
        }
        match &self.kind {
            EvalErrorKind::NotRead { why } => f.write_str(why),
            EvalErrorKind::NotText { why } => write!(f, "is not UTF-8 text: {why}"),
            EvalErrorKind::NotADataset(problem) => write!(f, "{problem}"),
            EvalErrorKind::NotResults { why } => {
                let what = match self.file {
                    EvalFile::Lineup => "a line-up's results file",
                    _ => "an eval results file",
                };
                write!(f, "it is not {what}: {why}")
            }
            EvalErrorKind::IsALineup { results } => {
                f.write_str("it is a comparison of several models")?;
                let mut before = ". Give the results of one of them: ";
                for file in results {
                    write!(f, "{before}'{}'", file.display())?;
                    before = " or ";
                }
                Ok(())
            }
            EvalErrorKind::Interrupted => f.write_str(
                "that evaluation was stopped before it was done, so it is no measure for this one",
            ),
            EvalErrorKind::ReachedACap => f.write_str(
                "that evaluation reached a spending cap, and trials that never ran are counted \
                 as failures in it, so it is no measure for this one. Run it again under a \
                 higher cap",
            ),
            EvalErrorKind::OtherLayout { found } => {
                let reads = self.file.layout();
                if *found > reads {
                    f.write_str("it was written by a later version of acton-ai: ")?;
                }
                write!(
                    f,
                    "its schemaVersion is {found}, and this version reads {reads}"
                )
            }
        }
    }
}

impl std::error::Error for EvalError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            EvalErrorKind::NotADataset(problem) => Some(problem),
            _ => None,
        }
    }
}
