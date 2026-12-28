//! Why a turn cannot be run again.

use std::fmt;
use std::path::PathBuf;

use super::{NeedsYes, NotOnRecord};
use crate::case::CaseError;

/// Why runs cannot be planned or started.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct AgainError {
    /// What is in the way.
    pub kind: AgainErrorKind,
}

/// What is in the way of running a turn again.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum AgainErrorKind {
    /// So many runs cannot be asked for at once.
    HowMany {
        /// How many were asked for.
        asked: usize,
        /// The most there can be.
        most: usize,
    },
    /// The turn's record does not hold what a run needs.
    NotARecord(CaseError),
    /// The runtime has no provider to ask.
    NoProvider,
    /// The provider's API has no field for a setting the turn was sent
    /// with. Says which, and what to do.
    SettingRefused(String),
    /// There is no such plan: it was started before, a newer plan for the
    /// conversation took its place, or it was never made.
    NoPlan,
    /// The person has to agree to these first.
    NotAgreed {
        /// What was not agreed to.
        missing: Vec<NeedsYes>,
    },
    /// The turn has another check than the plan was made with. The plan is
    /// dropped: make a new one, and show the person that.
    CheckChanged,
    /// The chat is not set any more as it was when a compared plan was
    /// made, or the start doesn't say
    /// [how it is set](super::StartRuns::set_as). The plan is dropped: make
    /// a new one, and show the person that.
    SetupChanged,
    /// Runs as the chat is set now would be sent the same as runs as the
    /// turn is recorded.
    NothingDiffers,
    /// The person is yet to be asked about instruction files, such as an
    /// `AGENTS.md` that was edited. Runs as the chat is set now would go
    /// without them, and that is not what the next question is sent with
    /// once they have answered. Ask first.
    FilesWait {
        /// The files.
        files: Vec<PathBuf>,
    },
    /// The model that answered the turn is not to be had any more, so runs
    /// as recorded cannot be compared with others.
    ModelGone {
        /// The model.
        model: String,
    },
    /// The record doesn't say this of what the turn was sent, so runs as
    /// recorded cannot be compared with others.
    NotComparable {
        /// What it lacks.
        missing: Vec<NotOnRecord>,
    },
    /// [`PlanTurn`](super::PlanTurn) was sent, and the actor was not told
    /// [where to read](super::RunsConfig::reading).
    NothingToRead,
    /// There is no record of the turn, or of any turn of the conversation.
    NotOnRecord,
    /// The turn still runs, and only a turn that is over can run again.
    StillRuns,
    /// The turn's record cannot be read.
    RecordNotRead {
        /// Why.
        why: String,
    },
    /// The record does not say in which folder the turn's tools worked.
    NoWorkspace,
    /// The folder the turn's tools worked in is not there any more.
    WorkspaceGone {
        /// The folder.
        workspace: PathBuf,
    },
    /// The turn's check cannot be read.
    CheckNotRead {
        /// Why.
        why: String,
    },
    /// The actor stopped while it was planning.
    Stopped,
}

impl From<AgainErrorKind> for AgainError {
    fn from(kind: AgainErrorKind) -> Self {
        Self { kind }
    }
}

impl fmt::Display for AgainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.kind.fmt(f)
    }
}

impl fmt::Display for AgainErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HowMany { asked, most } => {
                write!(f, "a turn is run again from 1 to {most} times, not {asked}")
            }
            Self::NotARecord(why) => why.fmt(f),
            Self::SettingRefused(why) => f.write_str(why),
            Self::NoProvider => f.write_str("there is no provider to ask"),
            Self::NoPlan => f.write_str("there is no such plan to start"),
            Self::NotAgreed { missing } => {
                f.write_str("the runs wait for a yes: ")?;
                for (at, reason) in missing.iter().enumerate() {
                    if at > 0 {
                        f.write_str(", and ")?;
                    }
                    reason.fmt(f)?;
                }
                Ok(())
            }
            Self::CheckChanged => f.write_str("its check changed since the runs were planned"),
            Self::SetupChanged => {
                f.write_str("the chat is set differently since the runs were planned")
            }
            Self::NothingDiffers => f.write_str("the chat is set as it was for the turn"),
            Self::FilesWait { files } => {
                f.write_str("nobody has said yet whether to use ")?;
                for (at, file) in files.iter().enumerate() {
                    if at > 0 {
                        f.write_str(" or ")?;
                    }
                    file.display().fmt(f)?;
                }
                Ok(())
            }
            Self::ModelGone { model } => write!(
                f,
                "the model that answered the turn, {model}, is not set up any more, so there is \
                 nothing to compare with"
            ),
            Self::NotComparable { missing } => {
                f.write_str("the turn's record does not say ")?;
                for (at, part) in missing.iter().enumerate() {
                    if at > 0 {
                        f.write_str(" or ")?;
                    }
                    part.fmt(f)?;
                }
                f.write_str(", so there is nothing to compare with")
            }
            Self::NothingToRead => f.write_str("nothing says where the turns are recorded"),
            Self::NotOnRecord => f.write_str("the turn is not on record"),
            Self::StillRuns => f.write_str("the turn still runs"),
            Self::RecordNotRead { why } => write!(f, "the turn's record cannot be read: {why}"),
            Self::NoWorkspace => {
                f.write_str("its record does not say in which folder its tools worked")
            }
            Self::WorkspaceGone { workspace } => write!(
                f,
                "the folder its tools worked in, {}, is not there any more",
                workspace.display()
            ),
            Self::CheckNotRead { why } => write!(f, "the turn's check cannot be read: {why}"),
            Self::Stopped => f.write_str("it stopped before the runs were planned"),
        }
    }
}

impl std::error::Error for AgainError {}
