//! Why a turn cannot be run again.

use std::fmt;

use super::NeedsYes;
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
            Self::Stopped => f.write_str("it stopped before the runs were planned"),
        }
    }
}

impl std::error::Error for AgainError {}
