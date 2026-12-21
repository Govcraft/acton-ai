use crate::error::ActonAIError;
use std::fmt;

/// Failure to validate, store or perform a portable request.
#[derive(Debug)]
pub enum HostError {
    /// The tool name or code is missing, ambiguous, blocked or invalid.
    Binding(String),
    /// A turn needs an initial host-held transcript.
    EmptyHistory,
    /// Mismatched turn, position, proposal, placement or result.
    UnexpectedRequest,
    /// Admission is paused or the host's configured round limit was reached.
    NotAdmitted,
    /// A provider request may already have been billed. Reconciliation is
    /// required before another attempt.
    InferenceUncertain,
    /// The latest host image is corrupt or belongs to a different contract.
    InvalidCheckpoint,
    /// Unable to commit a durable image.
    Storage(std::io::Error),
    /// A runtime, approval, accounting or provider operation failed.
    Runtime(Box<ActonAIError>),
    /// Invalid portable frame.
    Protocol(acton_ai_core::Error),
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Binding(name) => write!(f, "invalid or disallowed tool binding for {name:?}"),
            Self::EmptyHistory => f.write_str("a turn needs a host-held transcript"),
            Self::UnexpectedRequest => f.write_str("request does not match the current proposal"),
            Self::NotAdmitted => f.write_str("host is not admitting this step"),
            Self::InferenceUncertain => {
                f.write_str("interrupted inference may already have been billed")
            }
            Self::InvalidCheckpoint => f.write_str("invalid or incompatible host checkpoint"),
            Self::Storage(error) => write!(f, "cannot commit host checkpoint ({error})"),
            Self::Runtime(error) => error.fmt(f),
            Self::Protocol(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for HostError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Runtime(error) => Some(error.as_ref()),
            Self::Protocol(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ActonAIError> for HostError {
    fn from(error: ActonAIError) -> Self {
        Self::Runtime(Box::new(error))
    }
}

impl From<acton_ai_core::Error> for HostError {
    fn from(error: acton_ai_core::Error) -> Self {
        Self::Protocol(error)
    }
}
