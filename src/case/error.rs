//! Why a case cannot be made, read or kept.

use std::fmt;

/// Why a case cannot be made from a record, or a dataset not be read or
/// added to.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CaseError {
    /// The line of the dataset it is about, counted from 1.
    pub line: Option<usize>,
    /// What is wrong.
    pub kind: CaseErrorKind,
}

/// What is wrong with a record, a case or a dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CaseErrorKind {
    /// The record says of no job what it was given.
    NotAJobsRecord,
    /// The record has no ID to name the case after, and none was given.
    NoId,
    /// The run was given neither an input nor parameters.
    NothingAsked,
    /// The record of a conversation's turn holds no messages.
    NoMessages,
    /// The record of a conversation's turn holds no message of the person.
    NoMessageOfThePerson,
    /// The conversation before the turn holds a message that a case cannot.
    RoleNotKept {
        /// Whose message it is. `None` when the record does not say.
        role: Option<String>,
    },
    /// The line is not JSON.
    NotJson {
        /// Why, in the parser's words.
        why: String,
    },
    /// The line is JSON, and no case.
    NotACase {
        /// Why, in the parser's words.
        why: String,
    },
    /// The object is no set of checks.
    NotChecks {
        /// Why, in the parser's words.
        why: String,
    },
    /// The case's ID is neither text nor a number.
    IdNotNamed,
    /// Another case of the dataset has the same ID.
    IdTaken {
        /// The ID.
        id: String,
    },
    /// The case has an earlier conversation and no input to go on with.
    HistoryWithoutInput,
    /// The checks hold a key or a sign-in token. Taking it out would leave
    /// a check of something else, so the case is not made. The value is not
    /// repeated here.
    SecretInTheCheck,
    /// The name of the case holds a key or a sign-in token. The value is
    /// not repeated here.
    SecretInTheName,
    /// The person said something to the model while the turn ran. A case is
    /// one message and what the answer to it must be, and in another run
    /// the model would be at another point when it hears the rest.
    SaidWhileItRan,
    /// The dataset holds no case.
    NoCases,
    /// The dataset's file cannot be read.
    NotRead {
        /// Why, in the system's words.
        why: String,
    },
    /// The dataset's file cannot be written.
    NotWritten {
        /// Why, in the system's words.
        why: String,
    },
}

impl CaseError {
    /// An error about no line in particular.
    pub(super) fn new(kind: CaseErrorKind) -> Self {
        Self { line: None, kind }
    }

    /// An error on one line of a dataset.
    pub(super) fn on_line(line: usize, kind: CaseErrorKind) -> Self {
        Self {
            line: Some(line),
            kind,
        }
    }
}

impl fmt::Display for CaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.line, &self.kind) {
            (Some(line), CaseErrorKind::NotJson { why }) => {
                write!(f, "line {line} is not JSON: {why}")
            }
            (Some(line), kind) => write!(f, "line {line}: {kind}"),
            (None, kind) => kind.fmt(f),
        }
    }
}

impl fmt::Display for CaseErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAJobsRecord => {
                f.write_str("it is not the record of a job: it has no meta.job and meta.input")
            }
            Self::NoId => f.write_str("it has no run id to name the case after"),
            Self::NothingAsked => f.write_str("the run was given no input and no parameters"),
            Self::NoMessages => f.write_str("it has no messages to take the conversation from"),
            Self::NoMessageOfThePerson => f.write_str("it holds no message from the person"),
            Self::RoleNotKept { role } => write!(
                f,
                "the conversation before this turn holds a message a case cannot: its role is {}",
                role.as_deref().unwrap_or("missing")
            ),
            Self::NotJson { why } => write!(f, "it is not JSON: {why}"),
            Self::NotACase { why } | Self::NotChecks { why } => f.write_str(why),
            Self::IdNotNamed => f.write_str("id must be text or a number"),
            Self::IdTaken { id } => write!(f, "the id '{id}' is used twice"),
            Self::HistoryWithoutInput => f.write_str(
                "a case with history needs an input, the message the conversation goes on with",
            ),
            Self::SecretInTheCheck => f.write_str(
                "its check holds one of your keys or sign-in tokens, and a dataset is shared; \
                 check for something else",
            ),
            Self::SecretInTheName => f.write_str(
                "its name holds one of your keys or sign-in tokens, and a dataset is shared; \
                 give it another",
            ),
            Self::SaidWhileItRan => f.write_str(
                "a message was sent to the model while it worked, and in another run the model \
                 would hear it at another point",
            ),
            Self::NoCases => f.write_str("it has no cases"),
            Self::NotRead { why } | Self::NotWritten { why } => f.write_str(why),
        }
    }
}

impl std::error::Error for CaseError {}
