//! Why a case cannot be made, read or kept.

use std::fmt;

use super::{Speaker, MOST_IN_CALLS};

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
    /// Tools were called before the turn, and the
    /// [options](super::CaseOptions::earlier_calls) do not say whether the
    /// case takes along what they were given and what they returned.
    EarlierCalls {
        /// How many calls there were.
        calls: usize,
        /// How many bytes their arguments and results come to.
        bytes: usize,
    },
    /// The arguments of the earlier calls alone are more than
    /// [`MOST_IN_CALLS`]. They are not cut, because a call
    /// with other arguments is not the one the model made.
    TooMuchInCalls {
        /// How many bytes they come to.
        bytes: usize,
    },
    /// An earlier message has tool calls that its speaker cannot make, or
    /// it names a call and is no result, or is a result and names none.
    CallOutOfPlace {
        /// Whose message it is.
        role: Speaker,
    },
    /// An earlier message is the result of a call that no message before it
    /// makes.
    ResultWithoutCall {
        /// The ID it names.
        id: String,
    },
    /// Another message stands between an earlier tool call and its result.
    ResultNotNext {
        /// The call's ID.
        id: String,
        /// The tool.
        tool: String,
    },
    /// An earlier message calls a tool and no message after it has the
    /// result.
    CallWithoutResult {
        /// The call's ID.
        id: String,
        /// The tool.
        tool: String,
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
            Self::EarlierCalls { calls, bytes } => write!(
                f,
                "tools were called {calls} {} before this turn, and nothing says whether the \
                 {} of what they were given and returned may go into the case",
                if *calls == 1 { "time" } else { "times" },
                size(*bytes)
            ),
            Self::TooMuchInCalls { bytes } => write!(
                f,
                "what the earlier tool calls were given is {}, and a case holds at most {}",
                size(*bytes),
                size(MOST_IN_CALLS)
            ),
            Self::CallOutOfPlace { role } => f.write_str(match role {
                Speaker::Tool => {
                    "a message of the role tool needs a tool_call_id and has no tool_calls"
                }
                Speaker::User => "a message of the role user has no tool_calls and no tool_call_id",
                Speaker::Assistant => "a message of the role assistant has no tool_call_id",
            }),
            Self::ResultWithoutCall { id } => write!(
                f,
                "history has a result for the call '{id}', and no message before it makes that \
                 call"
            ),
            Self::ResultNotNext { id, tool } => write!(
                f,
                "in history another message comes between the call '{id}' of {tool} and its \
                 result, and a provider wants the results of a message's calls directly after it"
            ),
            Self::CallWithoutResult { id, tool } => write!(
                f,
                "history has no result for the call '{id}' of {tool}, and a provider refuses a \
                 call without one"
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

/// `bytes` as a person reads a size, rounded up so that what is over a
/// limit does not read as on it.
pub(crate) fn size(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes} bytes")
    } else {
        format!("{} KB", bytes.div_ceil(1024))
    }
}
