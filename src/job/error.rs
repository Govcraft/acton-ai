//! Why a job could not be started, or a run of it not made.

use std::fmt;
use std::path::PathBuf;

use crate::error::{ActonAIError, FailureClass};

/// Why a job could not be started, or would not take an input.
///
/// A run that began and failed is no such error: it ends as
/// [`JobEnding::Failed`](super::JobEnding::Failed).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct JobError {
    /// What is in the way.
    pub kind: JobErrorKind,
}

/// What is wrong with a job's definition, or with asking for it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum JobErrorKind {
    /// The configuration defines no job of that name.
    NoSuchJob {
        /// The name that was asked for.
        name: String,
        /// The jobs there are.
        available: Vec<String>,
    },
    /// The file with the job's system prompt could not be read.
    PromptNotRead {
        /// The job.
        job: String,
        /// The file.
        path: PathBuf,
        /// Why.
        why: String,
    },
    /// The file that says what shape the answer has could not be read.
    AnswerFileNotRead {
        /// What the file is to hold.
        holds: AnswerFileHolds,
        /// The file.
        path: PathBuf,
        /// Why.
        why: String,
    },
    /// That file does not hold what it should.
    AnswerFileInvalid {
        /// What the file is to hold.
        holds: AnswerFileHolds,
        /// The file.
        path: PathBuf,
        /// Where in the file, as a JSON pointer, when that is known.
        at: Option<String>,
        /// Why.
        why: String,
    },
    /// The folder the tools were to work in is not there, or is no folder.
    NoWorkspace {
        /// The folder.
        path: PathBuf,
        /// Why.
        why: String,
    },
    /// The job lists a tool that nothing provides. It does not start with
    /// the others, since it would then do something else than it was
    /// written to do.
    UnknownTool {
        /// The name in the job's list.
        name: String,
    },
    /// The job asks a provider on a ChatGPT plan, and no request can be
    /// made on one until a person has signed in.
    SignInRequired {
        /// The provider.
        provider: String,
        /// Why, as the end of a sentence.
        why: String,
    },
    /// What earlier chats saved about the project could not be read.
    FactsNotRead {
        /// Why.
        why: String,
    },
    /// The run has no input, and the job has no template to make one from.
    NoInput,
    /// As many runs of the job are out as it lets run at once.
    Busy {
        /// How many that is.
        at_once: usize,
    },
    /// The same request was sent again while its run is out. Every
    /// [`RunJob`](super::RunJob) makes one run.
    SameRun,
    /// The job is stopping or has stopped.
    Stopping,
    /// The engine could not be started, or takes no new work.
    Engine(ActonAIError),
}

/// What a file that says what shape an answer has is to hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AnswerFileHolds {
    /// A JSON Schema the answer has to satisfy.
    Schema,
    /// The tools of which the answer proposes to call one.
    Proposals,
}

impl fmt::Display for AnswerFileHolds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Schema => "output schema",
            Self::Proposals => "proposal tools",
        })
    }
}

impl JobError {
    /// What kind of failure this is.
    #[must_use]
    pub fn class(&self) -> FailureClass {
        match &self.kind {
            JobErrorKind::Engine(error) => error.class(),
            JobErrorKind::SignInRequired { .. } => FailureClass::SignInRequired,
            _ => FailureClass::Configuration,
        }
    }
}

impl From<JobErrorKind> for JobError {
    fn from(kind: JobErrorKind) -> Self {
        Self { kind }
    }
}

impl From<ActonAIError> for JobError {
    fn from(error: ActonAIError) -> Self {
        JobErrorKind::Engine(error).into()
    }
}

impl fmt::Display for JobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.kind.fmt(f)
    }
}

impl fmt::Display for JobErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSuchJob { name, available } if available.is_empty() => {
                write!(f, "job '{name}' not found; no jobs are defined")
            }
            Self::NoSuchJob { name, available } => write!(
                f,
                "job '{name}' not found; available jobs: {}",
                available.join(", ")
            ),
            Self::PromptNotRead { job, path, why } => write!(
                f,
                "job '{job}' failed to read system_prompt_file '{}': {why}",
                path.display()
            ),
            Self::AnswerFileNotRead { holds, path, why } => {
                write!(f, "cannot read {holds} {}: {why}", path.display())
            }
            Self::AnswerFileInvalid {
                holds,
                path,
                at,
                why,
            } => {
                write!(f, "invalid {holds} {}", path.display())?;
                if let Some(at) = at {
                    write!(f, " at #{at}")?;
                }
                write!(f, ": {why}")
            }
            Self::NoWorkspace { path, why } => {
                write!(f, "cannot work in '{}': {why}", path.display())
            }
            Self::UnknownTool { name } => write!(f, "unknown job tool '{name}'"),
            Self::SignInRequired { provider, why } => {
                write!(f, "provider '{provider}' uses a ChatGPT plan, and {why}")
            }
            Self::FactsNotRead { why } => write!(f, "project memory: {why}"),
            Self::NoInput => {
                f.write_str("the run has no input, and the job has no message_template")
            }
            Self::Busy { at_once: 1 } => f.write_str("the job is running already"),
            Self::Busy { at_once } => write!(f, "{at_once} runs of the job are out already"),
            Self::SameRun => f.write_str("this very run is out already"),
            Self::Stopping => f.write_str("the job has stopped or is about to"),
            Self::Engine(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for JobError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            JobErrorKind::Engine(error) => Some(error),
            _ => None,
        }
    }
}
