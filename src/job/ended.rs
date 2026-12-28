//! What came of one run of a job.

use std::borrow::Cow;
use std::path::PathBuf;
use std::time::Duration;

use acton_reactive::prelude::*;
use serde_json::Value;

use super::once::{self, Ended, Kept, Structured};
use crate::error::ActonAIError;
use crate::messages::Usage;
use crate::record::RunRecord;
use crate::stream::CollectedResponse;
use crate::types::TurnId;

/// A run of a job is over: what [`Job::run`](super::Job::run) returns, and
/// the one message that ends a [`RunJob`](super::RunJob).
#[acton_message]
#[non_exhaustive]
pub struct JobFinished {
    /// The run, which is also its turn's ID.
    pub run: TurnId,
    /// How it ended.
    pub ending: JobEnding,
    /// The model's last reply, with its token count and why it stopped.
    /// `None` for a run that did not answer.
    pub response: Option<CollectedResponse>,
    /// Every tool the run called, in the order the calls ended.
    pub tool_calls: Vec<String>,
    /// What the run used, all its requests together.
    pub usage: Usage,
    /// What it cost, in millionths of a dollar. `None` when a request could
    /// not be priced.
    pub cost_microusd: Option<u64>,
    /// How long it took.
    pub took: Duration,
    /// The run's record, whether or not a file of it was asked for. `None`
    /// when it could not be read, as [`record_error`](Self::record_error)
    /// then says.
    pub record: Option<RunRecord>,
    /// The files that were written.
    pub files: JobFiles,
    /// Why the record could not be read or written. The answer stands: it
    /// was paid for.
    pub record_error: Option<String>,
    /// Whether what was [said before](super::JobInput::said_before) did not
    /// fit the model's window, so that some of it was left out or
    /// summarized.
    pub history_shortened: bool,
}

/// How a run of a job ended.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum JobEnding {
    /// It answered.
    Answered(JobAnswer),
    /// It did not get to an answer.
    Failed(ActonAIError),
    /// It was stopped.
    Stopped,
}

/// The answer of a job, in the shape the job asks for.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum JobAnswer {
    /// What the model wrote.
    Text(String),
    /// A value that satisfies the job's schema.
    Value(Value),
    /// A tool call the model proposed. Nothing ran it.
    ToolCall(Value),
}

impl JobAnswer {
    /// The answer as text. A checked answer is its JSON.
    #[must_use]
    pub fn text(&self) -> Cow<'_, str> {
        match self {
            Self::Text(text) => Cow::Borrowed(text),
            Self::Value(value) | Self::ToolCall(value) => Cow::Owned(value.to_string()),
        }
    }

    /// The checked JSON. `None` for plain text.
    #[must_use]
    pub const fn value(&self) -> Option<&Value> {
        match self {
            Self::Text(_) => None,
            Self::Value(value) | Self::ToolCall(value) => Some(value),
        }
    }
}

/// The files a run left behind.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct JobFiles {
    /// Its [record](super::JobInput::record_to).
    pub record: Option<PathBuf>,
    /// Its [trajectory](super::JobInput::trajectory_to). A run that never
    /// reached a model has none.
    pub trajectory: Option<PathBuf>,
}

impl JobFinished {
    /// What came of the run `run`. `had_history` says whether anything was
    /// said before it.
    pub(super) fn of(run: TurnId, ended: Ended, had_history: bool, took: Duration) -> Self {
        let (ending, response) = match ended.ending {
            once::Ending::Answered(response, structured) => {
                let answer = match structured {
                    None => JobAnswer::Text(response.text.clone()),
                    Some(Structured::Value(value)) => JobAnswer::Value(value),
                    Some(Structured::ToolCall(value)) => JobAnswer::ToolCall(value),
                };
                (JobEnding::Answered(answer), Some(*response))
            }
            once::Ending::Failed(error) => (JobEnding::Failed(error), None),
            once::Ending::Stopped => (JobEnding::Stopped, None),
        };
        let mut finished = Self {
            run,
            ending,
            response,
            tool_calls: Vec::new(),
            usage: Usage::default(),
            cost_microusd: None,
            took,
            record: None,
            files: JobFiles::default(),
            record_error: None,
            history_shortened: false,
        };
        let Some(Kept { record, written }) = ended.kept else {
            return finished;
        };
        match written {
            Ok(written) => {
                finished.files = JobFiles {
                    record: written.record,
                    trajectory: written.trajectory,
                };
            }
            Err(error) => finished.record_error = Some(error.to_string()),
        }
        if let Some(record) = &record {
            finished.usage = record.usage;
            finished.cost_microusd = record.cost.as_ref().map(|cost| cost.total_microusd);
            let calls = record.tool_calls.iter();
            finished.tool_calls = calls.map(|call| call.name.clone()).collect();
            finished.history_shortened = had_history && record.history_was_shortened();
        }
        finished.record = record;
        finished
    }

    /// A run that broke, with nothing known of it but why.
    pub(super) fn broke(run: TurnId, error: ActonAIError, took: Duration) -> Self {
        let ended = Ended {
            ending: once::Ending::Failed(error),
            kept: None,
        };
        Self::of(run, ended, false, took)
    }
}
