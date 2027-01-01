//! What one run of a job is given.

use std::path::PathBuf;

use crate::known_files::KnownFile;
use crate::messages::{Content, Image, Message};
use crate::record::meta::{EvalRef, Input};
use crate::types::TurnId;

/// What one run of a job is given, and where its record goes.
///
/// ```rust
/// use acton_ai::job::JobInput;
///
/// let input = JobInput::text("The app crashes on login.").param("lang", "en");
/// # let _ = input;
/// ```
#[derive(Debug, Clone, Default)]
#[must_use]
pub struct JobInput {
    pub(super) text: Option<String>,
    pub(super) params: Vec<(String, String)>,
    images: Vec<Image>,
    pub(super) said_before: Vec<Message>,
    /// What was known of the files before. `None` for a run that no other one
    /// came before.
    pub(super) known: Option<Option<Vec<KnownFile>>>,
    trial: Option<(String, usize)>,
    pub(super) record: Option<PathBuf>,
    pub(super) trajectory: Option<PathBuf>,
    pub(super) id: Option<TurnId>,
}

impl JobInput {
    /// No text, for a job whose template takes only parameters or nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// This text: the message, or what fills `{{input}}` in the job's
    /// template.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: Some(text.into()),
            ..Self::default()
        }
    }

    /// Fills `{{key}}` in the job's template with `value`.
    pub fn param(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.params.push((key.into(), value.into()));
        self
    }

    /// Sends `image` ahead of the message's text. Call it again for more.
    pub fn image(mut self, image: Image) -> Self {
        self.images.push(image);
        self
    }

    /// Goes on from what was said before, tool calls and their results
    /// among it. The system prompt is still the job's.
    pub fn said_before(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.said_before.extend(messages);
        self
    }

    /// Goes on from what was known of the files before, and `None` where
    /// nobody noted that. It counts only for a job whose `write_file` has to
    /// have read what it replaces.
    pub(crate) fn knowing(mut self, files: Option<Vec<KnownFile>>) -> Self {
        self.known = Some(files);
        self
    }

    /// Says in the run's record that it is this trial of this case of an
    /// evaluation. Trials are counted from 1.
    ///
    /// Trials are made several at a time and nobody watches them, so the
    /// run's requests [wait for room](crate::prompt::PromptBuilder::wait_for_room)
    /// under a spending cap instead of being refused for what others could
    /// still cost.
    pub fn trial(mut self, case: impl Into<String>, number: usize) -> Self {
        self.trial = Some((case.into(), number));
        self
    }

    /// Writes the run's record to `file`, as the run goes and when it ends.
    /// Only its owner can read the file.
    pub fn record_to(mut self, file: impl Into<PathBuf>) -> Self {
        self.record = Some(file.into());
        self
    }

    /// Writes the run to `file` as an ATIF trajectory, the format eval
    /// harnesses such as Harbor read.
    pub fn trajectory_to(mut self, file: impl Into<PathBuf>) -> Self {
        self.trajectory = Some(file.into());
        self
    }

    /// Makes the run under this ID, which no other run may have.
    pub(crate) fn named(mut self, id: TurnId) -> Self {
        self.id = Some(id);
        self
    }

    /// The input as the model is sent it, with `text` for its text.
    pub(super) fn content(&self, text: &str) -> Content {
        let mut content = Content::new();
        for image in &self.images {
            content.push_image(image.clone());
        }
        content.push_text(text);
        content
    }

    pub(super) fn for_the_record(&self) -> Input<'_> {
        Input {
            params: self
                .params
                .iter()
                .map(|(key, value)| (key.as_str(), value.as_str()))
                .collect(),
            stdin: self.text.as_deref(),
        }
    }

    pub(super) fn trial_of(&self) -> Option<EvalRef<'_>> {
        let (case, trial) = self.trial.as_ref()?;
        Some(EvalRef {
            case,
            trial: *trial,
        })
    }
}
