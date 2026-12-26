//! What a session remembers of the settings its person changed in it.
//!
//! A change made in `/settings` that is not saved belongs to the session:
//! it is kept with it and is there again when the session is reopened.
//! Only settings a running chat can take are remembered, and never one
//! that loosens safety: an approval mode lasts until its chat closes.
//!
//! The text is the chat's own. The store keeps it and does not read it.

use super::Live;
use crate::llm::{ReasoningEffort, SamplingParams};
use serde::{Deserialize, Serialize};

/// A session's remembered settings. A field that is `None` is one the
/// session has no value of its own for.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Remembered {
    /// The provider, by its name in the configuration, the session's
    /// person moved it to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider: Option<String>,
    /// Where that provider's requests went, when that was somewhere other
    /// than this machine or the person's own network. A chat that finds
    /// the provider gone from the configuration reads it to tell whether
    /// the conversation has ever left. A session that does not say is
    /// taken to have stayed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_hosted_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_effort: Option<ReasoningEffort>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) temperature: Option<f64>,
}

impl Remembered {
    /// Reads what the store holds for a session.
    ///
    /// Text that is not a session's settings, or a value no request could
    /// carry, is left out: a session opens with what can be used, and says
    /// in the log what could not.
    #[must_use]
    pub(crate) fn read(text: Option<&str>) -> Self {
        let Some(text) = text else {
            return Self::default();
        };
        let mut read: Self = match serde_json::from_str(text) {
            Ok(read) => read,
            Err(error) => {
                tracing::warn!("the session's remembered settings could not be read: {error}");
                return Self::default();
            }
        };
        if read
            .temperature
            .is_some_and(|value| !(0.0..=2.0).contains(&value))
        {
            tracing::warn!("the session's remembered temperature is out of range and is left out");
            read.temperature = None;
        }
        read
    }

    /// The text to store, or `None` when there is nothing to remember.
    #[must_use]
    pub(crate) fn written(&self) -> Option<String> {
        if *self == Self::default() {
            return None;
        }
        serde_json::to_string(self).ok()
    }

    /// Takes a change a chat made. `kept` is whether the change is the
    /// session's own: one saved to the file is forgotten here, so that the
    /// session follows the file from then on. Returns whether anything
    /// changed, so that an approval mode, which is never remembered,
    /// writes nothing.
    pub(crate) fn take(&mut self, live: &Live, kept: bool) -> bool {
        let before = self.clone();
        match live {
            Live::Provider(name) => {
                self.provider = kept.then(|| name.clone());
                // The keeper says where, once it has looked the provider up.
                self.provider_hosted_at = None;
            }
            Live::Effort(level) => self.reasoning_effort = level.filter(|_| kept),
            Live::Temperature(value) => self.temperature = value.filter(|_| kept),
            Live::Approval(_) | Live::Caps | Live::Limits => {}
        }
        *self != before
    }

    /// The sampling a chat starts with: what its command line asked for,
    /// and under it what the session remembers.
    #[must_use]
    pub(crate) fn under(&self, mut asked: SamplingParams) -> SamplingParams {
        asked.reasoning_effort = asked.reasoning_effort.or(self.reasoning_effort);
        asked.temperature = asked.temperature.or(self.temperature);
        asked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_remembered_writes_nothing_and_reads_back_empty() {
        assert_eq!(Remembered::default().written(), None);
        assert_eq!(Remembered::read(None), Remembered::default());
    }

    #[test]
    fn what_is_written_reads_back_the_same() {
        let remembered = Remembered {
            reasoning_effort: Some(ReasoningEffort::High),
            temperature: Some(0.2),
            ..Remembered::default()
        };
        let text = remembered.written().expect("something to store");
        assert_eq!(text, r#"{"reasoning_effort":"high","temperature":0.2}"#);
        assert_eq!(Remembered::read(Some(&text)), remembered);
    }

    #[test]
    fn text_that_cannot_be_used_is_left_out() {
        assert_eq!(Remembered::read(Some("not json")), Remembered::default());
        assert_eq!(
            Remembered::read(Some(r#"{"temperature":9.0,"reasoning_effort":"low"}"#)),
            Remembered {
                reasoning_effort: Some(ReasoningEffort::Low),
                ..Remembered::default()
            }
        );
        // A setting a later version remembers is no reason to lose these.
        assert_eq!(
            Remembered::read(Some(r#"{"temperature":0.5,"model":"gemma"}"#)).temperature,
            Some(0.5)
        );
    }

    #[test]
    fn a_change_is_remembered_unless_it_was_saved_or_is_an_approval_mode() {
        let mut remembered = Remembered::default();
        assert!(remembered.take(&Live::Temperature(Some(0.2)), true));
        assert!(remembered.take(&Live::Effort(Some(ReasoningEffort::High)), true));
        assert_eq!(remembered.temperature, Some(0.2));

        // Saved to the file: the session follows the file again.
        assert!(remembered.take(&Live::Temperature(Some(0.4)), false));
        assert_eq!(remembered.temperature, None);
        // Back to the default: forgotten.
        assert!(remembered.take(&Live::Effort(None), true));
        assert_eq!(remembered, Remembered::default());

        assert!(!remembered.take(&Live::Approval(crate::config::ApprovalMode::Auto), true));

        // A provider the session was moved to is kept by name.
        assert!(remembered.take(&Live::Provider("large".to_string()), true));
        assert_eq!(
            remembered.written().as_deref(),
            Some(r#"{"provider":"large"}"#)
        );
        assert!(remembered.take(&Live::Provider("small".to_string()), false));
        assert_eq!(remembered.written(), None);
    }

    #[test]
    fn the_command_line_wins_over_what_the_session_remembers() {
        let remembered = Remembered {
            reasoning_effort: Some(ReasoningEffort::High),
            temperature: Some(0.2),
            ..Remembered::default()
        };
        let asked = SamplingParams {
            temperature: Some(1.0),
            ..SamplingParams::default()
        };
        let started = remembered.under(asked);
        assert_eq!(started.temperature, Some(1.0));
        assert_eq!(started.reasoning_effort, Some(ReasoningEffort::High));
    }
}
