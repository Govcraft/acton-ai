//! What the model is told of an answer that did not finish.

/// Why an answer broke off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BrokeOff {
    /// The person stopped it.
    Stopped,
    /// The person left the chat while it was written.
    Left,
    /// It failed.
    Failed,
    /// The program ended before it was finished.
    CutOff,
}

impl BrokeOff {
    const ALL: [Self; 4] = [Self::Stopped, Self::Left, Self::Failed, Self::CutOff];

    /// How the note begins, which is also what it is known by when it is
    /// read back. A saved note stays known only while this stays as it is.
    const fn opening(self) -> &'static str {
        match self {
            Self::Stopped => "The person stopped your last answer before it was finished.",
            Self::Left => "The person left this chat before your last answer was finished.",
            Self::Failed => "Your last answer broke off because of an error.",
            Self::CutOff => "Your last answer was cut off, because the program ended.",
        }
    }

    /// What the new message means for the answer. The person ended two of
    /// these on purpose. The others are nobody's wish, so there the message
    /// alone decides.
    const fn what_now(self) -> &'static str {
        match self {
            Self::Stopped | Self::Left => {
                "Do not start that task again, and do not finish it, unless the message that \
                 follows asks for it. If it asks you to go on, go on from where you stopped. \
                 Otherwise do only what it asks."
            }
            Self::Failed | Self::CutOff => {
                "The message that follows says what to do now. If it asks you to go on, go on \
                 from where the answer broke off."
            }
        }
    }

    /// The note. `began` says whether anything of the answer stands ahead of
    /// it: words, or calls.
    pub(crate) fn told(self, began: bool) -> String {
        let written = if began {
            "What there was of it by then stands above."
        } else {
            "You had not written any of it yet."
        };
        format!("{} {written} {}", self.opening(), self.what_now())
    }

    /// Reads the inside of a note back. `None` when it is about something
    /// else.
    pub(super) fn read(body: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|cause| body.starts_with(cause.opening()))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{read, wrap, Noted};
    use super::*;
    use crate::messages::Message;

    #[test]
    fn what_the_model_is_told_reads_back_as_why_it_broke_off() {
        for cause in BrokeOff::ALL {
            for began in [true, false] {
                let said = read(&Message::user(wrap(&cause.told(began)))).expect("a user message");
                assert!(!said.asks);
                assert_eq!(said.notes, [Noted::BrokeOff(cause)]);
            }
        }
    }

    #[test]
    fn only_what_the_person_ended_is_not_to_be_taken_up_again() {
        let drops = |cause: BrokeOff| cause.told(true).contains("Do not start that task again");
        assert!(drops(BrokeOff::Stopped) && drops(BrokeOff::Left));
        assert!(!drops(BrokeOff::Failed) && !drops(BrokeOff::CutOff));
    }
}
