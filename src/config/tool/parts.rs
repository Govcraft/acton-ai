//! A proposed change as a person is shown it: what the setting is now, what
//! the model asks for and why, whole or by their two ends.

use super::ProposeSetting;
use crate::approval::{make_safe, two_ends, Cut, Extent, Limits};

/// One text of a proposal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProposalPart {
    /// All of it.
    Whole(String),
    /// Its start and its end, because it is longer than
    /// [`Limits::value_chars`].
    Ends(Cut),
}

/// A proposed change in parts, each on one line of printable text.
///
/// `reason` is the model's own text. Show it as the model's words, never as
/// part of the question.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProposalParts {
    /// The value in force.
    pub now: ProposalPart,
    /// The value proposed.
    pub proposed: ProposalPart,
    /// Why, in the model's words. Empty when it gave none that can be shown.
    pub reason: ProposalPart,
    /// Whether any part is here by its ends only. Say so beside the
    /// question, and give the person a way to [`Extent::Whole`], which
    /// never shortens.
    pub shortened: bool,
}

impl ProposeSetting {
    /// The proposal as a person is shown it. Of the [`Limits`], only
    /// [`value_chars`](Limits::value_chars) and
    /// [`value_tail_chars`](Limits::value_tail_chars) count here: set them
    /// to what your screen has room for.
    #[must_use]
    pub fn parts(&self, extent: Extent, limits: &Limits) -> ProposalParts {
        proposal_parts(&self.shown_now, &self.shown, &self.reason, extent, limits)
    }
}

/// [`ProposeSetting::parts`] for a front end that keeps its proposals in a
/// shape of its own.
///
/// ```
/// use acton_ai::approval::{Extent, Limits};
/// use acton_ai::config::tool::{proposal_parts, ProposalPart};
///
/// let mut limits = Limits::default();
/// limits.value_chars = 200;
/// limits.value_tail_chars = 50;
/// let reason = "steadier ".repeat(100);
///
/// let short = proposal_parts("0.7", "0.2", &reason, Extent::Short, &limits);
/// assert!(short.shortened);
/// assert_eq!(short.proposed, ProposalPart::Whole("0.2".to_string()));
///
/// let whole = proposal_parts("0.7", "0.2", &reason, Extent::Whole, &limits);
/// assert!(!whole.shortened);
/// ```
#[must_use]
pub fn proposal_parts(
    now: &str,
    proposed: &str,
    reason: &str,
    extent: Extent,
    limits: &Limits,
) -> ProposalParts {
    let part = |text: &str| {
        let text = make_safe(text).replace('\n', " ");
        let ends = match extent {
            Extent::Whole => None,
            Extent::Short => two_ends(&text, limits.value_chars, limits.value_tail_chars),
        };
        ends.map_or(ProposalPart::Whole(text), ProposalPart::Ends)
    };
    let (now, proposed, reason) = (part(now), part(proposed), part(reason));
    let shortened = [&now, &proposed, &reason]
        .iter()
        .any(|part| matches!(part, ProposalPart::Ends(_)));
    ProposalParts {
        now,
        proposed,
        reason,
        shortened,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_part_is_shortened_by_itself_and_whole_when_asked() {
        let limits = Limits {
            value_chars: 10,
            value_tail_chars: 4,
            ..Limits::default()
        };
        let long = "abcdefghijklmnop";

        let short = proposal_parts("0.7", long, "why", Extent::Short, &limits);
        assert!(short.shortened);
        assert_eq!(short.now, ProposalPart::Whole("0.7".to_string()));
        let ProposalPart::Ends(cut) = &short.proposed else {
            panic!("{short:?}");
        };
        assert_eq!((cut.start.as_str(), cut.end.as_str()), ("abcdef", "mnop"));
        assert_eq!((cut.hidden, cut.total), (6, 16));

        let whole = proposal_parts("0.7", long, "why", Extent::Whole, &limits);
        assert!(!whole.shortened);
        assert_eq!(whole.proposed, ProposalPart::Whole(long.to_string()));
    }

    #[test]
    fn a_part_is_one_line_that_a_screen_does_not_act_on() {
        let parts = proposal_parts("a\nb", "c\u{1b}[2J", "", Extent::Short, &Limits::default());
        assert_eq!(parts.now, ProposalPart::Whole("a b".to_string()));
        assert_eq!(
            parts.proposed,
            ProposalPart::Whole("c\u{fffd}[2J".to_string())
        );
    }
}
