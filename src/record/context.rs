//! What the model was sent in a turn's last request, and what it no longer
//! had by then.
//!
//! A list of what fills the window is common. What a person debugging a
//! strange answer needs first is narrower: what did the model *not* see.
//! Three things take something from it without the person doing anything.
//! Older messages are replaced by a summary, messages are left out when
//! the history does not fit, and tool work goes: a result is replaced by a
//! line saying it was dropped, a round of calls is dropped whole, or, in
//! a chat that keeps no tool history, none of a turn's tool work is
//! carried into the turns after it. [`ContextFigures`] counts each, from
//! the turn's [`RunRecord`]: the loop's own notes of what it took away, and
//! the messages it sent.
//!
//! Only the request's total is counted by the provider. The parts are
//! estimates, and a screen that shows them should say so.

use crate::agents::RanAs;
use crate::memory::{
    ContextWindow, COMPACTION_NOTICE, EARLIER_REQUESTS_NOTICE, OVERSIZED_TOOL_RESULT_PLACEHOLDER,
};
use crate::messages::{Message, MessageRole};
use crate::record::{LeftOut, RoundRecord, RunRecord, Summarized};
use crate::types::TurnId;

/// What the shell tool writes where it cut its output.
const CUT_OUTPUT: &str = "... (output truncated, ";

/// What a tool result holds where its middle was left out so that it fit.
/// Part of [`crate::memory::shortened_result_notice`], which a test here
/// holds it to.
const SHORTENED_RESULT: &str = "characters left out here: this tool output was too large";

/// The last request of a turn, taken apart.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ContextFigures {
    /// The turn the request belongs to.
    pub turn: TurnId,
    /// The agent the turn ran as.
    pub agent: Option<RanAs>,
    /// The request's number within its turn, from 1.
    pub request: usize,
    /// What the model no longer had.
    pub lost: ContextLost,
    /// What the request carried.
    pub carried: ContextCarried,
    /// How full the history was. `None` when the size of the model's window
    /// is not known.
    pub room: Option<HistoryRoom>,
    /// The summary the model read in place of older messages, as it was
    /// sent.
    pub summary: Option<String>,
}

/// The history of a request against the room there was for it, in
/// estimated tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct HistoryRoom {
    /// The history's size.
    pub used: u64,
    /// The room beside the instructions, the tools and the reply.
    pub available: u64,
}

impl HistoryRoom {
    /// How much of the room the history takes, in whole percent. `None` when
    /// it takes all of it or needs more: older messages are then summarized
    /// or left out.
    #[must_use]
    pub const fn percent(self) -> Option<u64> {
        if self.used >= self.available {
            return None;
        }
        Some(self.used.saturating_mul(100) / self.available)
    }
}

/// What the model no longer had.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ContextLost {
    /// Whether the record says what was summarized and left out. `false`
    /// when the model's window is not known or the record is from an older
    /// version. Then only what the messages themselves show is counted, and
    /// an empty [`summarized`](Self::summarized) means nothing.
    pub known: bool,
    /// Summaries made during this turn.
    pub summarized: Vec<Summarized>,
    /// The size, in estimated tokens, of a summary made in an earlier turn,
    /// which this one still reads.
    pub earlier_summary: Option<u64>,
    /// The last time messages were left out during this turn.
    pub left_out: Option<LeftOut>,
    /// Earlier turns whose answers the request holds without their tool
    /// calls, in a chat that keeps no tool history.
    pub turns_without_tool_work: usize,
    /// Tool results in the request that read only that their output was
    /// dropped, whenever that was done.
    pub replaced_results: usize,
    /// Rounds of tool work dropped whole during this turn.
    pub dropped_rounds: u64,
    /// Tool results in the request that keep only their start and end.
    pub shortened_results: usize,
    /// Command outputs in the request that were cut at the size limit.
    pub cut_outputs: usize,
}

/// What a request carried, by kind.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ContextCarried {
    /// The system messages.
    pub instructions: PartSize,
    /// The definitions of the tools on offer.
    pub tools: PartSize,
    /// The summary of older messages, in estimated tokens.
    pub summary: Option<u64>,
    /// The user's own earlier messages, kept from what was left out, in
    /// estimated tokens.
    pub kept_requests: Option<u64>,
    /// The messages of the user and the model that are none of the above.
    pub messages: PartSize,
    /// What tools returned.
    pub tool_results: PartSize,
    /// All tokens in, as the provider counted them. `None` when it reported
    /// nothing, as for a request that failed.
    pub counted: Option<u64>,
}

/// How many of one kind a request carried, and how large they were.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct PartSize {
    /// How many there were.
    pub count: usize,
    /// Their size in estimated tokens.
    pub tokens: u64,
}

impl PartSize {
    fn add(&mut self, tokens: u64) {
        self.count += 1;
        self.tokens += tokens;
    }
}

impl ContextFigures {
    /// Reads the last request the chat's own turn made. `None` when the
    /// turn sent none: it was refused before it asked a model.
    #[must_use]
    pub fn of(turn: &TurnId, record: &RunRecord) -> Option<Self> {
        // A turn the model delegated to another agent has a history of
        // its own, which is not this conversation's.
        let own: Vec<&RoundRecord> = record
            .rounds
            .iter()
            .filter(|round| round.delegated_by.is_none())
            .collect();
        let last = own.last()?;
        let messages = record.request_messages(last.index)?;
        let window = ContextWindow::default();
        let size = |message: &Message| window.estimate_tokens(message) as u64;

        let mut carried = ContextCarried::default();
        let mut summary = None;
        let mut cut_outputs = 0;
        let mut replaced_results = 0;
        let mut shortened_results = 0;
        for message in &messages {
            let tokens = size(message);
            let text = message.text();
            match message.role {
                MessageRole::System => carried.instructions.add(tokens),
                MessageRole::Tool => {
                    carried.tool_results.add(tokens);
                    if text.contains(CUT_OUTPUT) {
                        cut_outputs += 1;
                    }
                    if text == OVERSIZED_TOOL_RESULT_PLACEHOLDER {
                        replaced_results += 1;
                    } else if text.contains(SHORTENED_RESULT) {
                        shortened_results += 1;
                    }
                }
                _ if text.contains(COMPACTION_NOTICE) => {
                    carried.summary = Some(carried.summary.unwrap_or(0) + tokens);
                    summary = Some(text.into_owned());
                }
                _ if text.starts_with(EARLIER_REQUESTS_NOTICE) => {
                    carried.kept_requests = Some(carried.kept_requests.unwrap_or(0) + tokens);
                }
                _ => carried.messages.add(tokens),
            }
        }
        let offered: Vec<_> = record
            .tools
            .iter()
            .filter(|tool| last.tools.contains(&tool.name))
            .collect();
        carried.tools = PartSize {
            count: offered.len(),
            tokens: offered
                .iter()
                .filter_map(|tool| serde_json::to_string(tool).ok())
                .map(|definition| window.estimate_string_tokens(&definition) as u64)
                .sum(),
        };
        let usage = &last.usage;
        let counted = usage
            .input_tokens
            .saturating_add(usage.cache_read_tokens)
            .saturating_add(usage.cache_creation_tokens);
        carried.counted = (counted > 0).then_some(counted);

        let notes: Vec<_> = own.iter().filter_map(|round| round.context).collect();
        let summarized: Vec<Summarized> = notes.iter().filter_map(|note| note.summarized).collect();
        // Whether the chat keeps each turn's tool work for the turns after
        // it, as the turn's record says or its conversation did. A record
        // from before either was kept does not say, and then the request
        // itself has to show it.
        let keeps_tool_work = record.meta["settings"]["tool_history"]
            .as_bool()
            .or_else(|| last.limits.and_then(|limits| limits.keeps_tool_work));
        // The turn's first request shows what it began with: in a chat
        // that keeps no tool work, the answers of earlier turns and none
        // of what their tools returned.
        let earlier_turns = own
            .first()
            .and_then(|first| record.request_messages(first.index))
            .map_or(0, |began| {
                let carries_tools = began.iter().any(|m| m.role == MessageRole::Tool);
                let answers = began
                    .iter()
                    .filter(|m| m.role == MessageRole::Assistant)
                    .count();
                match keeps_tool_work {
                    Some(true) => 0,
                    Some(false) => answers,
                    None if carries_tools => 0,
                    None => answers,
                }
            });
        let lost = ContextLost {
            known: !notes.is_empty(),
            earlier_summary: if summarized.is_empty() {
                carried.summary
            } else {
                None
            },
            summarized,
            left_out: notes.iter().rev().find_map(|note| note.left_out),
            turns_without_tool_work: earlier_turns,
            cut_outputs,
            replaced_results,
            // Each fit counts what it dropped, so a turn's fits add up.
            dropped_rounds: notes
                .iter()
                .filter_map(|note| note.left_out)
                .map(|left_out| left_out.rounds_dropped)
                .sum(),
            shortened_results,
        };

        Some(Self {
            turn: turn.clone(),
            agent: RanAs::of_meta(&record.meta),
            request: own.len(),
            lost,
            room: last
                .context
                .and_then(|note| note.history_tokens.zip(note.history_room))
                .map(|(used, available)| HistoryRoom { used, available }),
            carried,
            summary,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_history_without_any_room_is_full_and_not_a_division_by_zero() {
        let of = |used, available| HistoryRoom { used, available }.percent();
        assert_eq!(of(0, 0), None);
        assert_eq!(of(120, 100), None);
        assert_eq!(of(100, 100), None);
        assert_eq!(of(99, 100), Some(99));
        assert_eq!(of(1, 1_000), Some(0));
    }

    #[test]
    fn a_shortened_result_is_known_by_its_notice() {
        assert!(crate::memory::shortened_result_notice(40_000).contains(SHORTENED_RESULT));
    }
}
