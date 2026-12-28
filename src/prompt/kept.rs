//! What a turn's tool work leaves for a history.
//!
//! A turn that calls tools holds, between its question and its answer, the
//! model's requests for those calls and what each returned. A conversation
//! that keeps them can use in a later turn what an earlier one read or ran.
//!
//! The turn says what happened as it happens ([`Kept`]), and whoever keeps
//! the history puts it together once the turn is over ([`rounds`]). In
//! steps, and not as one list handed over at the end, because a turn can
//! end without ending: a caller that cancels it drops it where it stands,
//! and what it had done by then still happened.

use super::images::RefusedImages;
use crate::conversation::AddedMessage;
use crate::messages::{Message, MessageRole, ReasoningState, ToolCall};
use crate::types::MessageId;
use std::collections::{BTreeMap, BTreeSet};
use tokio::sync::mpsc;

/// What stands in for the result of a call that ran when its turn was
/// stopped. Whether it finished is not known: it may have changed a
/// file and it may not, and the model must not take either for granted.
pub(crate) const STOPPED_CALL_RESULT: &str = "stopped before it finished; it may have partly run";

/// The same, when it is known that the person stopped it. A model that is
/// not told guesses, at a time limit for one.
const STOPPED_BY_THE_PERSON: &str =
    "the person stopped this before it finished; it may have partly run";

/// What stands in for the result of a call that its turn never let run,
/// because it was stopped while something or somebody still decided about
/// the call.
const NEVER_RAN: &str = "stopped before it began; it did not run";

/// What stands in for the result of a call the person was being asked about
/// when the program ended. Their answer can have come in that very moment.
pub(crate) const UNDECIDED_CALL_RESULT: &str =
    "the program ended while the person was being asked about this; \
     it most likely did not run";

/// The same, when it is known that the person stopped it.
const NEVER_RAN_FOR_THE_PERSON: &str = "the person stopped this before it began; it did not run";

/// One thing a turn's tool work did, in the order it happened.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Kept {
    /// The model asked for these calls, with this text beside them.
    Asked {
        /// What the model said with the calls.
        text: String,
        /// The calls, in the order the model made them.
        calls: Vec<ToolCall>,
    },
    /// The call at this position of the round was started: put to its gate,
    /// and run if it was let through.
    Started {
        /// Where the call stands in its round.
        position: usize,
    },
    /// The call at this position is about to run: see [`Pass`].
    LetRun {
        /// Where the call stands in its round.
        position: usize,
    },
    /// The call at this position has its result, as the model is sent it.
    Answered {
        /// Where the call stands in its round.
        position: usize,
        /// The tool message that answers it.
        result: Message,
    },
    /// The turn replaced the older part of what it holds with a summary.
    /// Rounds closed before this may be inside that summary.
    Summarized,
    /// The round is over, and these are the messages it added to the turn:
    /// the assistant message with its calls, then one result for each.
    Closed {
        /// The round, as the next request of the turn carried it.
        messages: Vec<Message>,
    },
    /// The person said these while the turn ran, and it took them in
    /// between two rounds.
    Said(Vec<AddedMessage>),
    /// The turn ends with this reply, and its provider wants the reasoning
    /// behind it back for as long as the chat goes on.
    Reasoned(ReasoningState),
    /// All the images that are known to be refused, after the turn found
    /// out about more.
    Refused(RefusedImages),
}

/// Where a turn's [`Kept`] collect when it was asked to keep its rounds.
pub(crate) type KeptRounds = mpsc::UnboundedReceiver<Kept>;

/// The turn's end of [`KeptRounds`].
pub(crate) type Keeper = mpsc::UnboundedSender<Kept>;

/// What a call needs to run in a turn that keeps its rounds: that whoever
/// keeps them knows of it first. A call nobody knew of would be told to the
/// model as one that did not run.
#[derive(Debug, Clone)]
pub(super) struct Pass {
    pub(super) keeper: Keeper,
    pub(super) position: usize,
}

impl Pass {
    /// Says that the call is about to run. `false` when its turn is over
    /// already, and it must not.
    pub(super) fn is_heard(&self) -> bool {
        let position = self.position;
        self.keeper.send(Kept::LetRun { position }).is_ok()
    }
}

/// A round that has not closed, and how far its calls got.
#[derive(Debug, Default)]
struct Open {
    text: String,
    calls: Vec<ToolCall>,
    started: BTreeSet<usize>,
    let_run: BTreeSet<usize>,
    answered: BTreeMap<usize, Message>,
}

impl Open {
    /// The round as a history holds it when the turn stopped inside it.
    ///
    /// A call that had started is kept, with its result when it has one and
    /// with [`STOPPED_CALL_RESULT`] when it has none: it may have changed
    /// something, and a history that forgot it would let the model think
    /// nothing was tried. One that was still being decided about says that it
    /// did not run. A call that never started is left out, together
    /// with its entry in the assistant message, so no call is kept without
    /// a result. A round none of whose calls started leaves nothing.
    fn cut_short(mut self) -> Vec<Message> {
        let mut calls = Vec::new();
        let mut results = Vec::new();
        for (position, call) in self.calls.into_iter().enumerate() {
            let result = match self.answered.remove(&position) {
                Some(result) => result,
                None if self.let_run.contains(&position) => {
                    Message::tool(&call.id, STOPPED_CALL_RESULT)
                }
                None if self.started.contains(&position) => Message::tool(&call.id, NEVER_RAN),
                None => continue,
            };
            calls.push(call);
            results.push(result);
        }
        if calls.is_empty() {
            return Vec::new();
        }
        let mut messages = vec![Message::assistant_with_tools(self.text, calls)];
        messages.extend(results);
        messages
    }
}

/// A turn's tool work, as a history keeps it.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct KeptWork {
    /// The rounds closed before the turn's last summary. A history that
    /// adopts the summary leaves these out, since the summary may hold
    /// them. One that does not, because the turn failed, keeps them.
    pub(crate) summarized: Vec<Message>,
    /// The rounds since, or all of them for a turn that made no summary.
    pub(crate) since: Vec<Message>,
    /// The reasoning behind the turn's answer, when it is to be kept with
    /// it.
    pub(crate) reasoning: Option<ReasoningState>,
    /// What the person said while the turn ran. It is in the lists above
    /// too, in its place.
    pub(crate) said: Vec<AddedMessage>,
    /// The images known to be refused, when the turn found out about more.
    pub(crate) refused_images: Option<RefusedImages>,
    /// Where in `since` the results stand of calls the end of the turn cut
    /// short.
    cut_short: Vec<usize>,
}

impl KeptWork {
    /// Has the model read of the calls that were cut short that the person
    /// stopped them.
    pub(crate) fn stopped_by_the_person(&mut self) {
        for at in std::mem::take(&mut self.cut_short) {
            if let Some(result) = self.since.get_mut(at) {
                let never_ran = result.text() == NEVER_RAN;
                let told = if never_ran {
                    NEVER_RAN_FOR_THE_PERSON
                } else {
                    STOPPED_BY_THE_PERSON
                };
                result.content = told.into();
            }
        }
    }

    /// Every round, in order.
    pub(crate) fn all(self) -> Vec<Message> {
        let mut all = self.summarized;
        all.extend(self.since);
        all
    }

    /// What a history that adopts the turn's last summary keeps beside it:
    /// the rounds since, and before them what the person said. The summary
    /// tells of that too, but a history shows what was asked where it was
    /// asked.
    pub(crate) fn beside_the_summary(self) -> Vec<Message> {
        let mut kept: Vec<Message> = self
            .summarized
            .into_iter()
            .filter(|message| message.role == MessageRole::User)
            .collect();
        kept.extend(self.since);
        kept
    }

    /// The names of what the person said while the turn ran.
    pub(crate) fn said_ids(&self) -> Vec<MessageId> {
        self.said.iter().map(|said| said.id.clone()).collect()
    }
}

/// Everything a turn's tool work leaves, in order. Call it once the turn's
/// future has returned or been dropped.
///
/// Each closed round is kept as the turn's own requests carried it. A round
/// the turn stopped inside is kept as far as it got: see
/// [`STOPPED_CALL_RESULT`]. What a call did after the turn was dropped is
/// not heard of here, so a call that finished a moment later still reads as
/// stopped, which is the safe way round.
///
/// The receiver is closed first. A turn that would still take in a message
/// then finds out that nobody will hear of it, and leaves the message with
/// whoever has it.
pub(crate) fn rounds(kept: &mut KeptRounds) -> KeptWork {
    kept.close();
    let mut events = Vec::new();
    while let Ok(event) = kept.try_recv() {
        events.push(event);
    }
    assemble(events)
}

fn assemble(events: impl IntoIterator<Item = Kept>) -> KeptWork {
    let mut summarized = Vec::new();
    let mut messages = Vec::new();
    let mut open: Option<Open> = None;
    let mut reasoning = None;
    let mut everything_said = Vec::new();
    let mut refused_images = None;
    for event in events {
        match event {
            Kept::Asked { text, calls } => {
                // A round is closed before the next is asked for. One left
                // open here was never closed, and is kept as far as it got.
                if let Some(unclosed) = open.take() {
                    messages.extend(unclosed.cut_short());
                }
                open = Some(Open {
                    text,
                    calls,
                    ..Open::default()
                });
            }
            Kept::Started { position } => {
                if let Some(open) = open.as_mut() {
                    open.started.insert(position);
                }
            }
            Kept::LetRun { position } => {
                if let Some(open) = open.as_mut() {
                    open.let_run.insert(position);
                }
            }
            Kept::Answered { position, result } => {
                if let Some(open) = open.as_mut() {
                    open.answered.insert(position, result);
                }
            }
            // A summary is made between rounds, so none is open here.
            Kept::Summarized => summarized.append(&mut messages),
            Kept::Closed { messages: round } => {
                open = None;
                messages.extend(round);
            }
            // Only between rounds as well.
            Kept::Said(said) => {
                messages.extend(said.iter().map(|said| Message::user(said.content.clone())));
                everything_said.extend(said);
            }
            Kept::Reasoned(state) => reasoning = Some(state),
            Kept::Refused(known) => refused_images = Some(known),
        }
    }
    let mut cut_short = Vec::new();
    if let Some(unclosed) = open {
        let answered: BTreeSet<String> = unclosed
            .answered
            .values()
            .filter_map(|result| result.tool_call_id.clone())
            .collect();
        for message in unclosed.cut_short() {
            let unanswered = |id: &String| !answered.contains(id);
            if message.tool_call_id.as_ref().is_some_and(unanswered) {
                cut_short.push(messages.len());
            }
            messages.push(message);
        }
    }
    KeptWork {
        summarized,
        since: messages,
        reasoning,
        said: everything_said,
        refused_images,
        cut_short,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(id: &str, name: &str) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: json!({}),
        }
    }

    fn asked(calls: &[ToolCall]) -> Kept {
        Kept::Asked {
            text: "Looking.".to_string(),
            calls: calls.to_vec(),
        }
    }

    fn answered(position: usize, id: &str, result: &str) -> Kept {
        Kept::Answered {
            position,
            result: Message::tool(id, result),
        }
    }

    fn all(events: impl IntoIterator<Item = Kept>) -> Vec<Message> {
        assemble(events).all()
    }

    /// Each message as `role id-or-calls: text`, which is all a test here
    /// tells apart.
    fn shape(messages: &[Message]) -> Vec<String> {
        messages
            .iter()
            .map(|message| match message.role {
                MessageRole::Assistant => format!(
                    "assistant [{}]",
                    message
                        .tool_calls
                        .iter()
                        .flatten()
                        .map(|call| call.id.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                ),
                _ => format!(
                    "tool {}: {}",
                    message.tool_call_id.as_deref().unwrap_or("?"),
                    message.text()
                ),
            })
            .collect()
    }

    #[test]
    fn closed_rounds_are_kept_as_the_turn_carried_them() {
        let (a, b) = (call("call_a", "read_file"), call("call_b", "grep"));
        let first = vec![
            Message::assistant_with_tools("Looking.", vec![a.clone()]),
            Message::tool("call_a", "one"),
        ];
        let second = vec![
            Message::assistant_with_tools("", vec![b.clone()]),
            Message::tool("call_b", "two, and a note the turn added"),
        ];
        let kept = all([
            asked(std::slice::from_ref(&a)),
            Kept::Started { position: 0 },
            answered(0, "call_a", "one"),
            Kept::Closed {
                messages: first.clone(),
            },
            asked(std::slice::from_ref(&b)),
            Kept::Started { position: 0 },
            answered(0, "call_b", "two"),
            Kept::Closed {
                messages: second.clone(),
            },
        ]);

        // The closed round is what counts, not the steps that led to it.
        assert_eq!(kept, [first, second].concat());
    }

    #[test]
    fn a_round_cut_short_keeps_what_started_and_drops_what_did_not() {
        let calls = [
            call("call_a", "read_file"),
            call("call_b", "edit_file"),
            call("call_c", "bash"),
        ];
        let kept = all([
            asked(&calls),
            Kept::Started { position: 0 },
            Kept::LetRun { position: 0 },
            answered(0, "call_a", "one"),
            Kept::Started { position: 1 },
            Kept::LetRun { position: 1 },
        ]);

        assert_eq!(
            shape(&kept),
            [
                "assistant [call_a call_b]".to_string(),
                "tool call_a: one".to_string(),
                format!("tool call_b: {STOPPED_CALL_RESULT}"),
            ]
        );
        assert_eq!(kept[0].text(), "Looking.");
    }

    #[test]
    fn a_call_that_was_not_let_run_says_so_whoever_stopped_it() {
        let calls = [
            call("call_a", "edit_file"),
            call("call_b", "bash"),
            call("call_c", "bash"),
        ];
        let mut work = assemble([
            asked(&calls),
            Kept::Started { position: 0 },
            Kept::LetRun { position: 0 },
            Kept::Started { position: 1 },
        ]);
        let told = |partly: &str, never: &str| {
            [
                "assistant [call_a call_b]".to_string(),
                format!("tool call_a: {partly}"),
                format!("tool call_b: {never}"),
            ]
        };
        assert_eq!(shape(&work.since), told(STOPPED_CALL_RESULT, NEVER_RAN));
        work.stopped_by_the_person();
        let by_them = told(STOPPED_BY_THE_PERSON, NEVER_RAN_FOR_THE_PERSON);
        assert_eq!(shape(&work.since), by_them);
    }

    #[test]
    fn a_call_let_through_once_its_turn_is_over_must_not_run() {
        let (keeper, mut kept) = mpsc::unbounded_channel();
        let pass = |position| Pass {
            keeper: keeper.clone(),
            position,
        };
        assert!(pass(0).is_heard());
        rounds(&mut kept);
        assert!(!pass(1).is_heard());
    }

    #[test]
    fn what_the_person_said_stays_beside_a_summary_that_tells_of_it() {
        let round = |id: &str| {
            let messages = vec![
                Message::assistant_with_tools("", vec![call(id, "read_file")]),
                Message::tool(id, "read"),
            ];
            Kept::Closed { messages }
        };
        let said = AddedMessage::new(MessageId::new(), "use tabs");
        let work = assemble([
            round("call_a"),
            Kept::Said(vec![said.clone()]),
            Kept::Summarized,
            round("call_b"),
        ]);

        assert_eq!(work.said_ids(), [said.id]);
        let texts = |messages: Vec<Message>| -> Vec<String> {
            messages.iter().map(|m| m.text().into_owned()).collect()
        };
        assert_eq!(
            texts(work.clone().all()),
            ["", "read", "use tabs", "", "read"]
        );
        assert_eq!(texts(work.beside_the_summary()), ["use tabs", "", "read"]);
    }

    #[test]
    fn a_round_none_of_whose_calls_started_leaves_nothing() {
        let calls = [call("call_a", "read_file")];
        assert_eq!(all([asked(&calls)]), Vec::new());
        assert_eq!(all([]), Vec::new());
    }

    #[test]
    fn every_kept_call_has_exactly_one_result() {
        let calls = [call("call_a", "read_file"), call("call_b", "grep")];
        let closed = vec![
            Message::assistant_with_tools("", calls.to_vec()),
            Message::tool("call_a", "one"),
            Message::tool("call_b", "two"),
        ];
        for events in [
            vec![asked(&calls)],
            vec![asked(&calls), Kept::Started { position: 1 }],
            vec![
                asked(&calls),
                Kept::Started { position: 0 },
                Kept::Started { position: 1 },
                answered(1, "call_b", "two"),
            ],
            vec![
                asked(&calls),
                Kept::Closed { messages: closed },
                asked(&calls),
                Kept::Started { position: 0 },
            ],
        ] {
            let kept = all(events);
            let asked: Vec<&str> = kept
                .iter()
                .flat_map(|message| message.tool_calls.iter().flatten())
                .map(|call| call.id.as_str())
                .collect();
            let answered: Vec<&str> = kept
                .iter()
                .filter_map(|message| message.tool_call_id.as_deref())
                .collect();
            assert_eq!(asked, answered, "{:?}", shape(&kept));
        }
    }

    #[test]
    fn rounds_from_before_a_summary_are_told_apart_from_those_since() {
        let (a, b) = (call("call_a", "read_file"), call("call_b", "grep"));
        let round = |call: &ToolCall| Kept::Closed {
            messages: vec![
                Message::assistant_with_tools("", vec![call.clone()]),
                Message::tool(&call.id, "done"),
            ],
        };
        let work = assemble([round(&a), Kept::Summarized, round(&b)]);

        assert_eq!(shape(&work.summarized)[0], "assistant [call_a]");
        assert_eq!(shape(&work.since)[0], "assistant [call_b]");
        // A history that did not adopt the summary keeps both, in order.
        assert_eq!(
            shape(&work.all()),
            [
                "assistant [call_a]",
                "tool call_a: done",
                "assistant [call_b]",
                "tool call_b: done"
            ]
        );
    }

    #[test]
    fn what_was_sent_is_read_once_the_turn_is_dropped() {
        let (keeper, mut kept) = mpsc::unbounded_channel();
        let calls = [call("call_a", "bash")];
        keeper.send(asked(&calls)).unwrap();
        keeper.send(Kept::Started { position: 0 }).unwrap();
        keeper.send(Kept::LetRun { position: 0 }).unwrap();
        drop(keeper);

        assert_eq!(
            shape(&rounds(&mut kept).all()),
            [
                "assistant [call_a]".to_string(),
                format!("tool call_a: {STOPPED_CALL_RESULT}"),
            ]
        );
    }
}
