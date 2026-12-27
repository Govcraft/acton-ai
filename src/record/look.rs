//! Reading what a turn on record sent the model, and which turns are beside
//! it.
//!
//! What the last turn sent is what a person asks for first. To see when the
//! model lost something, they go back from there turn by turn.
//! [`TurnRecords`](super::TurnRecords) answers [`ReadContext`] with one turn
//! and the ones before and after it, so a front end keeps only which turn it
//! shows.

use std::path::PathBuf;

use acton_reactive::prelude::*;

use super::turns::{on_record, read_whole, OnRecord};
use super::{ContextFigures, RunRecord, StoredRecord};
use crate::types::{ConversationId, TurnId};

/// Asks [`TurnRecords`](super::TurnRecords) what a turn's last request
/// carried. Answered with [`ContextRead`].
///
/// ```no_run
/// use acton_ai::record::{ContextSent, ReadContext};
/// use acton_ai::types::ConversationId;
/// use acton_reactive::prelude::*;
///
/// # async fn look(records: ActorHandle, chat: ConversationId) -> Result<(), AskError> {
/// let last = records.ask(ReadContext::last(chat.clone())).await?.at;
/// if let Some(before) = last.and_then(|last| last.earlier) {
///     let earlier = records.ask(ReadContext::of(chat, before)).await?.at;
///     if let Some(ContextSent::Request(figures)) = earlier.map(|at| at.sent) {
///         println!("{:?}", figures.lost);
///     }
/// }
/// # Ok(())
/// # }
/// ```
#[acton_message]
#[non_exhaustive]
pub struct ReadContext {
    /// The conversation, kept or not.
    pub conversation: ConversationId,
    /// Which of its turns.
    pub which: WhichTurn,
}

/// Which turn of a conversation is asked for. A turn that still runs is
/// none of them: what it sent is known when it ends.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum WhichTurn {
    /// The last one on record.
    Last,
    /// This one.
    This(TurnId),
    /// The one before this on record. This one need not be, as when its
    /// record was removed.
    Before(TurnId),
    /// The one after it, likewise.
    After(TurnId),
}

impl ReadContext {
    /// Of the last turn on record.
    #[must_use]
    pub const fn last(conversation: ConversationId) -> Self {
        Self::which(conversation, WhichTurn::Last)
    }

    /// Of `turn`.
    #[must_use]
    pub const fn of(conversation: ConversationId, turn: TurnId) -> Self {
        Self::which(conversation, WhichTurn::This(turn))
    }

    /// Of the turn before `turn`.
    #[must_use]
    pub const fn before(conversation: ConversationId, turn: TurnId) -> Self {
        Self::which(conversation, WhichTurn::Before(turn))
    }

    /// Of the turn after `turn`.
    #[must_use]
    pub const fn after(conversation: ConversationId, turn: TurnId) -> Self {
        Self::which(conversation, WhichTurn::After(turn))
    }

    const fn which(conversation: ConversationId, which: WhichTurn) -> Self {
        Self {
            conversation,
            which,
        }
    }
}

impl Request for ReadContext {
    type Response = ContextRead;
}

/// What a turn sent, for whoever asked with [`ReadContext`].
#[acton_message]
#[non_exhaustive]
pub struct ContextRead {
    /// The conversation.
    pub conversation: ConversationId,
    /// The turn. `None` when there is no such one: no turn is on record, or
    /// none before or after the one that was named.
    pub at: Option<ContextAt>,
}

/// What one turn sent the model, and the turns to go to from it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ContextAt {
    /// The turn.
    pub turn: TurnId,
    /// What the person wrote in it, to tell it by. `None` when no record
    /// says.
    pub message: Option<String>,
    /// What it sent.
    pub sent: ContextSent,
    /// The turn before it on record.
    pub earlier: Option<TurnId>,
    /// The turn after it on record that does not still run.
    pub later: Option<TurnId>,
}

impl ContextAt {
    /// What `record` says of its turn, with no other turn to go to. For an
    /// application that keeps the last turn's record in memory only, as
    /// [`RunRecorder::finish`](super::RunRecorder::finish) gives it.
    #[must_use]
    pub fn of(turn: &TurnId, record: &RunRecord) -> Self {
        Self {
            turn: turn.clone(),
            message: record.meta["input"]["stdin"].as_str().map(str::to_string),
            sent: ContextFigures::of(turn, record).map_or(ContextSent::Nothing, |figures| {
                ContextSent::Request(Box::new(figures))
            }),
            earlier: None,
            later: None,
        }
    }

    fn without(turn: TurnId, sent: ContextSent) -> Self {
        Self {
            turn,
            message: None,
            sent,
            earlier: None,
            later: None,
        }
    }
}

/// What there is to say of what a turn sent.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContextSent {
    /// What its last request carried.
    Request(Box<ContextFigures>),
    /// It ended before it asked a model anything.
    Nothing,
    /// It still runs.
    StillRuns,
    /// It has no record: that was removed, or never kept.
    NotOnRecord,
    /// Its record cannot be read.
    NotRead {
        /// Why.
        why: String,
    },
}

/// Answers a [`ReadContext`] from the conversation's `folder`.
pub(super) async fn look(
    records: &ActorHandle,
    folder: PathBuf,
    asked: ReadContext,
) -> ContextRead {
    let ReadContext {
        conversation,
        which,
    } = asked;
    let OnRecord { files, running } = on_record(records, &conversation, &folder).await;
    let turns: Vec<TurnId> = files
        .into_iter()
        .filter(|file| !file.running)
        .map(|file| file.turn)
        .collect();
    let wanted = match which {
        WhichTurn::Last => turns.last().cloned(),
        WhichTurn::This(turn) => Some(turn),
        WhichTurn::Before(turn) => beside(&turn, &turns).0,
        WhichTurn::After(turn) => beside(&turn, &turns).1,
    };
    let Some(turn) = wanted else {
        return ContextRead {
            conversation,
            at: None,
        };
    };
    let (earlier, later) = beside(&turn, &turns);
    let found = if running.contains(&turn) {
        // It may have no file yet.
        ContextAt::without(turn, ContextSent::StillRuns)
    } else {
        match read_whole(records, &conversation, folder, Some(turn.clone())).await {
            Ok(Some(StoredRecord { running: true, .. })) => {
                ContextAt::without(turn, ContextSent::StillRuns)
            }
            Ok(Some(StoredRecord { record, .. })) => ContextAt::of(&turn, &record),
            Ok(None) => ContextAt::without(turn, ContextSent::NotOnRecord),
            Err(error) => {
                let why = error.to_string();
                ContextAt::without(turn, ContextSent::NotRead { why })
            }
        }
    };
    ContextRead {
        conversation,
        at: Some(ContextAt {
            earlier,
            later,
            ..found
        }),
    }
}

/// The turns right before and right after `turn` in `turns`, which are in
/// the order they began. `turn` need not be one of them. A turn's ID sorts
/// by when the turn began.
fn beside(turn: &TurnId, turns: &[TurnId]) -> (Option<TurnId>, Option<TurnId>) {
    let here = turn.to_string();
    let names: Vec<String> = turns.iter().map(ToString::to_string).collect();
    let before = names.iter().rposition(|name| *name < here);
    let after = names.iter().position(|name| *name > here);
    let named = |at: Option<usize>| at.and_then(|at| turns.get(at)).cloned();
    (named(before), named(after))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_has_neighbours_whether_or_not_it_is_on_record() {
        let mut turns: Vec<TurnId> = (0..3).map(|_| TurnId::new()).collect();
        turns.sort_by_key(ToString::to_string);
        let [one, two, three] = &turns[..] else {
            panic!("three turns");
        };
        let some = |turn: &TurnId| Some(turn.clone());
        assert_eq!(beside(two, &turns), (some(one), some(three)));
        assert_eq!(beside(one, &turns), (None, some(two)));
        assert_eq!(beside(three, &turns), (some(two), None));
        let without = [one.clone(), three.clone()];
        assert_eq!(beside(two, &without), (some(one), some(three)));
        assert_eq!(beside(two, &[]), (None, None));
    }
}
