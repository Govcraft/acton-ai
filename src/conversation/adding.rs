//! Messages that go into a turn while it runs.
//!
//! A person who sees the model go the wrong way wants to say so at once,
//! not when it is done. A turn begun with
//! [`TurnOptions::add_from`](super::TurnOptions::add_from) asks the actor
//! named there, each time its tool calls have returned and before it sends
//! its next request, whether there is [`AnythingToAdd`]. What comes back
//! goes into the turn as the person's next messages, and the model reads
//! them with the results.
//!
//! A message is never lost, and never read twice:
//!
//! - Keep each one until the [`Added`] that names it, or the
//!   [`TurnEnded`](super::TurnEnded) that does. From then on the
//!   conversation's history has it, whatever becomes of the turn.
//! - One that neither named by the time the turn ended was not taken.
//!   Send it as the next message.

use crate::messages::Content;
use crate::types::{MessageId, TurnId};

/// Asks whether there is anything to add to a running turn. Sent by the
/// turn, between two of its rounds, to the actor named with
/// [`TurnOptions::add_from`](super::TurnOptions::add_from).
///
/// Answer with an [`Adding`] to the reply envelope, also when there is
/// nothing: the turn waits a second at most, and goes on without. An answer
/// that comes later is dropped, and the turn asks again at its next pause.
///
/// It does not ask when no request would follow, as after the last round
/// the turn may take or with the budget spent.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AnythingToAdd {
    /// The turn that asks.
    pub turn_id: TurnId,
    /// Which question of the turn this is, from 1.
    pub ask: u64,
}

impl AnythingToAdd {
    /// The question number `ask` of the turn `turn_id`. For an actor's own
    /// tests: the library makes the ones it sends.
    #[must_use]
    pub const fn new(turn_id: TurnId, ask: u64) -> Self {
        Self { turn_id, ask }
    }

    /// The answer that adds `messages`, in this order.
    #[must_use]
    pub fn answer(&self, messages: impl IntoIterator<Item = Addition>) -> Adding {
        Adding {
            turn_id: self.turn_id.clone(),
            ask: self.ask,
            messages: messages.into_iter().collect(),
        }
    }
}

/// The answer to [`AnythingToAdd`]. Make it with
/// [`AnythingToAdd::answer`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Adding {
    /// The turn that asked.
    pub turn_id: TurnId,
    /// The question this answers.
    pub ask: u64,
    /// What to add, in order. Often nothing.
    pub messages: Vec<Addition>,
}

/// A message to add to a running turn.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Addition {
    /// Names the message. [`Added`] gives it back.
    pub id: MessageId,
    /// What the person wrote, and any pictures with it.
    pub content: Content,
}

impl Addition {
    /// The message `content` under the name `id`.
    #[must_use]
    pub fn new(id: MessageId, content: impl Into<Content>) -> Self {
        Self {
            id,
            content: content.into(),
        }
    }
}

/// These messages are in the turn now, and in the conversation's history.
/// Sent by the turn to the actor that gave them, before the request that
/// carries them.
///
/// A turn with a checkpoint has stored them there first.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Added {
    /// The turn that took them.
    pub turn_id: TurnId,
    /// The messages, in order.
    pub messages: Vec<AddedMessage>,
}

impl Added {
    /// Says that the turn `turn_id` took `messages`. For an actor's own
    /// tests: the library makes the ones it sends.
    #[must_use]
    pub const fn new(turn_id: TurnId, messages: Vec<AddedMessage>) -> Self {
        Self { turn_id, messages }
    }
}

/// A message that went into a running turn.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct AddedMessage {
    /// The name it was given.
    pub id: MessageId,
    /// Its content, as the history holds it: a user message of its own.
    pub content: Content,
}

impl AddedMessage {
    /// The message `content` under the name `id`.
    #[must_use]
    pub fn new(id: MessageId, content: impl Into<Content>) -> Self {
        Self {
            id,
            content: content.into(),
        }
    }
}
