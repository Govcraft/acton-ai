//! What a front end does itself, in its place among what waits.
//!
//! A person can write something while a turn runs that is for their front
//! end and not for the model, such as "show the receipt" or "clear the
//! chat". It has to wait until what was sent before it is over, and what is
//! sent after it has to wait for it. So it goes into the session's queue as
//! an [`Errand`], under the text the person sees there, and is taken back
//! like a message.
//!
//! When its turn comes, the session sends the front end [`YourTurn`] and
//! starts nothing else. [`View::errand`](super::view::View::errand) shows
//! it to everybody. The session goes on at [`ErrandOver`], or when the front
//! end's actor has stopped. What the errand is, the session never knows.
//!
//! One that works with the files the chat works with is sent
//! [`alone`](Errand::alone): a command that checks them, for instance.

use super::chat::Submitted;
use super::row::RowId;
use crate::input::Waiting;
use acton_reactive::prelude::*;
use std::sync::Arc;

/// To the session: this waits for its turn, and `front_end` does it.
///
/// It begins at once when nothing runs. No model is asked, so it also goes
/// in a chat whose person has yet to choose one. It leaves no row. The
/// answer is [`Submitted`].
#[acton_message]
pub struct Errand {
    pub(super) row: RowId,
    pub(super) text: Arc<str>,
    pub(super) front_end: ActorHandle,
    pub(super) alone: bool,
}

impl Errand {
    /// An errand of `front_end`, shown in the queue as `text`.
    #[must_use]
    pub fn new(text: impl Into<Arc<str>>, front_end: &ActorHandle) -> Self {
        Self {
            row: RowId::new(),
            text: text.into(),
            front_end: front_end.clone(),
            alone: false,
        }
    }

    /// Nothing of the chat goes on beside it, and the person can stop it like
    /// a turn: [`Stop`](super::chat::Stop) sends the front end
    /// [`StopErrand`]. Until [`ErrandOver`] the chat is busy, so neither
    /// [`TryAgain`](super::chat::TryAgain) nor [`Clear`](super::chat::Clear)
    /// does anything.
    #[must_use]
    pub const fn alone(mut self) -> Self {
        self.alone = true;
        self
    }

    /// One that waits already, in a queue that came from [another
    /// runtime](super::sessions::OpenSession::with_queue): `front_end` does
    /// it from here on. It keeps its name and its place.
    #[must_use]
    pub fn from_queue(waiting: &Waiting<RowId>, front_end: &ActorHandle) -> Self {
        Self {
            row: waiting.id.clone(),
            text: Arc::clone(&waiting.text),
            front_end: front_end.clone(),
            alone: waiting.alone,
        }
    }

    /// Names it, in the queue and while it is done.
    #[must_use]
    pub const fn row(&self) -> &RowId {
        &self.row
    }
}

impl Request for Errand {
    type Response = Submitted;
}

/// From the session to the front end: nothing else runs, so do it now, and
/// then answer with [`ErrandOver`].
///
/// Meanwhile the session takes [`Clear`](super::chat::Clear) although
/// messages wait. They go to the chat that begins then.
/// [`TryAgain`](super::chat::TryAgain) ends the errand and begins the turn
/// before anything that waits. Neither goes for one that is
/// [`alone`](Errand::alone). When the chat closes, it does not wait for the
/// errand.
#[acton_message]
pub struct YourTurn {
    /// The errand.
    pub row: RowId,
    /// Its text.
    pub text: Arc<str>,
}

/// From the session to the front end: the person stopped the errand that is
/// [`alone`](Errand::alone). The session still waits for [`ErrandOver`].
#[acton_message]
pub struct StopErrand {
    /// The errand.
    pub row: RowId,
}

/// To the session: the errand is done, and what waits may go.
///
/// It does nothing for an errand that is not the one at hand.
#[acton_message]
pub struct ErrandOver {
    /// The errand.
    pub row: RowId,
}
