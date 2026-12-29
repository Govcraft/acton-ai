//! What a person writes to a conversation, before it is sent.
//!
//! The rules every front end needs around its text box, with no box, key
//! or screen in them:
//!
//! - [`MessageQueue`]: messages written while the model works wait here and
//!   go in turn, or into the running turn at its next pause. A failed
//!   answer holds them.
//! - [`Recall`]: the way back through the messages sent before, and down
//!   again to what was being written.
//! - [`Search`]: finds one of them by some of its letters, in this
//!   conversation and in others.
//! - [`TypedMessages`]: keeps what was typed on the disk, so that it is
//!   there when the conversation is opened again, and with it what was
//!   written and not sent: see [`KeepUnsent`].
//!
//! [`PlanWords`] reads what is typed about a plan first.
//! [`only_visible`] takes out of a pasted name what nobody can see in it.
//!
//! The first three are plain values with nothing in them that waits. The
//! actor that owns a conversation's input holds them and calls them from
//! its handlers. [`TypedMessages`] is an actor of its own, one for the program.

mod plan;
mod queue;
mod recall;
mod search;
pub(crate) mod typed;
mod unsent;
mod visible;

pub use plan::PlanWords;
pub use queue::{Goes, MessageQueue, Waiting};
pub use recall::{add_sent, sent_in, sent_list, Recall};
pub use search::{chats_searched, Found, Search, Searchable, CHATS_SEARCHED};
pub use typed::{
    KeepTyped, OpenTyped, ReadTyped, TypedError, TypedErrorKind, TypedKept, TypedMessages,
    TypedOpened, TypedRead, TypedRemoved, TYPED_BROUGHT_BACK,
};
pub use unsent::{
    DroppedPicture, KeepUnsent, LeaveNewChat, ListUnsent, NewChat, NewChatTaken, NotWritten,
    ReadUnsent, SavedUnsent, TakeNewChat, Unsent, UnsentError, UnsentErrorKind, UnsentIn,
    UnsentKept, UnsentListed, UnsentRead, UNSENT_PICTURE_BYTES,
};
pub use visible::only_visible;
