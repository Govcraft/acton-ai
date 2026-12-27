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
//!
//! Both are plain values with nothing in them that waits. The actor that
//! owns a conversation's input holds them and calls them from its handlers.

mod queue;
mod recall;

pub use queue::{Goes, MessageQueue, Waiting};
pub use recall::{add_sent, sent_list, Recall};
