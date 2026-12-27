//! One chat, for any front end.
//!
//! What an application needs to keep a conversation with a person, save it
//! and open it again, without anything about how it is shown. So far:
//!
//! - [`open`] finds a saved chat or makes a new one, and reads it.
//! - [`turn`] is what one turn added to the conversation, ready to save.
//! - [`note`] is what is kept with a saved turn besides its messages.

pub mod note;
pub mod open;
pub mod turn;
