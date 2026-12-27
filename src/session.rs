//! One chat, for any front end.
//!
//! What an application needs to keep a conversation with a person, save it
//! and open it again, without anything about how it is shown. So far:
//!
//! - [`open`] finds a saved chat or makes a new one, and reads it.
//! - [`turn`] is what one turn added to the conversation, ready to save.
//! - [`note`] is what is kept with a saved turn besides its messages.
//! - [`row`] is a chat as a list to draw: questions, answers and commands.
//! - [`view`] is an open chat at one moment, with what runs and what waits.
//! - [`rules`] decides what happens in an open chat, and asks nobody.

pub mod note;
pub mod open;
pub mod row;
pub mod rules;
pub mod turn;
pub mod view;
