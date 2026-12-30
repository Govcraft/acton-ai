//! One chat, for any front end.
//!
//! What an application needs to keep a conversation with a person, save it
//! and open it again, without anything about how it is shown:
//!
//! - [`open`] finds a saved chat or makes a new one, and reads it.
//! - [`sessions`] runs open chats, each in an actor of its own, and
//!   [`chat`] is what such an actor is told and says.
//! - [`asked`] is what a chat asks the person, and how they answer.
//! - [`when_done`] has a chat go on while the person is elsewhere, and close
//!   by itself once its work is over.
//! - [`choices`] is the provider, effort and temperature of a chat, and
//!   [`next`] is all that its next question is sent with.
//! - [`view`] is an open chat at one moment, with what runs and what waits.
//! - [`row`] is a chat as a list to draw: questions, answers and commands.
//!
//! The parts it is made of can be used without the actor too:
//!
//! - [`rules`] decides what happens in an open chat, and asks nobody.
//! - [`turn`] is what one turn added to the conversation, ready to save.
//! - [`note`] is what is kept with a saved turn besides its messages.
//! - [`back`] is where a chat can be taken back to, what that would undo,
//!   and how it is done.

pub mod asked;
pub mod back;
mod beside;
pub(crate) mod broke_off;
pub mod chat;
pub mod choices;
mod companions;
pub mod errand;
mod ledger;
pub mod next;
pub mod note;
pub mod open;
mod room;
pub mod row;
pub mod rules;
pub mod sessions;
mod took;
pub mod turn;
pub mod view;
pub mod when_done;
