//! Pointing at a file of the project with `@`.
//!
//! A person types `@`, sees the project's files with the closest match
//! first, and picks one. Its path goes into the message, and a picture goes
//! along as a picture. Everything but the drawing is here:
//!
//! - [`mention_at`] finds the `@…` the cursor is in.
//! - [`ProjectFiles`] is an actor for one folder. It walks the folder beside
//!   its mailbox, keeps the list, and answers [`FindFiles`] with
//!   [`FilesFound`].
//! - [`PrepareMessage`] turns the text into what is sent: the pictures it
//!   names, then the text as written.
//!
//! The list and the pictures keep to what the file tools may read, so a
//! person isn't offered a file the model would then be refused.
//!
//! ```rust,ignore
//! let files = ProjectFiles::start(&mut actors, ai.project_files().showing_to(&panel)).await;
//!
//! // After each keystroke.
//! match mention_at(&text, cursor) {
//!     Some(mention) => files.send(FindFiles { typed: mention.typed, at_most: 12 }).await,
//!     None => files.send(StopFinding).await,
//! }
//! // When one is picked, `FileMatch::insert` replaces `mention.range`.
//!
//! // Before sending.
//! let ready = files.ask(PrepareMessage { text }).await?;
//! conversation.send(ready.content).await?;
//! ```
//!
//! # In the text
//!
//! `@src/main.rs`, or `@"my notes.md"` for a name with a space. Inside the
//! quotes `\"` and `\\` stand for a quote and a backslash, and a character
//! that can't be seen is written as `\u{202e}`. A mention is ordinary text,
//! so a saved or queued message needs nothing more than its text.
//!
//! Only the path is sent. The model reads the file with its tools.

mod files;
mod pictures;
mod rank;
mod text;
mod walk;

pub use files::{
    FilesFound, FindFiles, MessagePrepared, PrepareMessage, ProjectFiles, ProjectFilesConfig,
    StopFinding,
};
pub use pictures::{LeftOut, WhyLeftOut, MAX_PICTURE_BYTES};
pub use rank::{FileMatch, MatchKind};
pub use text::{mention_at, Mention};
pub use walk::Coverage;
