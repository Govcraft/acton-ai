//! Pointing at a file of the project with `@`.
//!
//! A person types `@`, sees the project's files with the closest match
//! first, and picks one. Its path goes into the message, and a picture goes
//! along as a picture. Everything but the drawing is here:
//!
//! - [`mention_at`] finds the `@…` the cursor is in.
//! - [`Picker`] is the list while it is open: which match is chosen, and
//!   what a pick does to the text. A front end draws it.
//! - [`ProjectFiles`] is an actor for one folder. It walks the folder beside
//!   its mailbox, keeps the list, and answers [`FindFiles`] with
//!   [`FilesFound`].
//! - [`PrepareMessage`] turns the text into what is sent: the pictures that
//!   were [`Attached`], those it names, then the text as written.
//! - [`mentions_in`] finds all of a finished text, as for a draft that
//!   moves to another folder.
//! - [`mention_of`] writes a file of the project as a mention, for one that
//!   was dropped or chosen another way.
//! - [`ReadPaste`] says whether a paste is the path of a picture, which is
//!   what a terminal makes of one that is dropped on it, and [`PasteRead`]
//!   puts a mention in its place.
//! - `copied` and `copied_pixels` make a picture from the clipboard one that
//!   can be [`Attached`], with the feature `pictures`.
//!
//! The list and the pictures keep to what the file tools may read, so a
//! person isn't offered a file the model would then be refused.
//!
//! ```rust,ignore
//! let files = ProjectFiles::start(&mut actors, ai.project_files().showing_to(&panel)).await;
//!
//! // After each keystroke.
//! match picker.typed(&text, cursor) {
//!     Looking::For(typed) => files.send(FindFiles { typed, at_most: 12 }).await,
//!     Looking::Over => files.send(StopFinding).await,
//!     _ => {}
//! }
//! // `panel` gives each `FilesFound` to `picker.found`, and draws
//! // `picker.matches`. On Enter, `picker.pick` says what to change.
//!
//! // Before sending.
//! let ready = files.ask(PrepareMessage::new(text)).await?;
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

#[cfg(feature = "pictures")]
mod copied;
mod dropped;
mod files;
mod picker;
mod pictures;
mod rank;
mod text;
mod walk;

#[cfg(feature = "pictures")]
pub use copied::{copied, copied_pixels, measures, small, NotCopied};
pub use dropped::{PasteRead, ReadPaste};
pub use files::{
    FilesFound, FindFiles, MessagePrepared, PrepareMessage, ProjectFiles, ProjectFilesConfig,
    StopFinding,
};
pub use picker::{Looking, Pick, Picker, Put};
pub(crate) use pictures::attached_of;
pub use pictures::{Attached, LeftOut, WhyLeftOut, COPIED, MAX_PICTURE_BYTES};
pub use rank::{FileMatch, MatchKind};
pub use text::{mention_at, mention_of, mentions_in, Mention};
pub use walk::Coverage;
