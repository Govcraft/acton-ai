//! The pictures an answer shows: files in the folder the model's tools work
//! in, such as a graph one of them made.
//!
//! An answer shows a picture with ordinary Markdown, `![what it is](path)`,
//! and [`TOLD`] tells the model so. A front end that can't draw pictures
//! leaves that sentence out and needs nothing else of this.
//!
//! [`ChatPictures`] is an actor that does all of it for an open chat. It
//! looks at the [`View`](crate::session::view::View) the chat publishes, so
//! nobody has to tell it anything, and a front end reads what came of it from
//! a [`Feed`]:
//!
//! ```rust,ignore
//! use acton_ai::pictures::{ChatPictures, PicturesConfig, Standing};
//!
//! // `files` is the `ProjectFiles` that prepares the person's messages.
//! let config = PicturesConfig::of(session.watch()).in_folder(&folder, &files);
//! let mut feed = config.feed();
//! ChatPictures::start(&mut runtime, config).await;
//!
//! while feed.changed().await {
//!     let pictures = feed.latest();
//!     // For the row of an answer:
//!     for hung in pictures.of(&row.id).into_iter().flat_map(|hung| hung.iter()) {
//!         match &hung.standing {
//!             Standing::Shown(picture) => draw(picture.kind(), picture.bytes()),
//!             Standing::Not(why) => say(&hung.path, why),
//!             _ => {}
//!         }
//!     }
//! }
//! ```
//!
//! - It reads one file at a time, the newest answer's first.
//! - A picture is read when an answer first names it, and once more when the
//!   answer is over, because a tool may have made it anew in between. After
//!   that it stays as it was, even when the file changes. A chat that is
//!   opened again has only the file as it is by then, and [`Hung::changed`]
//!   says when that is newer than the answer.
//! - The files are read by the actor that reads what the person names with
//!   an `@`, by the same rules. So the model can show nothing its tools may
//!   not read.
//! - Nothing on the web is loaded: an answer that names an address would
//!   have the program tell its server that the answer was read.
//! - The model is not told of a picture that could not be shown. Tell the
//!   person, with the path, so that they can open the file themselves.
//!
//! For a chat that is no [session](crate::session), [`names`] finds the
//! pictures in an answer, [`place`] says which file in the folder is meant,
//! and [`Picture`] is what may be drawn.

mod gallery;
mod named;
mod picture;

use crate::mention::WhyLeftOut;

pub use gallery::{ChatPictures, Feed, Hung, Pictures, PicturesConfig, Standing};
pub use named::{names, place};
pub use picture::{Kind, Picture, MOST_POINTS};

/// What the model is told by a front end that shows pictures, when it has
/// tools that work in a folder.
pub const TOLD: &str = "To show the person a picture that is a file in that folder, such as a \
graph you made, write ![what it shows](path) in your answer. Only JPEG, PNG, GIF and WebP files \
in the folder can be shown, never one from the web.";

/// Why a picture an answer names is not shown.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotShown {
    /// It is an address, on the web or on another computer. Nothing is
    /// loaded because an answer names it.
    Address,
    /// The model works in no folder.
    NoFolder,
    /// There is no picture file of that name in the folder.
    Missing,
    /// The runtime doesn't give it, as for a picture the person names.
    Refused(WhyLeftOut),
    /// Drawn, it would take too much memory.
    TooManyPoints {
        /// How wide it is.
        width: u32,
        /// How high it is.
        height: u32,
        /// How many frames it has.
        frames: u64,
    },
    /// The chat has so many pictures that the oldest are not kept.
    PutAway,
}
