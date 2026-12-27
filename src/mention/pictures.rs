//! The pictures a message names, read as they are sent.

use super::text::{is_hidden, mentions_in};
use super::walk::Reach;
use crate::messages::{Content, Image};
use crate::tools::security::PathValidationError;
use same_file::Handle;
use std::collections::HashSet;
use std::fmt;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The largest picture that goes along. Providers take less than this, each
/// with its own limit; this one keeps a huge file out of memory.
pub const MAX_PICTURE_BYTES: u64 = 20 * 1024 * 1024;

/// A picture that the text names and that does not go along.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct LeftOut {
    /// Its path as the person wrote it, safe to show.
    pub shown: String,
    /// Why it stays behind.
    pub why: WhyLeftOut,
}

/// Why a picture does not go along.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum WhyLeftOut {
    /// The file tools may not read it: it is outside the folder, in one they
    /// are kept out of, or a link to such a place.
    OutOfReach,
    /// It is not a JPEG, PNG, GIF or WebP image, whatever its name says.
    NotAPicture,
    /// It is larger than [`MAX_PICTURE_BYTES`].
    TooLarge {
        /// Its size.
        bytes: u64,
    },
    /// It could not be read.
    Unreadable {
        /// What went wrong.
        reason: String,
    },
}

/// A picture that goes with a message without being named in its text: one
/// the person pasted, dropped or chose in a dialog.
#[derive(Clone)]
#[non_exhaustive]
pub enum Attached {
    /// The picture itself, as from the clipboard.
    Bytes {
        /// What to call it, for the person and for a note to the model.
        /// [`COPIED`] when it has no name.
        name: String,
        /// The file's bytes: a JPEG, PNG, GIF or WebP image.
        data: Arc<[u8]>,
    },
    /// A file the person chose, anywhere on the disk.
    ///
    /// It is not held to what the file tools may read, because the choice is
    /// the person's. So never fill this from what a model said.
    File(PathBuf),
    /// A picture that was read before: one that waits beside a draft, or
    /// that came back with a message the person changes. See
    /// [`Question::attached`](crate::session::row::Question::attached).
    ///
    /// When the text names a file with the very same picture, it goes once.
    Image(Image),
}

/// What a picture that has no name is called, by the person and the model
/// alike: one that was copied from a page or from the screen. It is the same
/// in every front end.
pub const COPIED: &str = "copied picture";

impl Attached {
    /// A picture by its bytes.
    #[must_use]
    pub fn bytes(name: impl Into<String>, data: impl Into<Arc<[u8]>>) -> Self {
        Self::Bytes {
            name: name.into(),
            data: data.into(),
        }
    }

    /// A file the person chose.
    #[must_use]
    pub fn file(path: impl Into<PathBuf>) -> Self {
        Self::File(path.into())
    }

    /// Reads the picture, with the checks every picture of a message gets.
    /// A front end that does it when the picture is pasted can say at once
    /// that it won't do, and keeps the result as [`Attached::Image`].
    ///
    /// Reads the disk, so not for a handler:
    /// [`PrepareMessage`](super::PrepareMessage) does it beside the mailbox.
    ///
    /// # Errors
    ///
    /// Returns why it cannot go along.
    pub fn read(&self) -> Result<Image, WhyLeftOut> {
        match self {
            Self::Image(image) => checked(image),
            Self::Bytes { data, .. } => picture_of(data),
            Self::File(path) => {
                // Opening a pipe would wait for someone to write to it.
                if !std::fs::metadata(path).map_err(unreadable)?.is_file() {
                    return Err(WhyLeftOut::Unreadable {
                        reason: "it is not a regular file".to_string(),
                    });
                }
                read_open(&mut std::fs::File::open(path).map_err(unreadable)?)
            }
        }
        .map(|image| image.with_name(self.name()))
    }

    /// What the picture is called where the model may read it: without the
    /// folders of a file, which say things about the person's disk.
    fn name(&self) -> String {
        match self {
            Self::File(path) => path
                .file_name()
                .map_or_else(|| self.shown(), |name| shown(&name.to_string_lossy())),
            Self::Bytes { .. } | Self::Image(_) => self.shown(),
        }
    }

    /// What to call it to the person, safe to show: a file by its whole
    /// path.
    #[must_use]
    pub fn shown(&self) -> String {
        match self {
            Self::Bytes { name, .. } => shown(name),
            Self::File(path) => shown(&path.to_string_lossy()),
            Self::Image(image) => shown(image.name.as_deref().unwrap_or(COPIED)),
        }
    }
}

// The bytes are large and private.
impl fmt::Debug for Attached {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bytes { name, data } => f
                .debug_struct("Bytes")
                .field("name", name)
                .field("data", &format_args!("{} bytes", data.len()))
                .finish(),
            Self::File(path) => f.debug_tuple("File").field(path).finish(),
            Self::Image(image) => f.debug_tuple("Image").field(image).finish(),
        }
    }
}

/// Whether a file's name says it is a picture a model can be sent.
pub(super) fn looks_like_a_picture(path: &Path) -> bool {
    const ENDINGS: [&str; 5] = ["png", "jpg", "jpeg", "gif", "webp"];
    path.extension()
        .and_then(|ending| ending.to_str())
        .is_some_and(|ending| ENDINGS.iter().any(|one| ending.eq_ignore_ascii_case(one)))
}

/// Those of a message's `images` that its `text` does not name.
///
/// [`prepare`] puts the attached ones first and reads a named file once. So
/// each name in the text stands for the last image that is called so, and an
/// attached one of the same name is another picture.
pub(crate) fn attached_of(text: &str, images: &[Image]) -> Vec<Image> {
    let mut named = HashSet::new();
    for readings in mentions_in(text) {
        let last = readings.iter().find_map(|name| {
            let name = shown(&name.typed);
            let called = |image: &Image| image.name.as_ref() == Some(&name);
            images.iter().rposition(called)
        });
        named.extend(last);
    }
    let attached = images.iter().enumerate();
    let attached = attached.filter(|(at, _)| !named.contains(at));
    attached.map(|(_, image)| image.clone()).collect()
}

/// The `attached` pictures, those `text` names, then the text as it is, and
/// what was left out. Without a `reach` the text names nothing. The text may
/// name a file of `dropped` wherever it is. Reads files, so not for a
/// handler.
pub(super) fn prepare(
    reach: Option<&Reach>,
    text: &str,
    attached: &[Attached],
    dropped: &HashSet<PathBuf>,
) -> (Content, Vec<LeftOut>) {
    let mut content = Content::new();
    let mut left_out = Vec::new();
    let mut seen = HashSet::new();
    for one in attached {
        // Known by its place, so that naming it as well sends it once.
        if let Attached::File(path) = one {
            if let Ok(canonical) = path.canonicalize() {
                if !seen.insert(canonical) {
                    continue;
                }
            }
        }
        match one.read() {
            Ok(image) => content.push_image(image),
            Err(why) => left_out.push(LeftOut {
                shown: one.shown(),
                why,
            }),
        }
    }
    let Some(reach) = reach else {
        content.push_text(text);
        return (content, left_out);
    };
    for readings in mentions_in(text) {
        // A name with no file behind it is only text: `@someone`, or a file
        // that is gone by now.
        let named = readings
            .into_iter()
            .map(|reading| reading.typed)
            .filter(|name| looks_like_a_picture(Path::new(name)))
            .map(|name| (reach.root().join(&name), name))
            .find(|(path, _)| {
                // One on another computer is refused below, unseen.
                reach.validator().refuse_to_reach_out(path).is_err() || path.exists()
            });
        let Some((path, name)) = named else {
            continue;
        };
        match read(reach, dropped, &path, &mut seen) {
            // It came back with an earlier message that did not say that
            // the text names it.
            Ok(Some(image)) if came_back(attached, &image) => {}
            Ok(Some(image)) => content.push_image(image.with_name(shown(&name))),
            Ok(None) => {}
            Err(why) => {
                let shown = shown(&name);
                let one = LeftOut { shown, why };
                if !left_out.contains(&one) {
                    left_out.push(one);
                }
            }
        }
    }
    content.push_text(text);
    (content, left_out)
}

/// Whether one of `attached` was read before and is the same picture.
fn came_back(attached: &[Attached], image: &Image) -> bool {
    attached
        .iter()
        .any(|one| matches!(one, Attached::Image(earlier) if earlier.source == image.source))
}

/// `name` as it can be shown: a character that draws nothing is replaced.
fn shown(name: &str) -> String {
    let visible = |c| {
        if is_hidden(c) {
            char::REPLACEMENT_CHARACTER
        } else {
            c
        }
    };
    name.chars().map(visible).collect()
}

/// Reads the picture at `path`. `None` for one that is in `seen` already.
///
/// The path is checked before the file is opened and again after, against
/// the file that is open. So a file that is swapped for a link in between
/// is refused, and what is read is what was allowed.
fn read(
    reach: &Reach,
    dropped: &HashSet<PathBuf>,
    path: &Path,
    seen: &mut HashSet<PathBuf>,
) -> Result<Option<Image>, WhyLeftOut> {
    reach
        .validator()
        .refuse_to_reach_out(path)
        .map_err(refused)?;
    let allowed = || match path.canonicalize() {
        // The person chose this very file.
        Ok(chosen) if dropped.contains(&chosen) => Ok(chosen),
        _ => reach.validator().validate_file(path).map_err(refused),
    };
    let canonical = allowed()?;
    if seen.contains(&canonical) {
        return Ok(None);
    }
    let mut open = std::fs::File::open(&canonical)
        .and_then(Handle::from_file)
        .map_err(unreadable)?;
    if allowed()? != canonical || Handle::from_path(&canonical).map_err(unreadable)? != open {
        return Err(WhyLeftOut::Unreadable {
            reason: "the file changed while it was opened".to_string(),
        });
    }
    let image = read_open(open.as_file_mut())?;
    seen.insert(canonical);
    Ok(Some(image))
}

/// Reads a picture from `file`, if it is one and not too large.
fn read_open(file: &mut std::fs::File) -> Result<Image, WhyLeftOut> {
    let bytes = file.metadata().map_err(unreadable)?.len();
    if bytes > MAX_PICTURE_BYTES {
        return Err(WhyLeftOut::TooLarge { bytes });
    }
    let mut data = Vec::new();
    // It may have grown since.
    let read = file.take(MAX_PICTURE_BYTES + 1).read_to_end(&mut data);
    read.map_err(unreadable)?;
    picture_of(&data)
}

fn picture_of(data: &[u8]) -> Result<Image, WhyLeftOut> {
    let bytes = data.len() as u64;
    if bytes > MAX_PICTURE_BYTES {
        return Err(WhyLeftOut::TooLarge { bytes });
    }
    let media_type = acton_llm::sniff_media_type(data).ok_or(WhyLeftOut::NotAPicture)?;
    Ok(Image::from_bytes(media_type, data))
}

/// A picture that was read before, if a model can be sent it.
fn checked(image: &Image) -> Result<Image, WhyLeftOut> {
    let bytes = image.byte_len().unwrap_or_default() as u64;
    if bytes > MAX_PICTURE_BYTES {
        return Err(WhyLeftOut::TooLarge { bytes });
    }
    image.validate().map_err(|_| WhyLeftOut::NotAPicture)?;
    Ok(image.clone())
}

fn unreadable(error: std::io::Error) -> WhyLeftOut {
    WhyLeftOut::Unreadable {
        reason: error.to_string(),
    }
}

fn refused(error: PathValidationError) -> WhyLeftOut {
    match error {
        PathValidationError::CanonicalizeError { reason, .. } => WhyLeftOut::Unreadable { reason },
        _ => WhyLeftOut::OutOfReach,
    }
}
