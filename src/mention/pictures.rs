//! The pictures a message names, read as they are sent.

use super::text::{is_hidden, mentioned};
use super::walk::Reach;
use crate::messages::{Content, Image};
use crate::tools::security::PathValidationError;
use same_file::Handle;
use std::collections::HashSet;
use std::io::Read as _;
use std::path::{Path, PathBuf};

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

/// Whether a file's name says it is a picture a model can be sent.
pub(super) fn looks_like_a_picture(path: &Path) -> bool {
    const ENDINGS: [&str; 5] = ["png", "jpg", "jpeg", "gif", "webp"];
    path.extension()
        .and_then(|ending| ending.to_str())
        .is_some_and(|ending| ENDINGS.iter().any(|one| ending.eq_ignore_ascii_case(one)))
}

/// The pictures `text` names, then the text as it is, and what was left
/// out. Reads files, so not for a handler.
pub(super) fn prepare(reach: &Reach, text: &str) -> (Content, Vec<LeftOut>) {
    let mut content = Content::new();
    let mut left_out = Vec::new();
    let mut seen = HashSet::new();
    for readings in mentioned(text) {
        // A name with no file behind it is only text: `@someone`, or a file
        // that is gone by now.
        let named = readings
            .into_iter()
            .filter(|name| looks_like_a_picture(Path::new(name)))
            .map(|name| (reach.root().join(&name), name))
            .find(|(path, _)| path.exists());
        let Some((path, name)) = named else {
            continue;
        };
        match read(reach, &path, &mut seen) {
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
    path: &Path,
    seen: &mut HashSet<PathBuf>,
) -> Result<Option<Image>, WhyLeftOut> {
    let allowed = || reach.validator().validate_file(path).map_err(refused);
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
    let file = open.as_file_mut();
    let bytes = file.metadata().map_err(unreadable)?.len();
    if bytes > MAX_PICTURE_BYTES {
        return Err(WhyLeftOut::TooLarge { bytes });
    }
    let mut data = Vec::new();
    // It may have grown since.
    let read = file.take(MAX_PICTURE_BYTES + 1).read_to_end(&mut data);
    let read = read.map_err(unreadable)? as u64;
    if read > MAX_PICTURE_BYTES {
        return Err(WhyLeftOut::TooLarge { bytes: read });
    }
    let media_type = acton_llm::sniff_media_type(&data).ok_or(WhyLeftOut::NotAPicture)?;
    seen.insert(canonical);
    Ok(Some(Image::from_bytes(media_type, &data)))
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
