//! What was not sent, as a file.

use std::borrow::Cow;
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::{DroppedPicture, NotWritten, SavedUnsent, Unsent, UNSENT_PICTURE_BYTES};
use crate::input::typed::remove_file;
use crate::mention::COPIED;
use crate::messages::{Image, ImageDetail, ImageSource};
use crate::owner_only;
use crate::secrets::Secrets;

/// The layout this version writes. A file with a higher number is another
/// program's, and stays as it is.
const VERSION: u32 = 1;

/// How every version's file begins, so that the number is known without
/// reading the pictures.
const BEGINS: &str = "{\"version\":";

/// What a file can be other than words to bring back.
#[derive(Debug)]
pub(super) enum Trouble {
    /// A newer version of the program wrote it.
    Newer,
    /// The disk, or a file that is no such file.
    Io(io::Error),
}

impl From<io::Error> for Trouble {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// The layout. `version` is first in every one.
#[derive(Serialize, Deserialize)]
struct Stored<'a> {
    version: u32,
    #[serde(default)]
    keys_taken_out: bool,
    #[serde(default)]
    left_out: Vec<String>,
    #[serde(default)]
    text: String,
    #[serde(default)]
    dropped: Vec<StoredDrop>,
    #[serde(default)]
    names: Vec<String>,
    #[serde(default)]
    folder: Option<String>,
    #[serde(default, borrow)]
    pictures: Vec<StoredPicture<'a>>,
}

#[derive(Serialize, Deserialize)]
struct StoredDrop {
    at: Option<usize>,
    pasted: String,
}

/// One of `data` with its `media_type`, or `url`.
#[derive(Serialize, Deserialize, Default)]
struct StoredPicture<'a> {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    detail: Option<ImageDetail>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    media_type: Option<String>,
    #[serde(default, borrow, skip_serializing_if = "Option::is_none")]
    data: Option<Cow<'a, str>>,
}

/// Where a new version of `file` is written before it takes its place.
pub(super) fn partial_of(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_owned();
    name.push(".partial");
    name.into()
}

/// The version a file says it has. `None` for no file, and for one that
/// says nothing: that is no newer version's.
fn version_of(file: &Path) -> io::Result<Option<u32>> {
    let mut start = String::new();
    match std::fs::File::open(file) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        opened => {
            let mut bytes = Vec::new();
            opened?.take(64).read_to_end(&mut bytes)?;
            start.push_str(&String::from_utf8_lossy(&bytes));
        }
    }
    let number = start.strip_prefix(BEGINS).map(|rest| {
        let end = rest.find(|c: char| !c.is_ascii_digit());
        &rest[..end.unwrap_or(rest.len())]
    });
    // One too large to read is newer all the same.
    Ok(number
        .filter(|number| !number.is_empty())
        .map(|number| number.parse().unwrap_or(u32::MAX)))
}

fn not_newer(file: &Path) -> Result<(), Trouble> {
    match version_of(file)? {
        Some(version) if version > VERSION => Err(Trouble::Newer),
        _ => Ok(()),
    }
}

/// Puts `unsent` into `file` in the place of what was there, or removes the
/// file when there is nothing to keep. It is written beside the file first,
/// so whoever reads finds the old words or the new ones.
pub(super) fn keep(file: &Path, unsent: &Unsent, secrets: &Secrets) -> Result<NotWritten, Trouble> {
    not_newer(file)?;
    let partial = partial_of(file);
    if unsent.is_empty() {
        remove_file(&partial)?;
        remove_file(file)?;
        return Ok(NotWritten::default());
    }
    let (stored, lost) = stored(unsent, secrets);
    let body = serde_json::to_vec(&stored).map_err(io::Error::from)?;
    if let Some(folder) = file.parent() {
        owner_only::create_dir_all(folder)?;
    }
    // On the disk before it takes the old one's place: after a power cut some
    // file systems have the new name and not what was written.
    let written = owner_only::write_new(&partial, &body)
        .and_then(|new| new.sync_all())
        .and_then(|()| std::fs::rename(&partial, file));
    if let Err(error) = written {
        let _ = std::fs::remove_file(&partial);
        return Err(error.into());
    }
    Ok(lost)
}

/// What `file` holds, or `None` when there is none.
pub(super) fn read(file: &Path) -> Result<Option<SavedUnsent>, Trouble> {
    not_newer(file)?;
    let body = match std::fs::read(file) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        body => body?,
    };
    let stored: Stored<'_> = serde_json::from_slice(&body).map_err(io::Error::from)?;
    let mut unsent = Unsent::new(stored.text);
    unsent.names = stored.names;
    unsent.folder = stored.folder.map(PathBuf::from);
    unsent.dropped = stored
        .dropped
        .into_iter()
        .map(|StoredDrop { at, pasted }| DroppedPicture {
            // Whatever wrote the file, a place outside the text is none.
            at: at.filter(|at| unsent.text.is_char_boundary(*at)),
            pasted,
        })
        .collect();
    unsent.pictures = stored
        .pictures
        .into_iter()
        .filter_map(StoredPicture::into_image)
        .collect();
    Ok(Some(SavedUnsent {
        unsent,
        lost: NotWritten {
            keys: stored.keys_taken_out,
            pictures: stored.left_out,
        },
    }))
}

impl StoredPicture<'_> {
    fn into_image(self) -> Option<Image> {
        let mut image = match (self.url, self.media_type, self.data) {
            (Some(url), ..) => Image::from_url(url),
            (None, Some(media_type), Some(data)) => Image::from_base64(media_type, data),
            _ => return None,
        };
        image.name = self.name;
        image.detail = self.detail;
        Some(image)
    }
}

/// Takes known keys out of what is written, and remembers whether there was
/// one.
struct Cleaner<'a> {
    secrets: &'a Secrets,
    found: bool,
}

impl Cleaner<'_> {
    fn clean(&mut self, text: &str) -> String {
        match self.secrets.taken_out_of(text) {
            Some(cleaned) => {
                self.found = true;
                cleaned
            }
            None => text.to_string(),
        }
    }
}

/// `unsent` as it goes to the disk, and what of it does not.
fn stored<'a>(unsent: &'a Unsent, secrets: &Secrets) -> (Stored<'a>, NotWritten) {
    let mut keys = Cleaner {
        secrets,
        found: false,
    };
    let mut room = UNSENT_PICTURE_BYTES;
    let mut pictures = Vec::new();
    let mut left_out = Vec::new();
    for image in &unsent.pictures {
        let name = image.name.as_deref().map(|name| keys.clean(name));
        let size = image.byte_len().unwrap_or(0);
        let mut picture = StoredPicture {
            detail: image.detail,
            ..StoredPicture::default()
        };
        match &image.source {
            ImageSource::Base64 { media_type, data } if size <= room => {
                room -= size;
                picture.media_type = Some(media_type.clone());
                picture.data = Some(Cow::Borrowed(data));
            }
            ImageSource::Url(url) => picture.url = Some(keys.clean(url)),
            // Too large, or of a kind this layout does not know.
            _ => {
                left_out.push(name.unwrap_or_else(|| COPIED.to_string()));
                continue;
            }
        }
        picture.name = name;
        pictures.push(picture);
    }
    let dropped = unsent.dropped.iter().map(|dropped| StoredDrop {
        // Counted in the text as it is written.
        at: dropped
            .at
            .and_then(|at| unsent.text.get(..at))
            .map(|before| keys.clean(before).len()),
        pasted: keys.clean(&dropped.pasted),
    });
    let dropped = dropped.collect();
    // With a key taken out it would be the name of no folder.
    let folder = unsent.folder.as_deref().and_then(Path::to_str);
    let folder = folder.filter(|folder| keys.clean(folder) == *folder);
    let stored = Stored {
        version: VERSION,
        text: keys.clean(&unsent.text),
        names: unsent.names.iter().map(|name| keys.clean(name)).collect(),
        folder: folder.map(str::to_string),
        dropped,
        pictures,
        left_out,
        keys_taken_out: keys.found,
    };
    let lost = NotWritten {
        keys: stored.keys_taken_out,
        pictures: stored.left_out.clone(),
    };
    (stored, lost)
}
