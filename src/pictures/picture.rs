//! One picture, ready to be drawn.

use std::fmt;
use std::sync::Arc;

use crate::mention::{self, WhyLeftOut};
use crate::messages::{Image, ImageSource};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;

use super::NotShown;

/// The most points a picture may have to be shown, over all the frames of
/// one that moves. Drawn, each takes four bytes, so this is 256 MB. A small
/// file can claim far more.
pub const MOST_POINTS: u64 = 64 * 1000 * 1000;

/// The kinds of picture that are shown, which are the ones the runtime reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Kind {
    /// A JPEG picture.
    Jpeg,
    /// A PNG picture.
    Png,
    /// A GIF picture, which may move.
    Gif,
    /// A WebP picture, which may move.
    Webp,
}

impl Kind {
    fn of(media_type: &str) -> Option<Self> {
        match media_type {
            "image/jpeg" => Some(Self::Jpeg),
            "image/png" => Some(Self::Png),
            "image/gif" => Some(Self::Gif),
            "image/webp" => Some(Self::Webp),
            _ => None,
        }
    }
}

/// A picture as its file had it when it was read.
///
/// Two of them are the same when they are one: reading a file again gives
/// another, whatever is in it. Compare [`bytes`](Self::bytes) for that.
#[derive(Clone)]
pub struct Picture {
    kind: Kind,
    bytes: Arc<[u8]>,
    points: u64,
}

impl PartialEq for Picture {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.bytes, &other.bytes)
    }
}

impl Eq for Picture {}

// The bytes are large and private.
impl fmt::Debug for Picture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Picture")
            .field("kind", &self.kind)
            .field("bytes", &format_args!("{} bytes", self.bytes.len()))
            .finish()
    }
}

impl Picture {
    /// The picture the runtime has read. This takes a while for a large one,
    /// so it is not for a handler.
    ///
    /// # Errors
    ///
    /// Says why it can't be shown: it has too many points, or it doesn't say
    /// how many.
    pub fn of(image: &Image) -> Result<Self, NotShown> {
        let unreadable = |reason: &str| {
            NotShown::Refused(WhyLeftOut::Unreadable {
                reason: reason.to_owned(),
            })
        };
        let ImageSource::Base64 {
            media_type, data, ..
        } = &image.source
        else {
            return Err(NotShown::Address);
        };
        let kind = Kind::of(media_type).ok_or(NotShown::Refused(WhyLeftOut::NotAPicture))?;
        let (width, height) = mention::measures(image)
            .ok_or_else(|| unreadable("it does not say how large it is"))?;
        let bytes = STANDARD
            .decode(data.as_bytes())
            .map_err(|_| unreadable("its data is damaged"))?;
        let frames = match kind {
            Kind::Gif => frames_of_gif(&bytes),
            Kind::Webp => frames_of_webp(&bytes),
            Kind::Jpeg | Kind::Png => 1,
        };
        let one = u64::from(width) * u64::from(height);
        let points = one.saturating_mul(frames.max(1));
        if points > MOST_POINTS {
            return Err(NotShown::TooManyPoints {
                width,
                height,
                frames,
            });
        }
        Ok(Self {
            kind,
            bytes: bytes.into(),
            points,
        })
    }

    /// What kind of picture it is.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        self.kind
    }

    /// How many points it has, over all its frames.
    #[must_use]
    pub const fn points(&self) -> u64 {
        self.points
    }

    /// The bytes of its file.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// How many frames the GIF picture in `bytes` has, as far as it can be read.
fn frames_of_gif(bytes: &[u8]) -> u64 {
    /// What follows the flags of a header or a frame: its table of colors.
    fn colors(flags: u8) -> usize {
        if flags & 0x80 == 0 {
            0
        } else {
            3 << ((flags & 7) + 1)
        }
    }
    /// Where the blocks that begin at `at` end. Each says how long it is,
    /// and an empty one is the last.
    fn past_blocks(bytes: &[u8], mut at: usize) -> Option<usize> {
        loop {
            let length = usize::from(*bytes.get(at)?);
            at += 1 + length;
            if length == 0 {
                return Some(at);
            }
        }
    }
    let count = |frames: &mut u64| -> Option<()> {
        let mut at = 13 + colors(*bytes.get(10)?);
        loop {
            at = match *bytes.get(at)? {
                0x21 => past_blocks(bytes, at + 2)?,
                0x2C => {
                    *frames += 1;
                    // The frame's place, its colors, and one byte on how it
                    // is packed.
                    past_blocks(bytes, at + 11 + colors(*bytes.get(at + 9)?))?
                }
                _ => return None,
            };
        }
    };
    let mut frames = 0;
    // It ends at the first byte that is neither, which is how a GIF ends.
    let _ = count(&mut frames);
    frames
}

/// How many frames the WebP picture in `bytes` has. One that does not move
/// has one.
fn frames_of_webp(bytes: &[u8]) -> u64 {
    let mut frames = 0;
    let mut rest = bytes.get(12..).unwrap_or_default();
    while let Some((head, behind)) = rest.split_first_chunk::<8>() {
        let [name @ .., a, b, c, d] = head;
        frames += u64::from(name == b"ANMF");
        let length = u32::from_le_bytes([*a, *b, *c, *d]) as usize;
        // A part of an odd length has one more byte behind it.
        let next = length.saturating_add(length % 2);
        rest = behind.get(next..).unwrap_or_default();
    }
    frames.max(1)
}

#[cfg(test)]
pub(crate) mod testing {
    /// A whole PNG picture of this size, all of it empty.
    ///
    /// Only what says the size is true to the format, which is all that is
    /// looked at before it is drawn.
    pub(crate) fn png(width: u32, height: u32) -> Vec<u8> {
        let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
        png.extend(width.to_be_bytes());
        png.extend(height.to_be_bytes());
        png.extend([8, 6, 0, 0, 0]);
        let sum = crc(&png[12..]);
        png.extend(sum.to_be_bytes());
        // Something to read behind the header, so that it is seen to end.
        png.extend(b"\0\0\0\0IDAT\x35\xaf\x06\x1e\0\0\0\0IEND\xae\x42\x60\x82");
        png
    }

    /// The sum a PNG picture has behind each of its parts.
    fn crc(data: &[u8]) -> u32 {
        !data.iter().fold(u32::MAX, |sum, byte| {
            (0..8).fold(sum ^ u32::from(*byte), |sum, _| {
                (sum >> 1) ^ (0xEDB8_8320 * (sum & 1))
            })
        })
    }

    /// A GIF picture of this size with this many frames.
    pub(crate) fn gif(width: u16, height: u16, frames: usize) -> Vec<u8> {
        let mut gif = b"GIF89a".to_vec();
        gif.extend(width.to_le_bytes());
        gif.extend(height.to_le_bytes());
        // A table of two colors.
        gif.extend([0x80, 0, 0, 0, 0, 0, 255, 255, 255]);
        // Something it says about itself.
        gif.extend(b"\x21\xfe\x02hi\0");
        for _ in 0..frames {
            gif.extend([0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x44, 1, 0]);
        }
        gif.push(0x3B);
        gif
    }
}

#[cfg(test)]
mod tests {
    use crate::mention::Attached;

    use super::testing::{gif, png};
    use super::*;

    fn read(bytes: Vec<u8>) -> Result<Picture, NotShown> {
        let image = Attached::bytes("one", bytes).read().expect("it is one");
        Picture::of(&image)
    }

    #[test]
    fn a_picture_has_the_bytes_of_its_file() {
        let bytes = png(640, 480);
        let picture = read(bytes.clone()).expect("it can be shown");
        assert_eq!(picture.kind(), Kind::Png);
        assert_eq!(picture.bytes(), bytes);
        assert_eq!(picture, picture.clone());
        assert!(!format!("{picture:?}").contains("PNG"));
    }

    #[test]
    fn a_small_file_that_claims_to_be_huge_is_refused() {
        assert!(read(png(8000, 8000)).is_ok());
        assert_eq!(
            read(png(8000, 8001)),
            Err(NotShown::TooManyPoints {
                width: 8000,
                height: 8001,
                frames: 1
            })
        );
    }

    #[test]
    fn every_frame_of_one_that_moves_counts() {
        assert_eq!(frames_of_gif(&gif(9, 9, 3)), 3);
        assert_eq!(frames_of_gif(b"GIF89a"), 0);
        assert!(read(gif(1000, 1000, 64)).is_ok());
        assert_eq!(
            read(gif(1000, 1000, 65)),
            Err(NotShown::TooManyPoints {
                width: 1000,
                height: 1000,
                frames: 65
            })
        );
    }

    #[test]
    fn the_frames_of_a_webp_picture_are_counted() {
        let part = |name: &[u8; 4], data: &[u8]| {
            let length = u32::try_from(data.len()).expect("it is short");
            let mut part = [&name[..], &length.to_le_bytes(), data].concat();
            part.extend(vec![0; data.len() % 2]);
            part
        };
        let head = b"RIFF\0\0\0\0WEBP".to_vec();
        let moves = [head.clone(), part(b"VP8X", &[0; 10]), part(b"ANMF", b"odd")].concat();
        assert_eq!(frames_of_webp(&[moves, part(b"ANMF", b"")].concat()), 2);
        assert_eq!(frames_of_webp(&[head, part(b"VP8 ", b"one")].concat()), 1);
        assert_eq!(frames_of_webp(b"RIFF"), 1);
    }
}
