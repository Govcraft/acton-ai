//! A picture that was copied out of another app and is no file.
//!
//! A model is sent a JPEG, PNG, GIF or WebP picture. Some systems put a
//! copied picture on the clipboard as BMP or TIFF, or hand out its points.
//! Such a one is written as PNG here. The bytes stay in memory: they are part
//! of what the person is writing, and then of their message.
//!
//! All of this takes a while for a large picture, so none of it is for a
//! place where something waits.

use super::pictures::{Attached, WhyLeftOut, COPIED};
use crate::messages::{Image, ImageSource};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use image::codecs::png::PngEncoder;
use image::metadata::Orientation;
use image::{
    DynamicImage, ImageDecoder as _, ImageEncoder as _, ImageFormat, ImageReader, ImageResult,
    Limits, RgbaImage,
};
use std::io::Cursor;

/// The most a small version of a picture measures on either side, in
/// pixels.
const SMALL: u32 = 192;

/// Why a copied picture can't go with a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotCopied {
    /// It is of a kind that no model is sent and that is not written anew.
    Kind,
    /// It is of a kind that could go, and is damaged or too large to open.
    Unreadable,
    /// It is larger than [`MAX_PICTURE_BYTES`](super::MAX_PICTURE_BYTES).
    TooLarge {
        /// Its size, as it would be sent.
        bytes: u64,
    },
}

/// The copied picture in `data` as it is sent. The bytes say themselves of
/// what kind it is.
///
/// # Errors
///
/// Says why the picture can't go with a message.
pub fn copied(data: &[u8]) -> Result<Image, NotCopied> {
    match image::guess_format(data) {
        Ok(format @ (ImageFormat::Bmp | ImageFormat::Tiff)) => {
            let written = Drawn::of(data, format).and_then(|drawn| drawn.written());
            checked(written.map_err(|error| {
                tracing::warn!(%error, "a copied picture could not be written as PNG");
                NotCopied::Unreadable
            })?)
        }
        _ => checked(data.to_vec()),
    }
}

/// The same, for a clipboard that hands out the points of a picture: four
/// bytes for each, red, green, blue and how solid it is, row by row.
///
/// # Errors
///
/// Says why the picture can't go with a message.
pub fn copied_pixels(width: u32, height: u32, rgba: Vec<u8>) -> Result<Image, NotCopied> {
    let pixels = RgbaImage::from_raw(width, height, rgba).filter(|_| width > 0 && height > 0);
    let drawn = Drawn {
        pixels: pixels.ok_or(NotCopied::Unreadable)?.into(),
        colors: None,
    };
    checked(drawn.written().map_err(|_| NotCopied::Unreadable)?)
}

/// How wide and how high `picture` is, in pixels. Only its first bytes are
/// looked at. `None` when they don't say, and for a picture that is only
/// linked to.
#[must_use]
pub fn measures(picture: &Image) -> Option<(u32, u32)> {
    let reader = ImageReader::new(Cursor::new(bytes_of(picture)?));
    reader.with_guessed_format().ok()?.into_dimensions().ok()
}

fn bytes_of(picture: &Image) -> Option<Vec<u8>> {
    let ImageSource::Base64 { data, .. } = &picture.source else {
        return None;
    };
    STANDARD.decode(data.as_bytes()).ok()
}

/// `data` with the checks a picture from a file gets.
fn checked(data: Vec<u8>) -> Result<Image, NotCopied> {
    let read = Attached::bytes(COPIED, data).read();
    read.map_err(|why| match why {
        WhyLeftOut::TooLarge { bytes } => NotCopied::TooLarge { bytes },
        WhyLeftOut::NotAPicture => NotCopied::Kind,
        _ => NotCopied::Unreadable,
    })
}

/// A small version of `picture` to show, as PNG. `None` for one that can't
/// be drawn here. A model may still make sense of it.
#[must_use]
pub fn small(picture: &Image) -> Option<Vec<u8>> {
    let data = bytes_of(picture)?;
    let format = image::guess_format(&data).ok()?;
    Drawn::of(&data, format).ok()?.small().written().ok()
}

/// What a picture looks like.
struct Drawn {
    pixels: DynamicImage,
    /// What its colors mean, where it says so.
    colors: Option<Vec<u8>>,
}

impl Drawn {
    /// Reads the first picture in `data`, the right way up. A picture that
    /// claims to be huge is refused before there is any room made for it.
    fn of(data: &[u8], format: ImageFormat) -> ImageResult<Self> {
        let mut limits = Limits::default();
        let reader = ImageReader::with_format(Cursor::new(data), format);
        let mut decoder = reader.into_decoder()?;
        limits.reserve(decoder.total_bytes())?;
        decoder.set_limits(limits)?;
        let turned = decoder.orientation().unwrap_or(Orientation::NoTransforms);
        let colors = decoder.icc_profile().ok().flatten();
        let mut pixels = DynamicImage::from_decoder(decoder)?;
        pixels.apply_orientation(turned);
        Ok(Self { pixels, colors })
    }

    /// The picture as PNG, with everything that can be seen in it.
    fn written(&self) -> ImageResult<Vec<u8>> {
        let mut written = Vec::new();
        let mut encoder = PngEncoder::new(&mut written);
        if let Some(colors) = &self.colors {
            // A PNG always has room for them.
            drop(encoder.set_icc_profile(colors.clone()));
        }
        match &self.pixels {
            // PNG has no fractions.
            fine @ (DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_)) => {
                DynamicImage::from(fine.to_rgba16()).write_with_encoder(encoder)
            }
            pixels => pixels.write_with_encoder(encoder),
        }?;
        Ok(written)
    }

    /// A small version of it. One that is small already stays as large as it
    /// is.
    fn small(self) -> Self {
        let Self { pixels, colors } = self;
        let pixels = if pixels.width().max(pixels.height()) > SMALL {
            pixels.thumbnail(SMALL, SMALL)
        } else {
            pixels
        };
        Self { pixels, colors }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mention::MAX_PICTURE_BYTES;
    use image::{Rgb, RgbImage};

    /// A picture of this size, red on its left half and blue on the other.
    fn picture(width: u32, height: u32) -> DynamicImage {
        let half = width / 2;
        DynamicImage::from(RgbImage::from_fn(width, height, |x, _| {
            Rgb(if x < half { [255, 0, 0] } else { [0, 0, 255] })
        }))
    }

    fn written(pixels: &DynamicImage, format: ImageFormat) -> Vec<u8> {
        let mut data = Cursor::new(Vec::new());
        pixels.write_to(&mut data, format).expect("it is written");
        data.into_inner()
    }

    fn named(kind: &str, data: &[u8]) -> Image {
        Image::from_bytes(kind, data).with_name(COPIED)
    }

    /// The small version of `picture`, as it is drawn.
    fn shown(picture: &Image) -> DynamicImage {
        let small = small(picture).expect("it can be drawn");
        image::load_from_memory_with_format(&small, ImageFormat::Png).expect("it is a PNG")
    }

    #[test]
    fn a_picture_a_model_takes_goes_as_it_is() {
        for (format, kind) in [
            (ImageFormat::Png, "image/png"),
            (ImageFormat::Jpeg, "image/jpeg"),
            (ImageFormat::Gif, "image/gif"),
            (ImageFormat::WebP, "image/webp"),
        ] {
            let data = written(&picture(40, 20), format);
            let picture = copied(&data).expect("it can go");
            assert_eq!(picture, named(kind, &data));
            let shown = shown(&picture);
            assert_eq!((shown.width(), shown.height()), (40, 20));
            assert_eq!(measures(&picture), Some((40, 20)));
        }
    }

    #[test]
    fn a_bmp_and_a_tiff_become_a_png_of_the_same_picture() {
        let pixels = picture(40, 20);
        for format in [ImageFormat::Bmp, ImageFormat::Tiff] {
            let picture = copied(&written(&pixels, format)).expect("it can go");
            assert_eq!(picture.media_type(), Some("image/png"));
            assert_eq!(picture.name.as_deref(), Some(COPIED));
            assert_eq!(shown(&picture).to_rgb8(), pixels.to_rgb8());
        }
    }

    #[test]
    fn the_points_of_a_picture_become_a_png() {
        let pixels = picture(40, 20).to_rgba8();
        let picture = copied_pixels(40, 20, pixels.to_vec()).expect("it can go");
        assert_eq!(picture.media_type(), Some("image/png"));
        assert_eq!(picture.name.as_deref(), Some(COPIED));
        assert_eq!(measures(&picture), Some((40, 20)));
        assert_eq!(shown(&picture).to_rgba8(), pixels);
        for (width, rgba) in [(0, vec![]), (40, vec![0; 10])] {
            let refused = copied_pixels(width, 20, rgba);
            assert_eq!(refused, Err(NotCopied::Unreadable));
        }
    }

    #[test]
    fn a_tiff_in_fractions_can_be_written_too() {
        let fine = DynamicImage::from(picture(4, 2).to_rgb32f());
        let read = copied(&written(&fine, ImageFormat::Tiff)).expect("it can go");
        assert_eq!(shown(&read).to_rgb8(), picture(4, 2).to_rgb8());
    }

    #[test]
    fn a_large_picture_is_shown_small_and_sent_whole() {
        let data = written(&picture(1000, 400), ImageFormat::Png);
        let picture = copied(&data).expect("it can go");
        assert_eq!(shown(&picture).width(), SMALL);
        assert!(shown(&picture).height() < SMALL);
        assert_eq!(picture, named("image/png", &data));
    }

    #[test]
    fn a_picture_that_cannot_be_drawn_here_still_goes() {
        let picture = copied(b"\x89PNG\r\n\x1a\nand no more").expect("it can go");
        assert_eq!(measures(&picture), None);
        assert_eq!(small(&picture), None);
        assert_eq!(small(&Image::from_url("https://example.com/a.png")), None);
    }

    #[test]
    fn another_kind_is_refused_and_so_is_a_damaged_one() {
        let svg = b"<svg xmlns=\"http://www.w3.org/2000/svg\"/>";
        assert_eq!(copied(svg), Err(NotCopied::Kind));
        let icon = b"\0\0\x01\0\x01\0 and the rest of it";
        assert_eq!(copied(icon), Err(NotCopied::Kind));
        let tiff = written(&picture(40, 20), ImageFormat::Tiff);
        assert_eq!(copied(&tiff[..20]), Err(NotCopied::Unreadable));
    }

    #[test]
    fn a_picture_that_claims_to_be_huge_is_not_opened() {
        let mut huge = written(&picture(40, 20), ImageFormat::Bmp);
        // The width and the height in the header.
        huge[18..22].copy_from_slice(&40_000_i32.to_le_bytes());
        huge[22..26].copy_from_slice(&40_000_i32.to_le_bytes());
        assert_eq!(copied(&huge), Err(NotCopied::Unreadable));
    }

    #[test]
    fn the_size_counts_as_it_is_sent() {
        let most = usize::try_from(MAX_PICTURE_BYTES).expect("it fits");
        // Three bytes for each point, which a PNG needs next to nothing for.
        let large = written(&picture(3000, 2500), ImageFormat::Bmp);
        assert!(large.len() > most);
        assert!(copied(&large).is_ok());

        let mut large = written(&picture(4, 2), ImageFormat::Png);
        large.resize(most + 1, 0);
        let bytes = MAX_PICTURE_BYTES + 1;
        assert_eq!(copied(&large), Err(NotCopied::TooLarge { bytes }));
    }
}
