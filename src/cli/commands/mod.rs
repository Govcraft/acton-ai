//! CLI command implementations.

pub mod audit;
pub mod chat;
pub mod config;
pub mod eval;
pub mod heartbeat;
pub mod init;
pub mod introspect;
pub mod login;
pub mod memory;
pub mod run_job;
pub mod sampling;
pub mod serve;
pub mod session;
pub mod settings;

use crate::mention::{Attached, WhyLeftOut, MAX_PICTURE_BYTES};

/// Builds the user's message from its text and the files given with
/// `--image`.
///
/// The images come first, in the order given, and the text after them:
/// models read a question about a picture best when the picture precedes it.
/// With no images the result is the text alone, exactly as before the flag
/// existed.
///
/// # Errors
///
/// Returns a configuration error naming the file that could not be read or
/// is not a JPEG, PNG, GIF or WebP image.
fn message_with_images(
    text: &str,
    images: &[std::path::PathBuf],
) -> Result<crate::messages::Content, crate::cli::error::CliError> {
    let mut content = attached(images)?;
    content.push_text(text);
    Ok(content)
}

/// Reads the images a message is sent with, before its text is known.
///
/// # Errors
///
/// Returns a configuration error naming the file that could not be read or
/// is not a JPEG, PNG, GIF or WebP image.
fn attached(
    images: &[std::path::PathBuf],
) -> Result<crate::messages::Content, crate::cli::error::CliError> {
    let mut content = crate::messages::Content::new();
    for path in images {
        let picture = Attached::file(path);
        let image = picture.read().map_err(|why| {
            let shown = picture.shown();
            crate::cli::error::CliError::request(match why {
                WhyLeftOut::Unreadable { reason } => {
                    format!("--image: cannot read '{shown}': {reason}")
                }
                WhyLeftOut::TooLarge { bytes } => format!(
                    "--image: '{shown}' is {} MB large; at most {} MB can be sent",
                    bytes.div_ceil(1 << 20),
                    MAX_PICTURE_BYTES >> 20
                ),
                _ => format!("--image: '{shown}' is not a JPEG, PNG, GIF or WebP image"),
            })
        })?;
        content.push_image(image);
    }
    Ok(content)
}

/// Use the same object and reserved-field checks for both commands and TOML.
fn parse_extra_body(raw: &str) -> Result<crate::llm::ExtraBody, serde_json::Error> {
    serde_json::from_str(raw)
}

#[cfg(test)]
mod tests {
    use super::message_with_images;
    use crate::messages::ContentPart;

    /// The smallest file the PNG signature check accepts.
    const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

    #[test]
    fn no_images_is_the_text_alone() {
        let content = message_with_images("hello", &[]).unwrap();
        assert_eq!(content.as_text(), Some("hello"));
    }

    #[test]
    fn images_come_first_in_the_order_given() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("a.png");
        let second = dir.path().join("b.bin");
        std::fs::write(&first, PNG_SIGNATURE).unwrap();
        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&[0; 8]);
        std::fs::write(&second, &gif).unwrap();

        let content = message_with_images("what changed?", &[first, second]).unwrap();
        let kinds: Vec<Option<&str>> = content
            .parts()
            .iter()
            .map(|part| match part {
                ContentPart::Image(image) => image.media_type(),
                _ => None,
            })
            .collect();
        assert_eq!(kinds, vec![Some("image/png"), Some("image/gif"), None]);
        assert_eq!(content.to_text(), "what changed?");
    }

    #[test]
    fn a_file_that_is_not_an_image_or_is_missing_is_named() {
        let dir = tempfile::tempdir().unwrap();
        let text = dir.path().join("notes.txt");
        std::fs::write(&text, "not an image").unwrap();
        let error = message_with_images("x", &[text]).unwrap_err().to_string();
        assert!(error.contains("--image"), "{error}");
        assert!(error.contains("notes.txt"), "{error}");

        let missing = dir.path().join("gone.png");
        let error = message_with_images("x", &[missing])
            .unwrap_err()
            .to_string();
        assert!(error.contains("gone.png"), "{error}");
    }
}
