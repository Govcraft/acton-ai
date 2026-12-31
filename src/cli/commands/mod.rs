//! CLI command implementations.

pub mod agent;
pub mod audit;
pub mod chat;
pub mod config;
pub mod eval;
pub mod heartbeat;
pub mod init;
pub mod introspect;
mod job;
pub mod login;
pub mod memory;
pub mod project;
pub mod run_job;
pub mod sampling;
pub mod serve;
pub mod session;
pub mod settings;
pub mod task;

use crate::mention::{Attached, WhyLeftOut, MAX_PICTURE_BYTES};
use crate::messages::Image;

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
    let mut content = crate::messages::Content::new();
    for image in attached(images)? {
        content.push_image(image);
    }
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
) -> Result<Vec<crate::messages::Image>, crate::cli::error::CliError> {
    let read = images.iter().map(|path| {
        picture_at(path).map_err(|why| {
            let shown = Attached::file(path).shown();
            crate::cli::error::CliError::request(match why {
                WhyLeftOut::Unreadable { reason } => {
                    format!("--image: cannot read '{shown}': {reason}")
                }
                WhyLeftOut::TooLarge { .. } => format!(
                    "--image: '{shown}' is larger than the {} MB that can be sent",
                    MAX_PICTURE_BYTES >> 20
                ),
                _ => format!("--image: '{shown}' is not a JPEG, PNG, GIF or WebP image"),
            })
        })
    });
    read.collect()
}

/// Reads the picture at `path`, which may be a pipe, as in
/// `--image <(command)`.
///
/// The library takes no pipes, because reading one can wait for ever and an
/// actor's task must not. Here nothing else runs yet, and whoever typed the
/// command waits for it.
fn picture_at(path: &std::path::Path) -> Result<Image, WhyLeftOut> {
    use std::io::Read as _;

    let kind = std::fs::metadata(path).map(|found| found.file_type());
    if !kind.is_ok_and(|kind| !kind.is_file() && !kind.is_dir()) {
        return Attached::file(path).read();
    }
    let mut data = Vec::new();
    std::fs::File::open(path)
        // One byte more than is taken, so that too much is seen to be.
        .and_then(|pipe| pipe.take(MAX_PICTURE_BYTES + 1).read_to_end(&mut data))
        .map_err(|error| WhyLeftOut::Unreadable {
            reason: error.to_string(),
        })?;
    Attached::bytes("a piped picture", data).read()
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

    #[cfg(unix)]
    #[test]
    fn a_picture_can_come_through_a_pipe() {
        use std::io::Write as _;
        use std::os::fd::AsRawFd as _;

        let piped = |data: Vec<u8>| {
            let (reader, mut writer) = std::io::pipe().unwrap();
            // As a shell names the pipe of `<(command)`.
            let path = format!("/dev/fd/{}", reader.as_raw_fd());
            let writing = std::thread::spawn(move || {
                // It breaks off when the reader has had enough.
                let _ = writer.write_all(&data);
            });
            let content = message_with_images("x", &[path.into()]);
            drop(reader);
            writing.join().unwrap();
            content
        };

        let content = piped(PNG_SIGNATURE.to_vec()).unwrap();
        let image = content.images().next().expect("a picture");
        assert_eq!(image.media_type(), Some("image/png"));

        let too_much = vec![0; usize::try_from(super::MAX_PICTURE_BYTES).unwrap() + 2];
        let error = piped(too_much).unwrap_err().to_string();
        assert!(error.contains("larger than the 20 MB"), "{error}");
    }
}
