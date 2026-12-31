//! The picture on the clipboard, for Ctrl+V and `/paste`.
//!
//! The clipboard is read when the person asks for it and never otherwise.
//! No tool can ask for it. Whatever is on it that is no picture, such as a
//! password, is not read.

use std::time::Duration;

use acton_reactive::prelude::*;

use super::text::{Line, Tone};
use super::tool_view;
use crate::approval::make_safe;
use crate::messages::{Image, ImageSource};

/// How long reading may take. Another program hands the picture over, and it
/// may hang.
const READING: Duration = Duration::from_secs(5);

/// How long a front end waits for the answer, which comes within
/// [`READING`].
pub(super) const ANSWERS: Duration = Duration::from_secs(8);

/// A picture that goes with the next message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Copied {
    pub(super) image: Image,
    /// How wide and how high it is, when that is known.
    pub(super) measures: Option<(u32, u32)>,
}

impl Copied {
    /// What it is, in a few words.
    pub(super) fn line(&self) -> Line {
        let mut about = String::new();
        if let Some((width, height)) = self.measures {
            about = format!(" · {width}×{height}");
        }
        if let Some(bytes) = size_of(&self.image) {
            about = format!("{about} · {}", tool_view::size(bytes));
        }
        Line::dim("  + ")
            .with(Tone::Plain, name_of(&self.image))
            .with(Tone::Dim, about)
    }
}

/// What a picture is called, for the terminal.
pub(super) fn name_of(image: &Image) -> String {
    make_safe(image.name.as_deref().unwrap_or("a picture"))
}

/// How many bytes a picture has, unless it is only linked to.
pub(super) fn size_of(image: &Image) -> Option<u64> {
    let ImageSource::Base64 { data, .. } = &image.source else {
        return None;
    };
    Some((data.trim_end_matches('=').len() as u64) * 3 / 4)
}

/// The kinds of pictures there is a use for, the best first.
#[cfg(all(unix, feature = "pictures"))]
const KINDS: [&str; 7] = [
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "image/bmp",
    "image/tiff",
    "image/x-ms-bmp",
];

/// The best of the kinds that are on a clipboard.
#[cfg(all(unix, feature = "pictures"))]
pub(super) fn best_kind<'a>(
    there: impl Iterator<Item = &'a str>,
) -> Result<&'static str, NoPicture> {
    let there: Vec<&str> = there.collect();
    let best = KINDS.into_iter().find(|kind| there.contains(kind));
    best.ok_or(if there.iter().any(|kind| kind.starts_with("image/")) {
        NoPicture::OtherKind
    } else {
        NoPicture::NoneThere
    })
}

/// Why there is no picture to send along.
#[cfg_attr(not(all(unix, feature = "pictures")), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NoPicture {
    /// There is a clipboard, and no picture on it.
    NoneThere,
    /// There is one, of a kind that no model is sent.
    OtherKind,
    /// This machine has none, or none that this program can read.
    NoClipboard,
    /// The chat runs on another machine than the one the person sits at.
    Elsewhere,
    /// Whoever has the picture did not hand it over.
    TookTooLong,
    TooLarge {
        bytes: u64,
    },
    /// The terminal was asked, and it or the person said no.
    NotHandedOver,
    /// The terminal was asked and doesn't know the question.
    NotAnswered,
    /// The person did not want to wait any longer.
    Stopped,
    /// It could not be made into one that a model is sent.
    Unreadable,
}

impl NoPicture {
    /// The sentence the person reads.
    pub(super) fn said(self) -> String {
        match self {
            Self::NoneThere => {
                let keys = if cfg!(target_os = "macos") {
                    "Cmd+V"
                } else {
                    "Ctrl+Shift+V"
                };
                format!("No picture on the clipboard. {keys} pastes text.")
            }
            Self::OtherKind => "The copied picture is of a kind that can't be sent. PNG, JPEG, \
                                GIF and WebP can."
                .to_string(),
            Self::NoClipboard if cfg!(not(feature = "pictures")) => {
                "This build can't read pictures off the clipboard. Name the picture's file with @."
                    .to_string()
            }
            Self::NoClipboard => "There is no clipboard here that can be read. Name the \
                                  picture's file with @."
                .to_string(),
            Self::Elsewhere => "The chat runs on another machine and can't read your clipboard. \
                                Copy the file there and name it with @."
                .to_string(),
            Self::TookTooLong => "The clipboard did not hand over a picture in time.".to_string(),
            Self::NotHandedOver => "Your terminal did not hand over the picture.".to_string(),
            Self::NotAnswered => "This terminal can't hand over a picture. Name the picture's \
                                  file with @."
                .to_string(),
            Self::Stopped => "The clipboard is not read any more.".to_string(),
            Self::TooLarge { bytes } => format!(
                "The copied picture is too large to send: {}.",
                tool_view::size(bytes)
            ),
            Self::Unreadable => "The copied picture could not be read.".to_string(),
        }
    }
}

/// The picture whose file the terminal handed over.
#[cfg(all(unix, feature = "pictures"))]
pub(super) fn handed_over(data: &[u8]) -> Result<Copied, NoPicture> {
    use crate::mention::{copied, measures, NotCopied};

    let image = copied(data).map_err(|why| match why {
        NotCopied::TooLarge { bytes } => NoPicture::TooLarge { bytes },
        _ => NoPicture::Unreadable,
    })?;
    let measures = measures(&image);
    Ok(Copied { image, measures })
}

/// Reads the picture on the clipboard. Answered with [`CopiedRead`].
#[acton_message]
pub(super) struct ReadCopied;

impl Request for ReadCopied {
    type Response = CopiedRead;
}

/// What was on the clipboard.
#[acton_message]
pub(super) struct CopiedRead(pub(super) Result<Copied, NoPicture>);

type Read = fn() -> Result<Copied, NoPicture>;

/// Reads the clipboard, once at a time.
#[acton_actor]
pub(super) struct Clipboard {
    /// How. It waits for another program, so it has a thread of its own.
    read: Option<Read>,
}

impl Clipboard {
    /// One for the system's clipboard.
    pub(super) async fn start(runtime: &mut ActorRuntime) -> ActorHandle {
        Self::reading(runtime, of_the_system).await
    }

    pub(super) async fn reading(runtime: &mut ActorRuntime, read: Read) -> ActorHandle {
        let mut clipboard = runtime.new_actor::<Self>();
        clipboard.model.read = Some(read);
        clipboard.mutate_on::<ReadCopied>(|actor, ctx| {
            let read = actor.model.read;
            let asker = ctx.reply_envelope();
            Reply::pending(async move {
                let Some(read) = read else { return };
                let read = tokio::task::spawn_blocking(read);
                let found = match tokio::time::timeout(READING, read).await {
                    Ok(Ok(found)) => found,
                    Ok(Err(error)) => {
                        tracing::warn!(%error, "reading the clipboard broke off");
                        Err(NoPicture::Unreadable)
                    }
                    Err(_) => Err(NoPicture::TookTooLong),
                };
                asker.send(CopiedRead(found)).await;
            })
        });
        clipboard.start().await
    }
}

/// Whether the clipboard of this machine is not the person's: they came over
/// SSH, and it could hold somebody else's picture. With X11 forwarded, the
/// one that is reached is theirs.
fn is_elsewhere(variable: impl Fn(&str) -> Option<String>) -> bool {
    let set = |name: &str| variable(name).filter(|value| !value.is_empty());
    if set("SSH_CONNECTION").or_else(|| set("SSH_TTY")).is_none() {
        return false;
    }
    let forwarded = set("DISPLAY").is_some_and(|display| {
        let host = display.split_once(':').map_or("", |(host, _)| host);
        !matches!(host, "" | "unix")
    });
    // Wayland is asked before X11, and does not come over SSH.
    !forwarded || set("WAYLAND_DISPLAY").is_some()
}

fn of_the_system() -> Result<Copied, NoPicture> {
    if is_elsewhere(|name| std::env::var(name).ok()) {
        Err(NoPicture::Elsewhere)
    } else {
        of_this_machine()
    }
}

#[cfg(all(target_os = "linux", feature = "pictures"))]
fn of_this_machine() -> Result<Copied, NoPicture> {
    handed_over(&super::linux_clipboard::picture()?)
}

#[cfg(all(not(target_os = "linux"), feature = "pictures"))]
fn of_this_machine() -> Result<Copied, NoPicture> {
    use crate::mention::{copied_pixels, NotCopied};
    use arboard::Error;

    let pixels = arboard::Clipboard::new()
        .and_then(|mut clipboard| clipboard.get_image())
        .map_err(|error| {
            tracing::debug!(%error, "the clipboard has no picture");
            match error {
                Error::ContentNotAvailable => NoPicture::NoneThere,
                Error::ConversionFailure => NoPicture::Unreadable,
                _ => NoPicture::NoClipboard,
            }
        })?;
    let sides = (u32::try_from(pixels.width), u32::try_from(pixels.height));
    let (Ok(width), Ok(height)) = sides else {
        return Err(NoPicture::Unreadable);
    };
    let image =
        copied_pixels(width, height, pixels.bytes.into_owned()).map_err(|why| match why {
            NotCopied::TooLarge { bytes } => NoPicture::TooLarge { bytes },
            _ => NoPicture::Unreadable,
        })?;
    Ok(Copied {
        image,
        measures: Some((width, height)),
    })
}

#[cfg(not(feature = "pictures"))]
fn of_this_machine() -> Result<Copied, NoPicture> {
    Err(NoPicture::NoClipboard)
}

#[cfg(test)]
pub(super) mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::actor_host::ActorHost;

    /// A picture of 300 bytes.
    pub(in crate::cli::chat_ui) fn copied(name: &str) -> Copied {
        let mut data = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        data.extend(name.bytes());
        data.resize(300, 0);
        Copied {
            image: Image::from_bytes("image/png", &data).with_name(name),
            measures: Some((20, 10)),
        }
    }

    #[test]
    fn a_picture_is_named_with_its_size() {
        let mut picture = copied("copied picture");
        assert_eq!(picture.line().text(), "  + copied picture · 20×10 · 300 B");
        picture.measures = None;
        assert_eq!(picture.line().text(), "  + copied picture · 300 B");
    }

    #[cfg(all(unix, feature = "pictures"))]
    #[test]
    fn the_best_kind_is_taken_and_one_of_no_use_is_said() {
        let best = |there: &[&str]| best_kind(there.iter().copied());
        assert_eq!(best(&["text/html", "image/jpeg"]), Ok("image/jpeg"));
        let several = ["image/webp", "image/jpeg", "image/png"];
        assert_eq!(best(&several), Ok("image/png"));
        assert_eq!(best(&["image/svg+xml"]), Err(NoPicture::OtherKind));
        assert_eq!(best(&["text/plain"]), Err(NoPicture::NoneThere));
        assert_eq!(best(&[]), Err(NoPicture::NoneThere));
    }

    #[test]
    fn over_ssh_only_a_clipboard_that_was_forwarded_is_read() {
        let elsewhere = |set: &[(&str, &str)]| {
            is_elsewhere(|name| {
                let found = set.iter().find(|(known, _)| *known == name);
                found.map(|(_, value)| (*value).to_string())
            })
        };
        let ssh = ("SSH_CONNECTION", "10.0.0.2 50000 10.0.0.1 22");
        assert!(!elsewhere(&[]));
        assert!(!elsewhere(&[("DISPLAY", ":0")]));
        assert!(elsewhere(&[ssh]));
        assert!(elsewhere(&[("SSH_TTY", "/dev/pts/1")]));
        // The screen of the machine they came to.
        assert!(elsewhere(&[ssh, ("DISPLAY", ":0")]));
        assert!(elsewhere(&[ssh, ("DISPLAY", "unix:0")]));
        let forwarded = ("DISPLAY", "localhost:10.0");
        assert!(!elsewhere(&[ssh, forwarded]));
        let wayland = ("WAYLAND_DISPLAY", "wayland-0");
        assert!(elsewhere(&[ssh, forwarded, wayland]));
    }

    #[tokio::test]
    async fn one_that_breaks_off_is_said_and_the_next_is_read() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let clipboard = Clipboard::reading(&mut runtime, || {
            static ASKED: AtomicBool = AtomicBool::new(false);
            if !ASKED.swap(true, Ordering::SeqCst) {
                // Without a backtrace, which can take a slow machine longer
                // than a clipboard gets.
                std::panic::resume_unwind(Box::new("the first breaks off"));
            }
            Ok(copied("copied picture"))
        });
        let clipboard = clipboard.await;
        let CopiedRead(first) = clipboard.ask(ReadCopied).await.expect("an answer");
        assert_eq!(first, Err(NoPicture::Unreadable));
        let CopiedRead(second) = clipboard.ask(ReadCopied).await.expect("an answer");
        assert_eq!(second, Ok(copied("copied picture")));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }
}
