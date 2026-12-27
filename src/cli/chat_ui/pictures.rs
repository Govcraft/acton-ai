//! The pictures of a message, copied ones and those it names with `@`: they
//! go along with it, and the person is told of any that did not or that the
//! model was not shown.

use acton_reactive::prelude::*;
use std::time::Duration;

use super::text::Line;
use crate::mention::{Attached, LeftOut, MessagePrepared, PrepareMessage, WhyLeftOut};
use crate::messages::Image;
use crate::prompt::ImagesLeftOut;
use crate::session::row::Question;

/// How long reading the pictures may take. Past it the message goes out as
/// text, so a disk that does not answer does not hold the chat.
const READING: Duration = Duration::from_secs(10);

/// `text` as it is sent, with what to say about it.
pub(super) async fn prepared(
    files: Option<&ActorHandle>,
    text: &str,
    copied: &[Image],
) -> (Question, Vec<Line>) {
    let as_it_is = Question::new(text).with_images(copied.to_vec());
    // Most messages name nothing, and nobody is asked about those.
    let Some(files) = files.filter(|_| text.contains('@')) else {
        return (as_it_is, Vec::new());
    };
    let copied = copied.iter().cloned().map(Attached::Image);
    let question = copied.fold(PrepareMessage::new(text), PrepareMessage::attach);
    match files.ask_with_timeout(question, READING).await {
        Ok(MessagePrepared {
            content, left_out, ..
        }) => (
            Question::from(&content),
            left_out.iter().map(not_sent).collect(),
        ),
        Err(error) => {
            let said = format!("  Any pictures it names were not sent: {error}");
            (as_it_is, vec![Line::dim(said)])
        }
    }
}

/// Why a picture the person named stays behind.
fn not_sent(picture: &LeftOut) -> Line {
    let shown = &picture.shown;
    let why = match &picture.why {
        WhyLeftOut::OutOfReach => "it is outside what the chat's tools may read".to_string(),
        WhyLeftOut::NotAPicture => "it is not a JPEG, PNG, GIF or WebP picture".to_string(),
        WhyLeftOut::TooLarge { bytes } => format!("it is {} MB large", bytes.div_ceil(1 << 20)),
        WhyLeftOut::Unreadable { reason } => format!("it could not be read, {reason}"),
    };
    Line::dim(format!("  {shown} was not sent: {why}."))
}

/// What to say of an answer the model gave without pictures its provider
/// refuses. Nothing about earlier ones the person has been told of.
pub(super) fn answered_without(left_out: &ImagesLeftOut) -> Option<Line> {
    if left_out.images.is_empty() && left_out.known_before {
        return None;
    }
    let mut names: Vec<String> = Vec::new();
    let mut unnamed = 0;
    for image in &left_out.images {
        match &image.name {
            Some(name) => names.push(name.clone()),
            None => unnamed += 1,
        }
    }
    let counted = |count: usize, whence: &str| match count {
        0 => None,
        1 => Some(format!("one {whence}")),
        _ => Some(format!("{count} {whence}")),
    };
    names.extend(counted(unnamed, "from a tool"));
    if !left_out.known_before {
        names.extend(counted(left_out.earlier, "from earlier"));
    }
    let why = if left_out.takes_none {
        "This model takes no pictures, so it answered without them"
    } else {
        "The provider refused the message with these pictures, so the model answered without them"
    };
    Some(Line::dim(format!("  {why}: {}.", names.join(", "))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;
    use crate::cli::chat_ui::clipboard::tests::copied;
    use crate::mention::{ProjectFiles, ProjectFilesConfig};

    const PNG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

    fn picture(name: Option<&str>) -> Image {
        let image = Image::from_bytes("image/png", &PNG);
        match name {
            Some(name) => image.with_name(name),
            None => image,
        }
    }

    #[tokio::test]
    async fn a_picture_goes_along_and_one_that_is_none_is_named() {
        let folder = tempfile::tempdir().expect("a folder");
        std::fs::write(folder.path().join("shot.png"), PNG).expect("written");
        std::fs::write(folder.path().join("fake.png"), "text").expect("written");
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let config = ProjectFilesConfig::new(folder.path());
        let files = ProjectFiles::start(&mut runtime, config).await;

        let text = "compare @shot.png with @fake.png";
        let copied = [copied("copied picture").image];
        let (asked, said) = prepared(Some(&files), text, &copied).await;
        assert_eq!(&*asked.text, text);
        let names: Vec<_> = asked
            .images
            .iter()
            .map(|image| image.name.clone())
            .collect();
        let expected = ["copied picture", "shot.png"].map(|name| Some(name.to_string()));
        assert_eq!(names, expected);
        assert_eq!(asked.attached(), copied);
        let said: Vec<String> = said.iter().map(Line::text).collect();
        assert_eq!(
            said,
            ["  fake.png was not sent: it is not a JPEG, PNG, GIF or WebP picture."]
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[test]
    fn pictures_the_model_was_not_shown_are_named_once() {
        let mut left_out = ImagesLeftOut {
            provider: "local".to_string(),
            takes_none: true,
            known_before: false,
            images: vec![picture(Some("shot.png")), picture(None)],
            earlier: 2,
        };
        let said = |left_out: &ImagesLeftOut| answered_without(left_out).map(|line| line.text());
        assert_eq!(
            said(&left_out).as_deref(),
            Some(
                "  This model takes no pictures, so it answered without them: shot.png, one from \
                 a tool, 2 from earlier."
            )
        );

        left_out.known_before = true;
        left_out.images.clear();
        assert_eq!(said(&left_out), None, "it was said before");
    }
}
