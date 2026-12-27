//! Going on without the images a model refused.
//!
//! A provider that does not take an image refuses the whole request. The
//! image stays in the history, so every later request would be refused too.
//! A turn that was asked to sends the same request once more with a short
//! text in the place of each image. An answer to that proves what the
//! refusal was about. The history keeps the images: another model may take
//! them.
//!
//! What was refused is known for as long as the conversation is open, and is
//! not saved with the chat on purpose. A chat that is opened again tries once
//! more, for one refused request, and so finds out that its model takes images
//! by now.

use crate::messages::{Content, ContentPart, Image, ImageSource, Message};
use std::collections::BTreeMap;

/// Which images a turn's model was not shown because its provider had
/// refused them.
///
/// Only for a turn that was asked to go on without them, with
/// [`TurnOptions::leave_out_refused_images`]. In the place of each the model
/// read a short text that says one was left out, with its name. The history
/// still holds them all.
///
/// [`TurnOptions::leave_out_refused_images`]: crate::conversation::TurnOptions::leave_out_refused_images
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImagesLeftOut {
    /// The provider that answered without them, as it is configured.
    pub provider: String,
    /// Whether the provider said that its model takes no images at all.
    /// `false` when only these were refused: one may be too large, damaged
    /// or one too many, and others may be taken.
    pub takes_none: bool,
    /// Whether an earlier turn had found this out, so that this one did not
    /// send them. A front end that has said it once may want to say less.
    pub known_before: bool,
    /// Those that came with this turn: in the message it answers, in what
    /// was added while it worked, or from its tools.
    pub images: Vec<Image>,
    /// How many earlier ones the history holds that were left out as well.
    pub earlier: usize,
}

/// What a refusal of a request says about the images in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub enum RequestRefused {
    /// The request itself was not accepted. An image in it may be why.
    AsItIs,
    /// The model takes no images. The provider said so.
    TakesNoImages,
}

/// The images each model has refused, by provider and model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct RefusedImages(BTreeMap<(String, String), Refused>);

#[derive(Debug, Clone, PartialEq, Eq)]
enum Refused {
    All,
    These(Vec<ImageSource>),
}

/// A model of a provider, each by the name it is configured with.
pub(super) type Served = (String, String);

impl RefusedImages {
    pub(super) fn covers(&self, served: &Served, image: &Image) -> bool {
        match self.0.get(served) {
            Some(Refused::All) => true,
            Some(Refused::These(those)) => those.contains(&image.source),
            None => false,
        }
    }

    /// Whether the model takes none, as far as is known.
    pub(super) fn takes_none(&self, served: &Served) -> bool {
        self.0.get(served) == Some(&Refused::All)
    }

    pub(super) fn learn(&mut self, served: Served, takes_none: bool, images: Vec<Image>) {
        let known = self
            .0
            .entry(served)
            .or_insert_with(|| Refused::These(Vec::new()));
        if takes_none {
            *known = Refused::All;
        }
        if let Refused::These(those) = known {
            for image in images {
                if !those.contains(&image.source) {
                    those.push(image.source);
                }
            }
        }
    }
}

/// `messages` with a short text in the place of each image that
/// `is_refused`.
pub(super) fn without(
    mut messages: Vec<Message>,
    is_refused: impl Fn(&Image) -> bool,
) -> Vec<Message> {
    for message in &mut messages {
        if !message.content.images().any(&is_refused) {
            continue;
        }
        let parts = std::mem::take(&mut message.content).into_parts();
        let count = parts.len();
        let mut content = Content::new();
        for (at, part) in parts.into_iter().enumerate() {
            match part {
                ContentPart::Image(image) if is_refused(&image) => {
                    // On a line of its own, whatever stands around it.
                    let before = if content.is_empty() { "" } else { "\n" };
                    let after = if at + 1 < count { "\n" } else { "" };
                    content.push_text(format!("{before}{}{after}", stand_in(&image)));
                }
                other => content.push(other),
            }
        }
        message.content = content;
    }
    messages
}

/// What the model reads where an image was.
fn stand_in(image: &Image) -> String {
    format!(
        "{} (not shown to you: the provider did not accept it)",
        image.placeholder()
    )
}

/// The images in `messages`, in order.
pub(super) fn in_messages(messages: &[Message]) -> impl Iterator<Item = &Image> {
    messages.iter().flat_map(|message| message.content.images())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(data: &[u8]) -> Image {
        Image::from_bytes("image/png", data)
    }

    fn served(model: &str) -> Served {
        ("local".to_string(), model.to_string())
    }

    #[test]
    fn refused_images_are_known_for_the_one_model_that_refused_them() {
        let mut known = RefusedImages::default();
        known.learn(served("a"), false, vec![image(b"one")]);

        assert!(known.covers(&served("a"), &image(b"one")));
        assert!(known.covers(&served("a"), &image(b"one").with_name("other.png")));
        assert!(!known.covers(&served("a"), &image(b"two")));
        assert!(!known.covers(&served("b"), &image(b"one")));

        known.learn(served("a"), true, Vec::new());
        assert!(known.covers(&served("a"), &image(b"two")));
        known.learn(served("a"), false, vec![image(b"one")]);
        assert!(known.takes_none(&served("a")), "it stays known");
    }

    #[test]
    fn a_text_that_names_the_image_stands_in_its_place() {
        let kept = image(b"kept");
        let content = Content::from("before")
            .image(image(b"one").with_name("docs/shot.png"))
            .text("after")
            .image(kept.clone());
        let sent = without(vec![Message::user(content)], |image| *image != kept);
        assert_eq!(sent[0].content.images().count(), 1);
        assert_eq!(
            sent[0].text(),
            "before\n[image: docs/shot.png, image/png, 1 KB] (not shown to you: the provider \
             did not accept it)\nafter"
        );
    }
}
