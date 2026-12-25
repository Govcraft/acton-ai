//! Tool results that carry images.
//!
//! A tool returns a JSON value, and the model reads it as text. For most
//! tools that is all there is to say. A tool that takes a screenshot, renders
//! a chart or reads a scanned page has something text cannot hold, so there
//! is one shape of result the runtime does not hand over as text: a list of
//! content blocks with at least one image in it. The images in such a result
//! reach the model as images.
//!
//! Build one with [`ToolOutput`]:
//!
//! ```rust
//! use acton_ai::prelude::*;
//! use acton_ai::tools::ToolOutput;
//!
//! # fn screenshot() -> Vec<u8> { vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] }
//! let result: serde_json::Value = ToolOutput::text("The page after login:")
//!     .image(Image::from_bytes("image/png", &screenshot()))
//!     .into();
//! ```
//!
//! The shape is the one the Model Context Protocol uses for a tool's
//! content, so an MCP server that returns an image needs nothing more: its
//! result is already in it.
//!
//! # Why a shape and not a type
//!
//! A tool's result is stored as it was returned: in the checkpoint that lets
//! an interrupted turn resume, in the run record, in the audit trail. All of
//! those hold JSON. Keeping the result as JSON and reading the images out of
//! it where the message for the model is built means none of them had to
//! change, and a checkpoint written before a crash resumes with its images.

use crate::messages::{Content, ContentPart, Image, ImageSource, Message};
use serde_json::{json, Value};

/// A tool result made of text and images, in order.
///
/// Convert it into the [`Value`] a tool returns with `.into()` or
/// [`into_value`](Self::into_value).
///
/// The images must be ones a provider can be sent: JPEG, PNG, GIF or WebP
/// when inline. An image of another type is described to the model in words
/// in place of the image, and the rest of the result is delivered.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolOutput {
    parts: Vec<ContentPart>,
}

impl ToolOutput {
    /// An empty result. Add to it with [`text`](Self::text) and
    /// [`image`](Self::image).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A result that starts with text.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::new().and_text(text)
    }

    /// Adds text after what is already there.
    #[must_use]
    pub fn and_text(mut self, text: impl Into<String>) -> Self {
        self.parts.push(ContentPart::Text(text.into()));
        self
    }

    /// Adds an image after what is already there.
    #[must_use]
    pub fn image(mut self, image: Image) -> Self {
        self.parts.push(ContentPart::Image(image));
        self
    }

    /// The JSON value to return from the tool.
    #[must_use]
    pub fn into_value(self) -> Value {
        Value::Array(
            self.parts
                .into_iter()
                .filter_map(|part| match part {
                    ContentPart::Text(text) => Some(json!({ "type": "text", "text": text })),
                    ContentPart::Image(image) => match image.source {
                        ImageSource::Base64 { media_type, data } => Some(json!({
                            "type": "image",
                            "data": &*data,
                            "mimeType": media_type,
                        })),
                        ImageSource::Url(url) => Some(json!({ "type": "image", "url": url })),
                        // A source this version cannot write down is left
                        // out rather than guessed at.
                        _ => None,
                    },
                    _ => None,
                })
                .collect(),
        )
    }
}

impl From<ToolOutput> for Value {
    fn from(output: ToolOutput) -> Self {
        output.into_value()
    }
}

/// The message that carries one tool call's result to the model.
///
/// `result` is the result as it is stored: the tool's JSON value as a
/// string, or the plain text of a refusal or an error. When it is a list of
/// content blocks with an image in it, the message holds the text and the
/// images as parts. Anything else is the text it always was, byte for byte.
pub(crate) fn tool_message(tool_call_id: impl Into<String>, result: &str) -> Message {
    match image_blocks(result) {
        Some(content) => Message::tool(tool_call_id, content),
        None => Message::tool(tool_call_id, result),
    }
}

/// Reads a stored result as content blocks, when that is what it is.
///
/// `None` unless the result is a JSON array in which every element is an
/// object with a string `type`, and at least one is an image block that can
/// be read. The test is deliberately narrow: a tool that returns a list of
/// its own records is not reinterpreted because one of them has a field
/// called `type`.
fn image_blocks(result: &str) -> Option<Content> {
    // Cheap rejections first: almost every result is not a block list, and
    // a large one should not be parsed to find that out.
    if !result.trim_start().starts_with('[') || !result.contains("\"image\"") {
        return None;
    }
    let Value::Array(blocks) = serde_json::from_str::<Value>(result).ok()? else {
        return None;
    };
    if !blocks
        .iter()
        .all(|block| block.get("type").is_some_and(Value::is_string))
    {
        return None;
    }

    let mut content = Content::new();
    let mut images = 0_usize;
    for block in &blocks {
        match block["type"].as_str() {
            Some("text") => {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    push_text(&mut content, text);
                }
            }
            Some("image") => match image_of(block) {
                Some(Ok(image)) => {
                    content.push_image(image);
                    images += 1;
                }
                // An image no provider accepts would fail the whole request.
                // The model is told what was there instead.
                Some(Err(reason)) => {
                    push_text(&mut content, &format!("[an image was left out: {reason}]"));
                }
                None => return None,
            },
            // Audio, embedded resources and whatever comes later: the model
            // gets the block as the JSON it would have had before.
            _ => push_text(&mut content, &block.to_string()),
        }
    }
    (images > 0).then_some(content)
}

/// Adds a piece of text on its own line.
fn push_text(content: &mut Content, text: &str) {
    if text.is_empty() {
        return;
    }
    let follows_text = matches!(content.parts().last(), Some(ContentPart::Text(_)));
    if follows_text {
        content.push_text("\n");
    }
    content.push_text(text);
}

/// Reads one image block.
///
/// `None` when the block is not an image block in a form this function
/// knows, which means the whole result is not a block list. `Some(Err)` when
/// it is one and the image cannot be sent.
fn image_of(block: &Value) -> Option<Result<Image, String>> {
    let image = if let Some(url) = block.get("url").and_then(Value::as_str) {
        Image::from_url(url)
    } else {
        let data = block.get("data").and_then(Value::as_str)?;
        let media_type = block
            .get("mimeType")
            .or_else(|| block.get("media_type"))
            .and_then(Value::as_str)?;
        Image::from_base64(media_type, data)
    };
    Some(match image.validate() {
        Ok(()) => Ok(image),
        // The reason is the validation's own words without the wrapper a
        // request error adds around them.
        Err(_) => Err(match image.media_type() {
            Some(media_type) if !acton_llm::SUPPORTED_IMAGE_MEDIA_TYPES.contains(&media_type) => {
                format!("its type, {media_type}, cannot be shown to the model")
            }
            _ => "it was empty".to_string(),
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::MessageRole;

    fn png() -> Image {
        Image::from_bytes("image/png", &[0x89, b'P', b'N', b'G'])
    }

    #[test]
    fn an_output_with_an_image_becomes_a_message_with_that_image() {
        let value = ToolOutput::text("the chart")
            .image(png())
            .and_text("drawn from 12 rows")
            .into_value();
        let stored = serde_json::to_string(&value).unwrap();

        let message = tool_message("call-1", &stored);

        assert_eq!(message.role, MessageRole::Tool);
        assert_eq!(message.tool_call_id.as_deref(), Some("call-1"));
        assert_eq!(
            message.content,
            Content::from("the chart")
                .image(png())
                .text("drawn from 12 rows")
        );
    }

    #[test]
    fn an_address_survives_the_trip() {
        let image = Image::from_url("https://example.com/a.png");
        let stored = ToolOutput::new()
            .image(image.clone())
            .into_value()
            .to_string();
        let message = tool_message("c", &stored);
        assert_eq!(message.content.images().collect::<Vec<_>>(), vec![&image]);
    }

    #[test]
    fn the_shape_an_mcp_server_returns_is_read() {
        let stored = r#"[{"type":"text","text":"Screenshot taken"},{"type":"image","data":"iVBORw0KGgo=","mimeType":"image/png"}]"#;
        let message = tool_message("c", stored);
        assert_eq!(message.text(), "Screenshot taken");
        let images: Vec<&Image> = message.content.images().collect();
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].media_type(), Some("image/png"));
    }

    #[test]
    fn text_blocks_keep_their_lines_apart() {
        let stored = r#"[{"type":"text","text":"one"},{"type":"text","text":"two"},{"type":"image","data":"AAAA","mimeType":"image/png"}]"#;
        assert_eq!(tool_message("c", stored).text(), "one\ntwo");
    }

    #[test]
    fn everything_else_is_the_text_it_always_was() {
        for stored in [
            r#""a plain string""#,
            r#"{"type":"image","data":"AAAA","mimeType":"image/png"}"#,
            r#"[1, 2, 3]"#,
            r#"[{"type":"text","text":"only text"}]"#,
            r#"[{"id":1,"kind":"image"},{"id":2}]"#,
            r#"[{"type":"image"},{"type":"row"}]"#,
            r#"[{"type":"image","data":"AAAA","mimeType":"image/png"}, 7]"#,
            "Error: the tool failed with \"image\" in its message [",
            "[not json \"image\"",
        ] {
            let message = tool_message("c", stored);
            assert_eq!(message.content.as_text(), Some(stored), "{stored}");
        }
    }

    #[test]
    fn an_image_no_provider_accepts_is_described_and_the_rest_is_kept() {
        let stored = r#"[{"type":"image","data":"PHN2Zz4=","mimeType":"image/svg+xml"},{"type":"image","data":"AAAA","mimeType":"image/png"}]"#;
        let message = tool_message("c", stored);
        assert_eq!(message.content.images().count(), 1);
        assert!(
            message.text().contains("image/svg+xml"),
            "{}",
            message.text()
        );
        // What is left can be sent.
        acton_llm::validate_images(std::slice::from_ref(&message)).unwrap();
    }

    #[test]
    fn a_result_with_only_unusable_images_stays_text() {
        let stored = r#"[{"type":"image","data":"PHN2Zz4=","mimeType":"image/svg+xml"}]"#;
        assert_eq!(tool_message("c", stored).content.as_text(), Some(stored));
    }

    #[test]
    fn other_block_kinds_reach_the_model_as_their_json() {
        let stored = r#"[{"type":"resource","uri":"file:///a.txt"},{"type":"image","data":"AAAA","mimeType":"image/png"}]"#;
        let message = tool_message("c", stored);
        assert!(message.text().contains("file:///a.txt"));
        assert_eq!(message.content.images().count(), 1);
    }
}
