//! What a message says: text, images, or both in order.

use crate::LLMError;
use base64::Engine as _;
use serde::de::{self, SeqAccess, Visitor};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::borrow::Cow;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

/// The media types every supported provider accepts for an image.
pub const SUPPORTED_IMAGE_MEDIA_TYPES: [&str; 4] =
    ["image/jpeg", "image/png", "image/gif", "image/webp"];

/// What one image is counted as when estimating the size of a request.
///
/// A real count needs the image's dimensions and the model. This is the cost
/// of a large image on most Claude models, which resize to about 1,560
/// tokens; the highest-resolution models can spend up to three times that.
pub const DEFAULT_IMAGE_TOKENS: usize = 1600;

// =============================================================================
// Content
// =============================================================================

/// The content of a [`Message`](crate::Message): text and images in the order
/// the model should read them.
///
/// Most content is plain text, and a string converts straight into it:
///
/// ```
/// use acton_llm::{Content, Message};
///
/// let message = Message::user("What is a circuit breaker?");
/// assert_eq!(message.content, "What is a circuit breaker?");
/// assert_eq!(message.text(), "What is a circuit breaker?");
///
/// let empty = Content::new();
/// assert!(empty.is_empty());
/// ```
///
/// Add an image with [`image`](Self::image). Order is kept, and providers
/// generally do best with an image placed before the text that asks about it:
///
/// ```
/// use acton_llm::{Content, Image};
///
/// let content = Content::new()
///     .image(Image::from_url("https://example.com/chart.png"))
///     .text("What does this chart show?");
/// assert!(content.has_images());
/// assert_eq!(content.to_text(), "What does this chart show?");
/// ```
///
/// # Serialized form
///
/// Content holding only text serializes as a plain string, exactly as the
/// `String` it replaced did. Content holding an image serializes as an array
/// of tagged parts. Both forms deserialize.
///
/// Neighbouring pieces of text are stored as one part and an empty piece is
/// not stored, so content reads back equal to what was written.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Content(Vec<ContentPart>);

/// One piece of [`Content`].
///
/// Marked `#[non_exhaustive]` so other kinds of input can be added without a
/// breaking change. Match with a wildcard arm.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContentPart {
    /// Text.
    Text(String),
    /// An image for the model to look at.
    Image(Image),
}

impl Content {
    /// Content with nothing in it.
    #[must_use]
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Adds text after what is already there.
    #[must_use]
    pub fn text(mut self, text: impl Into<String>) -> Self {
        self.push_text(text);
        self
    }

    /// Adds an image after what is already there.
    #[must_use]
    pub fn image(mut self, image: Image) -> Self {
        self.push_image(image);
        self
    }

    /// Adds text after what is already there.
    ///
    /// Text that follows text joins it, and empty text is ignored.
    pub fn push_text(&mut self, text: impl Into<String>) {
        let text = text.into();
        if text.is_empty() {
            return;
        }
        if let Some(ContentPart::Text(last)) = self.0.last_mut() {
            last.push_str(&text);
        } else {
            self.0.push(ContentPart::Text(text));
        }
    }

    /// Adds an image after what is already there.
    pub fn push_image(&mut self, image: Image) {
        self.0.push(ContentPart::Image(image));
    }

    /// Adds one part after what is already there.
    pub fn push(&mut self, part: ContentPart) {
        match part {
            ContentPart::Text(text) => self.push_text(text),
            other => self.0.push(other),
        }
    }

    /// Adds every part of `other` after what is already there.
    pub fn append(&mut self, other: Self) {
        for part in other.0 {
            self.push(part);
        }
    }

    /// The parts, in order.
    #[must_use]
    pub fn parts(&self) -> &[ContentPart] {
        &self.0
    }

    /// The parts, in order.
    #[must_use]
    pub fn into_parts(self) -> Vec<ContentPart> {
        self.0
    }

    /// The images, in order.
    pub fn images(&self) -> impl Iterator<Item = &Image> {
        self.0.iter().filter_map(|part| match part {
            ContentPart::Image(image) => Some(image),
            ContentPart::Text(_) => None,
        })
    }

    /// Whether there is at least one image.
    #[must_use]
    pub fn has_images(&self) -> bool {
        self.images().next().is_some()
    }

    /// Whether there is nothing here at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether there is nothing for a model to read: no image, and no text
    /// other than whitespace.
    #[must_use]
    pub fn is_blank(&self) -> bool {
        self.0.iter().all(|part| match part {
            ContentPart::Text(text) => text.trim().is_empty(),
            ContentPart::Image(_) => false,
        })
    }

    /// The content as one borrowed string, when it is text and nothing else.
    ///
    /// `None` when there is an image. Text-only content is always a single
    /// piece (adjacent text is merged as it is added), so this never has to
    /// allocate; empty content is the empty string.
    ///
    /// ```
    /// use acton_llm::{Content, Image};
    ///
    /// assert_eq!(Content::from("hello").as_text(), Some("hello"));
    /// assert_eq!(Content::new().as_text(), Some(""));
    /// let with_image = Content::from("look").image(Image::from_url("https://example.com/a.png"));
    /// assert_eq!(with_image.as_text(), None);
    /// ```
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self.0.as_slice() {
            [] => Some(""),
            [ContentPart::Text(text)] => Some(text),
            _ => None,
        }
    }

    /// The text, without the images.
    ///
    /// Pieces of text that an image separates are joined with a newline.
    /// Borrows when there is at most one piece.
    #[must_use]
    pub fn to_text(&self) -> Cow<'_, str> {
        let mut texts = self.0.iter().filter_map(|part| match part {
            ContentPart::Text(text) => Some(text.as_str()),
            ContentPart::Image(_) => None,
        });
        let Some(first) = texts.next() else {
            return Cow::Borrowed("");
        };
        let Some(second) = texts.next() else {
            return Cow::Borrowed(first);
        };
        let mut joined = String::from(first);
        for text in std::iter::once(second).chain(texts) {
            joined.push('\n');
            joined.push_str(text);
        }
        Cow::Owned(joined)
    }

    /// The content as text for a person or a transcript: the text, with a
    /// short note such as `[image: image/png, 412 KB]` where each image is.
    ///
    /// Never includes image data. Borrows when there is no image.
    #[must_use]
    pub fn to_transcript(&self) -> Cow<'_, str> {
        if !self.has_images() {
            return self.to_text();
        }
        let described: Vec<Cow<'_, str>> = self
            .0
            .iter()
            .map(|part| match part {
                ContentPart::Text(text) => Cow::Borrowed(text.as_str()),
                ContentPart::Image(image) => Cow::Owned(image.placeholder()),
            })
            .collect();
        Cow::Owned(described.join("\n"))
    }

    /// The length of the text in bytes, without the images.
    #[must_use]
    pub fn text_len(&self) -> usize {
        self.0
            .iter()
            .map(|part| match part {
                ContentPart::Text(text) => text.len(),
                ContentPart::Image(_) => 0,
            })
            .sum()
    }
}

impl fmt::Debug for Content {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0.as_slice() {
            [] => f.write_str("\"\""),
            [ContentPart::Text(text)] => fmt::Debug::fmt(text, f),
            parts => f.debug_list().entries(parts).finish(),
        }
    }
}

/// Writes the text. An image is not shown.
impl fmt::Display for Content {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_text())
    }
}

impl From<String> for Content {
    fn from(text: String) -> Self {
        Self::new().text(text)
    }
}

impl From<&str> for Content {
    fn from(text: &str) -> Self {
        Self::new().text(text)
    }
}

impl From<&String> for Content {
    fn from(text: &String) -> Self {
        Self::new().text(text.as_str())
    }
}

impl From<Cow<'_, str>> for Content {
    fn from(text: Cow<'_, str>) -> Self {
        Self::new().text(text.into_owned())
    }
}

impl From<Box<str>> for Content {
    fn from(text: Box<str>) -> Self {
        Self::new().text(String::from(text))
    }
}

impl From<char> for Content {
    fn from(text: char) -> Self {
        Self::new().text(String::from(text))
    }
}

impl From<Image> for Content {
    fn from(image: Image) -> Self {
        Self::new().image(image)
    }
}

impl From<ContentPart> for Content {
    fn from(part: ContentPart) -> Self {
        let mut content = Self::new();
        content.push(part);
        content
    }
}

impl FromIterator<ContentPart> for Content {
    fn from_iter<I: IntoIterator<Item = ContentPart>>(parts: I) -> Self {
        let mut content = Self::new();
        for part in parts {
            content.push(part);
        }
        content
    }
}

/// Content equals a string when it holds that text and no image.
impl PartialEq<str> for Content {
    fn eq(&self, other: &str) -> bool {
        match self.0.as_slice() {
            [] => other.is_empty(),
            [ContentPart::Text(text)] => text == other,
            _ => false,
        }
    }
}

impl PartialEq<&str> for Content {
    fn eq(&self, other: &&str) -> bool {
        self == *other
    }
}

impl PartialEq<String> for Content {
    fn eq(&self, other: &String) -> bool {
        self == other.as_str()
    }
}

impl PartialEq<Content> for str {
    fn eq(&self, other: &Content) -> bool {
        other == self
    }
}

impl PartialEq<Content> for &str {
    fn eq(&self, other: &Content) -> bool {
        other == *self
    }
}

impl PartialEq<Content> for String {
    fn eq(&self, other: &Content) -> bool {
        other == self.as_str()
    }
}

// =============================================================================
// Images
// =============================================================================

/// An image for the model to look at.
///
/// ```
/// use acton_llm::{Image, ImageDetail};
///
/// let by_address = Image::from_url("https://example.com/chart.png");
/// let inline = Image::from_bytes("image/png", &[0x89, b'P', b'N', b'G']);
/// let cheap = Image::from_url("https://example.com/photo.jpg").with_detail(ImageDetail::Low);
/// assert_eq!(inline.media_type(), Some("image/png"));
/// ```
///
/// Cloning is cheap: the data of an inline image is shared, not copied.
/// The debug output names the type and size and never prints the data.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Image {
    /// Where the image is.
    pub source: ImageSource,
    /// How closely an OpenAI-compatible model should look. Anthropic has no
    /// such setting and ignores it. `None` leaves the provider's default.
    pub detail: Option<ImageDetail>,
    /// What a person calls it, such as the path of its file. It is shown in
    /// the image's [`placeholder`](Self::placeholder) and stored with the
    /// image. No provider is sent it.
    pub name: Option<String>,
}

/// Where an [`Image`] is.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImageSource {
    /// The image itself, sent with the request.
    Base64 {
        /// Its media type, such as `image/png`.
        media_type: String,
        /// The bytes in standard base64.
        data: Arc<str>,
    },
    /// An address the provider fetches the image from. This crate never
    /// fetches it. Not every provider accepts one: Ollama does not.
    Url(String),
}

/// How closely an OpenAI-compatible model looks at an image.
///
/// Which values a model accepts is up to the model. More may be added, so a
/// `match` on this type needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ImageDetail {
    /// Let the model decide.
    Auto,
    /// A small fixed cost and a coarse look.
    Low,
    /// A closer look that costs more tokens.
    High,
    /// The image at its own dimensions, without resizing. For dense or
    /// spatially exact images such as screenshots. Newer OpenAI models
    /// only.
    Original,
}

impl ImageDetail {
    /// The name the OpenAI wire format uses.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Low => "low",
            Self::High => "high",
            Self::Original => "original",
        }
    }
}

/// The part of an address that is safe to show: `scheme://host`, or just the
/// scheme when there is no host to name (as for a `data:` URI).
fn address_origin(url: &str) -> String {
    let url = url.trim();
    let Some((scheme, rest)) = url.split_once(':') else {
        return "address".to_string();
    };
    let Some(authority) = rest.strip_prefix("//") else {
        return format!("{scheme}: address");
    };
    let host = authority.split(['/', '?', '#']).next().unwrap_or_default();
    // Credentials before an `@` are not part of the host.
    let host = host.rsplit('@').next().unwrap_or_default();
    format!("{scheme}://{host}")
}

impl Image {
    /// An image the provider fetches from `url`.
    #[must_use]
    pub fn from_url(url: impl Into<String>) -> Self {
        Self {
            source: ImageSource::Url(url.into()),
            detail: None,
            name: None,
        }
    }

    /// An image from data that is already base64.
    #[must_use]
    pub fn from_base64(media_type: impl Into<String>, data: impl Into<Arc<str>>) -> Self {
        Self {
            source: ImageSource::Base64 {
                media_type: media_type.into(),
                data: data.into(),
            },
            detail: None,
            name: None,
        }
    }

    /// An image from its raw bytes.
    #[must_use]
    pub fn from_bytes(media_type: impl Into<String>, bytes: &[u8]) -> Self {
        Self::from_base64(
            media_type,
            base64::engine::general_purpose::STANDARD.encode(bytes),
        )
    }

    /// Reads an image file. The media type comes from the file's first
    /// bytes, not from its name.
    ///
    /// # Errors
    ///
    /// Returns the error from reading the file, or
    /// [`InvalidData`](std::io::ErrorKind::InvalidData) when the file is not
    /// a JPEG, PNG, GIF or WebP image.
    pub fn from_file(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)?;
        let media_type = sniff_media_type(&bytes).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("'{}' is not a JPEG, PNG, GIF or WebP image", path.display()),
            )
        })?;
        Ok(Self::from_bytes(media_type, &bytes))
    }

    /// Sets how closely an OpenAI-compatible model looks.
    #[must_use]
    pub const fn with_detail(mut self, detail: ImageDetail) -> Self {
        self.detail = Some(detail);
        self
    }

    /// Names the image for whoever reads about it later.
    ///
    /// ```
    /// use acton_llm::Image;
    ///
    /// let image = Image::from_bytes("image/png", &[0x89, b'P', b'N', b'G'])
    ///     .with_name("docs/shot.png");
    /// assert_eq!(image.placeholder(), "[image: docs/shot.png, image/png, 1 KB]");
    /// ```
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// The media type of an inline image. `None` for an address.
    #[must_use]
    pub fn media_type(&self) -> Option<&str> {
        match &self.source {
            ImageSource::Base64 { media_type, .. } => Some(media_type),
            ImageSource::Url(_) => None,
        }
    }

    /// The size of an inline image in bytes, to within two. `None` for an
    /// address.
    #[must_use]
    pub fn byte_len(&self) -> Option<usize> {
        match &self.source {
            ImageSource::Base64 { data, .. } => Some(data.len() / 4 * 3),
            ImageSource::Url(_) => None,
        }
    }

    /// The image as one address: its own, or a `data:` URI of its bytes.
    #[must_use]
    pub fn to_url(&self) -> Cow<'_, str> {
        match &self.source {
            ImageSource::Url(url) => Cow::Borrowed(url),
            ImageSource::Base64 { media_type, data } => {
                Cow::Owned(format!("data:{media_type};base64,{data}"))
            }
        }
    }

    /// A short description for a transcript or a log, such as
    /// `[image: image/png, 412 KB]` or `[image: https://example.com]`.
    ///
    /// Never includes the data. For an address it gives the scheme and host
    /// only: the path and query of a URL can hold a signature or a token,
    /// and a `data:` URI is the image itself, and this text ends up in
    /// session listings, logs and compaction summaries.
    #[must_use]
    pub fn placeholder(&self) -> String {
        let name = match &self.name {
            Some(name) => format!("{name}, "),
            None => String::new(),
        };
        match &self.source {
            ImageSource::Base64 { media_type, data } => {
                let kilobytes = (data.len() / 4 * 3).div_ceil(1024);
                format!("[image: {name}{media_type}, {kilobytes} KB]")
            }
            ImageSource::Url(url) => format!("[image: {name}{}]", address_origin(url)),
        }
    }

    /// Checks that a provider can be sent this image.
    ///
    /// # Errors
    ///
    /// Returns an invalid-request error for an inline image whose media type
    /// is not one of [`SUPPORTED_IMAGE_MEDIA_TYPES`] or that has no data, and
    /// for an empty address.
    pub fn validate(&self) -> Result<(), LLMError> {
        match &self.source {
            ImageSource::Base64 { media_type, data } => {
                if !SUPPORTED_IMAGE_MEDIA_TYPES.contains(&media_type.as_str()) {
                    return Err(LLMError::invalid_request(format!(
                        "image media type '{media_type}' is not supported; use one of {}",
                        SUPPORTED_IMAGE_MEDIA_TYPES.join(", ")
                    )));
                }
                if data.is_empty() {
                    return Err(LLMError::invalid_request("an image has no data"));
                }
            }
            ImageSource::Url(url) => {
                if url.trim().is_empty() {
                    return Err(LLMError::invalid_request("an image has an empty address"));
                }
            }
        }
        Ok(())
    }
}

impl fmt::Debug for Image {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("Image");
        debug.field("source", &self.source);
        if let Some(detail) = self.detail {
            debug.field("detail", &detail);
        }
        debug.finish()
    }
}

// Image data is large and may be private. Diagnostics get its type and size.
impl fmt::Debug for ImageSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Base64 { media_type, data } => f
                .debug_struct("Base64")
                .field("media_type", media_type)
                .field("base64_len", &data.len())
                .finish_non_exhaustive(),
            Self::Url(url) => f.debug_tuple("Url").field(url).finish(),
        }
    }
}

/// Names the image format `bytes` starts with, if it is one a provider takes.
#[must_use]
pub fn sniff_media_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// Checks every image in a conversation before it is sent.
///
/// Both built-in clients call this, and a custom client can too.
///
/// # Errors
///
/// Returns an invalid-request error when an image fails
/// [`Image::validate`], or sits in a system or assistant message. Providers
/// accept images from the user and in tool results only.
pub fn validate_images(messages: &[crate::Message]) -> Result<(), LLMError> {
    use crate::MessageRole;

    for message in messages {
        let mut images = message.content.images().peekable();
        if images.peek().is_none() {
            continue;
        }
        if matches!(message.role, MessageRole::System | MessageRole::Assistant) {
            return Err(LLMError::invalid_request(format!(
                "a {} message cannot carry an image; put it in a user message",
                message.role
            )));
        }
        for image in images {
            image.validate()?;
        }
    }
    Ok(())
}

// =============================================================================
// Serialized form
// =============================================================================

#[derive(Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WirePart<'a> {
    Text {
        text: Cow<'a, str>,
    },
    Image {
        source: WireSource<'a>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<ImageDetail>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<Cow<'a, str>>,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireSource<'a> {
    Base64 {
        media_type: Cow<'a, str>,
        data: Cow<'a, str>,
    },
    Url {
        url: Cow<'a, str>,
    },
}

impl<'a> From<&'a ContentPart> for WirePart<'a> {
    fn from(part: &'a ContentPart) -> Self {
        match part {
            ContentPart::Text(text) => Self::Text {
                text: Cow::Borrowed(text),
            },
            ContentPart::Image(image) => Self::Image {
                source: match &image.source {
                    ImageSource::Base64 { media_type, data } => WireSource::Base64 {
                        media_type: Cow::Borrowed(media_type),
                        data: Cow::Borrowed(data),
                    },
                    ImageSource::Url(url) => WireSource::Url {
                        url: Cow::Borrowed(url),
                    },
                },
                detail: image.detail,
                name: image.name.as_deref().map(Cow::Borrowed),
            },
        }
    }
}

impl From<WirePart<'_>> for ContentPart {
    fn from(part: WirePart<'_>) -> Self {
        match part {
            WirePart::Text { text } => Self::Text(text.into_owned()),
            WirePart::Image {
                source,
                detail,
                name,
            } => Self::Image(Image {
                source: match source {
                    WireSource::Base64 { media_type, data } => ImageSource::Base64 {
                        media_type: media_type.into_owned(),
                        data: Arc::from(data.as_ref()),
                    },
                    WireSource::Url { url } => ImageSource::Url(url.into_owned()),
                },
                detail,
                name: name.map(Cow::into_owned),
            }),
        }
    }
}

impl Serialize for ContentPart {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        WirePart::from(self).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ContentPart {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        WirePart::deserialize(deserializer).map(Self::from)
    }
}

impl Serialize for Image {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        ContentPart::Image(self.clone()).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Image {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match ContentPart::deserialize(deserializer)? {
            ContentPart::Image(image) => Ok(image),
            ContentPart::Text(_) => Err(de::Error::custom("expected an image, found text")),
        }
    }
}

impl Serialize for Content {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Text alone is written as the string it always was, so stored
        // histories and anything else that reads them are unaffected.
        match self.0.as_slice() {
            [] => serializer.serialize_str(""),
            [ContentPart::Text(text)] => serializer.serialize_str(text),
            parts => {
                let mut seq = serializer.serialize_seq(Some(parts.len()))?;
                for part in parts {
                    seq.serialize_element(part)?;
                }
                seq.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for Content {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ContentVisitor;

        impl<'de> Visitor<'de> for ContentVisitor {
            type Value = Content;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or an array of content parts")
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<Content, E> {
                Ok(Content::from(text))
            }

            fn visit_string<E: de::Error>(self, text: String) -> Result<Content, E> {
                Ok(Content::from(text))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Content, A::Error> {
                let mut content = Content::new();
                while let Some(part) = seq.next_element::<ContentPart>()? {
                    content.push(part);
                }
                Ok(content)
            }
        }

        deserializer.deserialize_any(ContentVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

    fn png() -> Image {
        Image::from_bytes("image/png", &PNG_MAGIC)
    }

    #[test]
    fn text_serializes_as_the_string_it_replaced() {
        let content = Content::from("Hello");
        assert_eq!(serde_json::to_value(&content).unwrap(), json!("Hello"));
        assert_eq!(serde_json::to_value(Content::new()).unwrap(), json!(""));

        let back: Content = serde_json::from_value(json!("Hello")).unwrap();
        assert_eq!(back, content);
        let back: Content = serde_json::from_value(json!("")).unwrap();
        assert!(back.is_empty());
    }

    #[test]
    fn content_with_an_image_round_trips_as_tagged_parts() {
        let content = Content::new()
            .image(png().with_detail(ImageDetail::Low))
            .image(Image::from_url("https://example.com/a.png"))
            .text("Compare them.");
        let value = serde_json::to_value(&content).unwrap();

        assert_eq!(
            value,
            json!([
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
                    "detail": "low",
                },
                {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
                {"type": "text", "text": "Compare them."},
            ])
        );
        assert_eq!(serde_json::from_value::<Content>(value).unwrap(), content);
    }

    #[test]
    fn neighbouring_text_is_one_part_and_empty_text_is_none() {
        let content = Content::new().text("a").text("").text("b");
        assert_eq!(content.parts(), [ContentPart::Text("ab".to_string())]);

        let parsed: Content = serde_json::from_value(json!([
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b"},
        ]))
        .unwrap();
        assert_eq!(parsed, content);
        assert!(Content::from("").is_empty());
    }

    #[test]
    fn text_skips_images_and_joins_what_they_separate() {
        let content = Content::new().text("before").image(png()).text("after");
        assert_eq!(content.to_text(), "before\nafter");
        assert_eq!(content.to_string(), "before\nafter");
        assert_eq!(content.text_len(), 11);
        assert_eq!(content.images().count(), 1);
        assert_eq!(
            content.to_transcript(),
            "before\n[image: image/png, 1 KB]\nafter"
        );
        assert_eq!(Content::from("plain").to_transcript(), "plain");
    }

    #[test]
    fn content_equals_a_string_only_without_images() {
        assert_eq!(Content::from("hi"), "hi");
        assert_eq!(Content::from("hi"), "hi".to_string());
        assert_eq!("hi", Content::from("hi"));
        assert_eq!(Content::new(), "");
        assert_ne!(Content::from("hi").image(png()), "hi");
    }

    #[test]
    fn an_image_alone_is_neither_empty_nor_blank() {
        let content = Content::from(png());
        assert!(!content.is_empty());
        assert!(!content.is_blank());
        assert!(Content::from("  \n").is_blank());
        assert!(Content::new().is_blank());
    }

    #[test]
    fn debug_output_never_contains_image_data() {
        let image = Image::from_base64("image/png", "c2VjcmV0LWJ5dGVz");
        let shown = format!("{:?}", Content::from("look").image(image.clone()));
        assert!(shown.contains("image/png"), "{shown}");
        assert!(!shown.contains("c2VjcmV0"), "{shown}");
        assert!(!image.placeholder().contains("c2VjcmV0"));
        assert_eq!(image.placeholder(), "[image: image/png, 1 KB]");
    }

    #[test]
    fn validate_rejects_what_no_provider_takes() {
        assert!(png().validate().is_ok());
        assert!(Image::from_url("https://example.com/a.png")
            .validate()
            .is_ok());
        assert!(Image::from_bytes("image/tiff", &[1]).validate().is_err());
        assert!(Image::from_base64("image/png", "").validate().is_err());
        assert!(Image::from_url(" ").validate().is_err());
    }

    #[test]
    fn images_are_accepted_from_the_user_and_tools_only() {
        use crate::Message;

        let with_image = || Content::from("look").image(png());
        assert!(validate_images(&[
            Message::user(with_image()),
            Message::tool("tc_1", with_image()),
            Message::assistant("fine"),
        ])
        .is_ok());
        assert!(validate_images(&[Message::system(with_image())]).is_err());
        assert!(validate_images(&[Message::assistant(with_image())]).is_err());
        assert!(validate_images(&[Message::user(Image::from_bytes("image/bmp", &[1]))]).is_err());
    }

    #[test]
    fn media_types_are_read_from_the_first_bytes() {
        assert_eq!(sniff_media_type(&PNG_MAGIC), Some("image/png"));
        assert_eq!(
            sniff_media_type(&[0xFF, 0xD8, 0xFF, 0xE0]),
            Some("image/jpeg")
        );
        assert_eq!(sniff_media_type(b"GIF89a.."), Some("image/gif"));
        assert_eq!(
            sniff_media_type(b"RIFF\0\0\0\0WEBPVP8 "),
            Some("image/webp")
        );
        assert_eq!(sniff_media_type(b"%PDF-1.7"), None);
    }

    #[test]
    fn from_file_reads_the_type_from_the_content() {
        let dir = std::env::temp_dir().join(format!("acton-llm-image-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("picture.dat");
        let text_path = dir.join("notes.png");
        std::fs::write(&image_path, PNG_MAGIC).unwrap();
        std::fs::write(&text_path, b"not an image").unwrap();

        let image = Image::from_file(&image_path).unwrap();
        assert_eq!(image.media_type(), Some("image/png"));
        assert_eq!(image, png());
        let error = Image::from_file(&text_path).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn to_url_gives_a_data_uri_for_inline_images() {
        assert_eq!(png().to_url(), "data:image/png;base64,iVBORw0KGgo=");
        assert_eq!(
            Image::from_url("https://example.com/a.png").to_url(),
            "https://example.com/a.png"
        );
    }

    #[test]
    fn a_placeholder_never_shows_more_of_an_address_than_its_host() {
        let signed = Image::from_url(
            "https://user:pw@bucket.example.com/private/a.png?X-Signature=secret#frag",
        );
        assert_eq!(signed.placeholder(), "[image: https://bucket.example.com]");

        let inline = Image::from_url("data:image/png;base64,AAAASECRETAAAA");
        assert_eq!(inline.placeholder(), "[image: data: address]");
        assert_eq!(
            Image::from_url("nonsense").placeholder(),
            "[image: address]"
        );

        let content = Content::from("see").image(signed);
        assert!(!content.to_transcript().contains("secret"));
    }

    #[test]
    fn everything_a_string_was_built_from_builds_content() {
        assert_eq!(Content::from('x'), "x");
        assert_eq!(Content::from(Box::<str>::from("boxed")), "boxed");
    }

    #[test]
    fn the_original_detail_is_sent_by_its_wire_name() {
        assert_eq!(ImageDetail::Original.as_str(), "original");
        assert_eq!(
            serde_json::to_string(&ImageDetail::Original).unwrap(),
            "\"original\""
        );
    }
}
