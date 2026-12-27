//! What Claude thought, sent back with the tool calls it led to.
//!
//! Claude goes on from its reasoning when a request with a tool's result
//! also holds the reply that made the call, with its thinking blocks where
//! they stood: before the text, or between two calls. A block is signed, and
//! newer models refuse one when anything before it has changed since: the
//! system prompt, a tool, or an earlier message. See
//! [prefix checks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks).
//!
//! What comes before a block can change while a turn runs, when the history
//! is cut or summarized to fit the window. So each reply's blocks are kept
//! with a fingerprint of the request that produced them, and are left out
//! once a request no longer begins that way, or once the reply itself is no
//! longer what it was. The service takes an unbroken run of blocks only, so
//! everything older than such a block goes too.
//!
//! The fingerprint also covers the address and the key: some blocks can be
//! read only in the account they came from, and a turn can move to another
//! after a failure.
//!
//! The service has the last word. When it refuses a block all the same, the
//! request goes out once more without any, and the reply to it says so:
//! nothing older is sent again after that.

use super::{ApiContent, ApiMessage, ApiSystem, ApiTool, ContentBlock, ResponseContentBlock};
use crate::config::ANTHROPIC_ORIGIN;
use crate::error::{LLMError, LLMErrorKind};
use crate::messages::{Message, ReasoningPlace, ReasoningState, ReplyPart, ToolCall};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

/// A reply with thinking that a request holds, and what has to stand before
/// it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Returned {
    /// The message it is in, by its place in the request.
    message: usize,
    /// The fingerprint it was received with. `None` when its thinking
    /// cannot go back.
    after: Option<u64>,
    /// Whether the service refused what was thought before it.
    first: bool,
}

/// The content of Claude's reply `message` with its thinking where it
/// stood. `None` when the reply is no longer laid out as it was received,
/// because a call was taken out or the text was changed.
pub(super) fn laid_out(message: &Message, state: &ReasoningState) -> Option<Vec<ContentBlock>> {
    let text = message.content.to_text();
    let mut text = text.as_ref();
    let mut calls = message.tool_calls.iter().flatten();
    let mut items = state.items.iter();
    let layout = &state.place.as_ref()?.layout;
    let mut blocks = Vec::with_capacity(layout.len());
    for part in layout {
        match part {
            ReplyPart::Reasoning => blocks.push(ContentBlock::Returned(items.next()?.clone())),
            ReplyPart::Text(bytes) => {
                let (piece, rest) = text.split_at_checked(*bytes)?;
                text = rest;
                // The service refuses blank text, also its own.
                if !piece.trim().is_empty() {
                    blocks.push(ContentBlock::text(piece));
                }
            }
            ReplyPart::ToolCall(known) => {
                let call = calls
                    .next()
                    .filter(|call| fingerprint(&call.name, &call.arguments) == *known)?;
                blocks.push(ContentBlock::tool_use(call));
            }
        }
    }
    let whole = text.is_empty() && calls.next().is_none() && items.next().is_none();
    (whole && !blocks.is_empty()).then_some(blocks)
}

impl Returned {
    /// `kept` says whether the message holds the reply's thinking.
    pub(super) fn new(message: usize, state: &ReasoningState, kept: bool) -> Self {
        Self {
            message,
            after: state
                .place
                .as_ref()
                .filter(|_| kept)
                .map(|place| place.after),
            first: state.earlier_refused().is_some(),
        }
    }
}

/// The parts of a request that stand before its messages.
#[derive(Debug, Clone, Copy)]
pub(super) struct Opening<'a> {
    pub(super) base_url: &'a str,
    pub(super) api_key: &'a str,
    pub(super) tools: Option<&'a [ApiTool]>,
    pub(super) system: Option<&'a ApiSystem>,
}

/// Takes out the thinking whose place in the conversation has changed, and
/// returns the fingerprint of the whole request, for the reply to it.
///
/// Has to run before anything is marked for the cache: a mark is no part of
/// what Claude reads.
pub(super) fn settle(
    opening: Opening<'_>,
    messages: &mut [ApiMessage],
    returned: &[Returned],
) -> u64 {
    let mut before = DefaultHasher::new();
    opening.base_url.hash(&mut before);
    opening.api_key.hash(&mut before);
    add(&mut before, &opening.tools);
    add(&mut before, &opening.system);

    // How many messages, from the first, have to go without.
    let mut without = 0;
    let mut returned = returned.iter().peekable();
    for (place, message) in messages.iter().enumerate() {
        while let Some(thought) = returned.next_if(|thought| thought.message == place) {
            if thought.after != Some(before.finish()) {
                without = place + 1;
            } else if thought.first {
                without = without.max(place);
            }
        }
        message.role.hash(&mut before);
        match &message.content {
            ApiContent::Text(text) => add(&mut before, &[ContentBlock::text(text)]),
            // Thinking is compared by its own signature, not as text.
            ApiContent::Blocks(blocks) => {
                let read: Vec<&ContentBlock> =
                    blocks.iter().filter(|block| !is_thinking(block)).collect();
                add(&mut before, &read);
            }
        }
    }
    take_out(&mut messages[..without]);
    before.finish()
}

/// Takes all thinking out of `messages`.
pub(super) fn take_out(messages: &mut [ApiMessage]) {
    for message in messages {
        if let ApiContent::Blocks(blocks) = &mut message.content {
            blocks.retain(|block| !is_thinking(block));
        }
    }
}

/// Whether any of `messages` holds thinking.
pub(super) fn any_in(messages: &[ApiMessage]) -> bool {
    messages.iter().any(|message| match &message.content {
        ApiContent::Text(_) => false,
        ApiContent::Blocks(blocks) => blocks.iter().any(is_thinking),
    })
}

/// What the service said, when `error` is its refusal of a thinking block
/// that was sent back.
///
/// Such an error has no code of its own, only the type every HTTP 400 has,
/// so its text has to tell. The
/// [documented ones](https://platform.claude.com/docs/en/api/errors) name a
/// block in `messages` and speak of its thinking or signature. A refusal of
/// the `thinking` setting names no block, and is not one of them.
pub(super) fn refused(error: &LLMError) -> Option<&str> {
    let LLMErrorKind::InvalidRequest { reason } = &error.kind else {
        return None;
    };
    let names_a_block = reason.starts_with("messages.") && reason.contains("thinking");
    let modified = reason.contains("thinking") && reason.contains("cannot be modified");
    let bound = reason.contains("bound to a different conversation");
    (names_a_block || modified || bound).then_some(reason)
}

const fn is_thinking(block: &ContentBlock) -> bool {
    matches!(block, ContentBlock::Returned(_))
}

fn add(hasher: &mut DefaultHasher, part: &impl Serialize) {
    // These are plain data with string keys, which always serialize.
    serde_json::to_vec(part).unwrap_or_default().hash(hasher);
}

/// A tool call by what was asked. Its id is left out: a runtime may give
/// the call one of its own.
fn fingerprint(name: &str, arguments: &Value) -> u64 {
    let mut hasher = DefaultHasher::new();
    name.hash(&mut hasher);
    add(&mut hasher, arguments);
    hasher.finish()
}

/// What a reply answers, as far as its thinking goes.
#[derive(Debug, Clone)]
pub(super) struct Asked {
    /// The fingerprint of the request.
    pub(super) fingerprint: u64,
    /// What the service said when it refused the thinking the request first
    /// went out with.
    pub(super) refused: Option<String>,
}

/// Collects the parts of one reply as they arrive, by their place in it.
#[derive(Debug, Default)]
pub(super) struct Collected {
    open: BTreeMap<usize, Value>,
    parts: BTreeMap<usize, Part>,
}

#[derive(Debug)]
enum Part {
    Thinking(Value),
    Text(usize),
    ToolCall(u64),
}

impl Collected {
    /// The parts of a reply that arrived whole.
    pub(super) fn of(content: &[ResponseContentBlock]) -> Self {
        let mut collected = Self::default();
        for (index, block) in content.iter().enumerate() {
            let thinking = |kind: &str, rest: &serde_json::Map<String, Value>| {
                let mut block = rest.clone();
                block.insert("type".to_string(), json!(kind));
                block
            };
            let part = match block {
                ResponseContentBlock::Thinking {
                    thinking: text,
                    rest,
                } => {
                    let mut block = thinking("thinking", rest);
                    block.insert("thinking".to_string(), json!(text));
                    Part::Thinking(Value::Object(block))
                }
                ResponseContentBlock::RedactedThinking { rest } => {
                    Part::Thinking(Value::Object(thinking("redacted_thinking", rest)))
                }
                ResponseContentBlock::Text { text } => Part::Text(text.len()),
                ResponseContentBlock::ToolUse { name, input, .. } => {
                    Part::ToolCall(fingerprint(name, input))
                }
            };
            collected.parts.insert(index, part);
        }
        collected
    }

    /// A thinking block begins. A redacted one arrives whole.
    pub(super) fn begin(&mut self, index: usize, block: Value) {
        self.open.insert(index, block);
    }

    /// More of an open block's `field`, which is a text.
    pub(super) fn add(&mut self, index: usize, field: &str, more: &str) {
        if let Some(Value::Object(block)) = self.open.get_mut(&index) {
            let text = block
                .entry(field)
                .or_insert_with(|| Value::String(String::new()));
            if let Value::String(text) = text {
                text.push_str(more);
            }
        }
    }

    /// The thinking block at `index` is whole.
    pub(super) fn end(&mut self, index: usize) {
        if let Some(block) = self.open.remove(&index) {
            self.parts.insert(index, Part::Thinking(block));
        }
    }

    /// More of the text block at `index`.
    pub(super) fn text(&mut self, index: usize, more: &str) {
        if let Part::Text(bytes) = self.parts.entry(index).or_insert(Part::Text(0)) {
            *bytes += more.len();
        }
    }

    /// The tool call at `index` is whole.
    pub(super) fn tool_call(&mut self, index: usize, call: &ToolCall) {
        let known = fingerprint(&call.name, &call.arguments);
        self.parts.insert(index, Part::ToolCall(known));
    }

    /// What to keep with the reply, once: `None` when it has no thinking
    /// and nothing was refused.
    pub(super) fn take(&mut self, asked: &Asked) -> Option<ReasoningState> {
        let mut items = Vec::new();
        let mut layout = Vec::new();
        for part in std::mem::take(&mut self.parts).into_values() {
            layout.push(match part {
                Part::Thinking(block) => {
                    items.push(block);
                    ReplyPart::Reasoning
                }
                Part::Text(bytes) => ReplyPart::Text(bytes),
                Part::ToolCall(known) => ReplyPart::ToolCall(known),
            });
        }
        if items.is_empty() && asked.refused.is_none() {
            return None;
        }
        let text: String = items
            .iter()
            .filter_map(|block| block["thinking"].as_str())
            .collect();
        Some(
            ReasoningState::new(ANTHROPIC_ORIGIN, items)
                .with_text(text)
                .placed(ReasoningPlace {
                    after: asked.fingerprint,
                    layout,
                    earlier_refused: asked.refused.clone(),
                }),
        )
    }
}
