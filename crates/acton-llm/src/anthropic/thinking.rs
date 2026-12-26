//! What Claude thought, sent back with the tool calls it led to.
//!
//! Claude goes on from its reasoning when a request with a tool's result
//! also holds the thinking blocks that came before the call. A block is
//! signed, and newer models refuse one when anything before it has changed
//! since: the system prompt, a tool, or an earlier message. See
//! [prefix checks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks).
//!
//! What comes before a block can change while a turn runs, when the history
//! is cut or summarized to fit the window. So each reply's blocks are kept
//! with a fingerprint of the request that produced them, and are left out
//! once a request no longer begins that way. The service takes an unbroken
//! run of blocks only, so everything older than such a block goes too.
//!
//! The fingerprint also covers the address and the key: some blocks can be
//! read only in the account they came from, and a turn can move to another
//! after a failure.

use super::{ApiContent, ApiMessage, ApiSystem, ApiTool, ContentBlock};
use crate::config::ANTHROPIC_ORIGIN;
use crate::messages::ReasoningState;
use serde::Serialize;
use serde_json::Value;
use std::hash::{DefaultHasher, Hash, Hasher};

/// Thinking put into a message of a request, and what has to stand before
/// it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Returned {
    /// The message, by its place in the request.
    pub(super) message: usize,
    /// The fingerprint it was received with.
    after: Option<u64>,
}

/// The blocks of `state`, when they are Claude's.
pub(super) fn blocks(state: &ReasoningState) -> Vec<ContentBlock> {
    if state.provider != ANTHROPIC_ORIGIN {
        return Vec::new();
    }
    state
        .items
        .iter()
        .cloned()
        .map(ContentBlock::Returned)
        .collect()
}

impl Returned {
    pub(super) const fn new(message: usize, state: &ReasoningState) -> Self {
        Self {
            message,
            after: state.after,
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

    let mut stale = None;
    let mut returned = returned.iter().peekable();
    for (place, message) in messages.iter().enumerate() {
        if let Some(thought) = returned.next_if(|thought| thought.message == place) {
            if thought.after != Some(before.finish()) {
                stale = Some(place);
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
    if let Some(last) = stale {
        for message in &mut messages[..=last] {
            if let ApiContent::Blocks(blocks) = &mut message.content {
                blocks.retain(|block| !is_thinking(block));
            }
        }
    }
    before.finish()
}

const fn is_thinking(block: &ContentBlock) -> bool {
    matches!(block, ContentBlock::Returned(_))
}

fn add(hasher: &mut DefaultHasher, part: &impl Serialize) {
    // These are plain data with string keys, which always serialize.
    serde_json::to_vec(part).unwrap_or_default().hash(hasher);
}

/// Collects the thinking blocks of one reply as they arrive.
#[derive(Debug, Default)]
pub(super) struct Collected {
    open: std::collections::BTreeMap<usize, Value>,
    blocks: Vec<Value>,
}

impl Collected {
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

    /// The block at `index` is whole.
    pub(super) fn end(&mut self, index: usize) {
        self.blocks.extend(self.open.remove(&index));
    }

    /// What to keep with the reply, once.
    pub(super) fn take(&mut self, after: u64) -> Option<ReasoningState> {
        state(std::mem::take(&mut self.blocks), after)
    }
}

/// The blocks of one reply as they are kept. `None` without any.
pub(super) fn state(blocks: Vec<Value>, after: u64) -> Option<ReasoningState> {
    let text: String = blocks
        .iter()
        .filter_map(|block| block["thinking"].as_str())
        .collect();
    (!blocks.is_empty()).then(|| {
        ReasoningState::new(ANTHROPIC_ORIGIN, blocks)
            .with_text(text)
            .following(after)
    })
}
