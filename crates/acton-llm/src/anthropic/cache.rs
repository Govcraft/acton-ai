//! Where a request asks Anthropic to keep its prompt.
//!
//! Anthropic caches only what a request marks. A mark covers everything
//! before it, in the order tools, system prompt, messages, and is found
//! again only while every byte before it is the same. A request may carry
//! four marks, and this module uses all four:
//!
//! 1. The last tool. The tools come first, so they stay cached when the
//!    system prompt changes: at midnight, when the date in it does, or when
//!    a project's memory or its `AGENTS.md` was edited between two turns.
//! 2. The end of the system prompt, for the turns between such changes.
//! 3. The end of the request. The next round of a turn, and the next turn,
//!    start with all of it.
//! 4. The question before that. A cached prefix is looked for in the twenty
//!    blocks before a mark, so a long turn, or one whose tool output was cut
//!    before it was kept, would otherwise hide the prefix it began with.
//!
//! The marks go on the blocks themselves rather than in the single field
//! that lets the service place one, because Amazon Bedrock refuses that
//! field and because one mark can't tell the tools from the system prompt.
//!
//! Source: <https://platform.claude.com/docs/en/build-with-claude/prompt-caching>

use serde::{Deserialize, Serialize};

use super::{ApiContent, ApiMessage, ApiSystem, ContentBlock, MessagesRequest};

/// The mark itself. The service keeps what it covers for five minutes, and
/// for five more each time it is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum CacheControl {
    /// The one kind there is.
    Ephemeral,
}

/// Marks `request` for caching.
///
/// A request with no tools and no earlier answer in it is most likely sent
/// once: a summary, a single question, one case of an evaluation. Writing to
/// the cache costs more than plain input, so its message is left unmarked
/// and only the system prompt, which such requests often share, is kept.
///
/// A caller who sends a `cache_control` of their own in the request's extra
/// fields has decided this, and gets no marks beside it.
pub(super) fn mark(request: &mut MessagesRequest) {
    if request.extra_body.as_object().contains_key("cache_control") {
        return;
    }

    let has_tools = match request.tools.as_mut().and_then(|tools| tools.last_mut()) {
        Some(tool) => {
            tool.cache_control = Some(CacheControl::Ephemeral);
            true
        }
        None => false,
    };
    if let Some(system) = request.system.take() {
        request.system = Some(marked_system(system));
    }

    let answered = request
        .messages
        .iter()
        .any(|message| message.role == "assistant");
    if !has_tools && !answered {
        return;
    }
    // A mark can only stand on a block, and marks move from one request to
    // the next. Written as blocks throughout, a message looks the same
    // whether it holds one or not.
    for message in &mut request.messages {
        spell_as_block(message);
    }
    let Some((last, earlier)) = request.messages.split_last_mut() else {
        return;
    };
    mark_message(last);
    if let Some(question) = earlier.iter_mut().rev().find(|message| asks(message)) {
        mark_message(question);
    }
}

/// The system prompt as a marked block. The service refuses an empty block,
/// so a blank prompt stays as it was.
fn marked_system(system: ApiSystem) -> ApiSystem {
    match system {
        ApiSystem::Text(text) if !text.trim().is_empty() => {
            ApiSystem::Blocks(vec![ContentBlock::Text {
                text,
                cache_control: Some(CacheControl::Ephemeral),
            }])
        }
        other => other,
    }
}

/// Whether a message is what a person asked, rather than tool results.
fn asks(message: &ApiMessage) -> bool {
    message.role == "user"
        && match &message.content {
            ApiContent::Text(_) => true,
            ApiContent::Blocks(blocks) => blocks
                .iter()
                .any(|block| !matches!(block, ContentBlock::ToolResult { .. })),
        }
}

/// Writes a message's text as a block. The service refuses an empty block,
/// so blank text stays as it was.
fn spell_as_block(message: &mut ApiMessage) {
    if let ApiContent::Text(text) = &mut message.content {
        if !text.trim().is_empty() {
            message.content = ApiContent::Blocks(vec![ContentBlock::text(std::mem::take(text))]);
        }
    }
}

/// Marks the last block of a message that can carry a mark.
fn mark_message(message: &mut ApiMessage) {
    let ApiContent::Blocks(blocks) = &mut message.content else {
        return;
    };
    for block in blocks.iter_mut().rev() {
        let mark = match block {
            ContentBlock::Text { text, .. } if text.trim().is_empty() => continue,
            ContentBlock::Text { cache_control, .. }
            | ContentBlock::ToolUse { cache_control, .. }
            | ContentBlock::ToolResult { cache_control, .. }
            | ContentBlock::Image { cache_control, .. } => cache_control,
            // The service refuses a mark on thinking.
            ContentBlock::Returned(_) => continue,
        };
        *mark = Some(CacheControl::Ephemeral);
        return;
    }
}
