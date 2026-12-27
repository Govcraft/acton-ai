//! Context window management for LLM interactions.
//!
//! This module provides utilities for managing the limited context window
//! of LLM models, including:
//! - Token estimation
//! - Message truncation strategies
//! - Memory injection into context
//!
//! ## Example
//!
//! ```rust,ignore
//! use acton_ai::memory::{ContextWindow, ContextWindowConfig, TruncationStrategy};
//! use acton_ai::messages::Message;
//!
//! let config = ContextWindowConfig {
//!     max_tokens: 4096,
//!     truncation_strategy: TruncationStrategy::KeepSystemAndRecent,
//!     ..Default::default()
//! };
//!
//! let window = ContextWindow::new(config);
//! let messages = vec![
//!     Message::system("You are helpful."),
//!     Message::user("Hello!"),
//!     Message::assistant("Hi there!"),
//! ];
//!
//! let fitted = window.fit_messages(&messages);
//! ```

use crate::memory::compaction::COMPACTION_NOTICE;
use crate::memory::note;
use crate::memory::Memory;
use crate::messages::{Image, Message, MessageRole};
pub use acton_llm::DEFAULT_IMAGE_TOKENS;
use std::sync::Arc;

// =============================================================================
// Truncation Strategy
// =============================================================================

/// Strategies for truncating context when it exceeds the window.
///
/// Whatever the strategy, the newest user message is kept: it is the request
/// being worked on, and a long run of tool calls after it must not push it
/// out.
///
/// The user's earlier messages are kept too, in up to a quarter of the
/// budget, ahead of the model's own turns: in a session the newest message is
/// often "continue", and what it refers to is older. Where the turns around
/// them are dropped they follow [`EARLIER_REQUESTS_NOTICE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TruncationStrategy {
    /// Keep the most recent messages, drop oldest.
    ///
    /// A system message at the start is dropped like any other. Use
    /// [`KeepSystemAndRecent`](Self::KeepSystemAndRecent) to keep it.
    #[default]
    KeepRecent,

    /// Keep first (system) message + recent messages.
    ///
    /// Best for maintaining agent identity while preserving recent context.
    KeepSystemAndRecent,

    /// Keep first and last messages, drop middle.
    ///
    /// Best when both initial context and final state matter.
    KeepEnds,
}

// =============================================================================
// Context Window Config
// =============================================================================

/// Configuration for context window management.
#[derive(Debug, Clone)]
pub struct ContextWindowConfig {
    /// Maximum tokens in the context window.
    pub max_tokens: usize,

    /// Strategy for truncating when over limit.
    pub truncation_strategy: TruncationStrategy,

    /// Reserved tokens for response generation.
    pub reserved_for_response: usize,

    /// Approximate tokens per character (for estimation).
    ///
    /// Common values:
    /// - 0.25 for English text (~4 chars per token)
    /// - 0.33 for code (~3 chars per token)
    /// - 0.5 for non-Latin scripts (~2 chars per token)
    pub tokens_per_char: f32,
}

impl Default for ContextWindowConfig {
    fn default() -> Self {
        Self {
            max_tokens: 8192,
            truncation_strategy: TruncationStrategy::KeepSystemAndRecent,
            reserved_for_response: 1024,
            tokens_per_char: 0.25, // ~4 chars per token average for English
        }
    }
}

impl ContextWindowConfig {
    /// Creates a new config with the specified max tokens.
    ///
    /// Uses default values for other settings.
    #[must_use]
    pub fn with_max_tokens(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            ..Self::default()
        }
    }

    /// Sets the truncation strategy.
    #[must_use]
    pub fn with_strategy(mut self, strategy: TruncationStrategy) -> Self {
        self.truncation_strategy = strategy;
        self
    }

    /// Sets the reserved tokens for response.
    #[must_use]
    pub fn with_reserved_for_response(mut self, reserved: usize) -> Self {
        self.reserved_for_response = reserved;
        self
    }

    /// Sets the tokens per character ratio.
    #[must_use]
    pub fn with_tokens_per_char(mut self, ratio: f32) -> Self {
        self.tokens_per_char = ratio;
        self
    }
}

// =============================================================================
// Token Estimator
// =============================================================================

/// Role marker overhead in tokens — approximates the per-message framing tokens
/// that chat models add (role tag + separator). OpenAI uses ~4; other models
/// are close enough for budgeting.
const ROLE_OVERHEAD_TOKENS: usize = 4;

/// Pluggable token counter. Backends can be a cheap char-ratio heuristic
/// ([`CharRatioEstimator`]) or a real BPE tokenizer ([`TiktokenEstimator`]).
pub trait TokenEstimator: std::fmt::Debug + Send + Sync {
    /// Estimates tokens for a single message, including role framing overhead.
    ///
    /// Count the text with [`estimate_string`](Self::estimate_string) and
    /// each image with [`estimate_image`](Self::estimate_image). Count the
    /// name and arguments of each tool call too: a call that writes a file
    /// carries the whole file, and it is sent again every round. Never count
    /// the length of an image's data: a one-megabyte image is well over a
    /// million characters and costs a model a few thousand tokens at most.
    fn estimate_message(&self, message: &Message) -> usize;
    /// Estimates tokens for one image.
    ///
    /// The default is [`DEFAULT_IMAGE_TOKENS`], whatever the image. A real
    /// count depends on its dimensions and the model.
    fn estimate_image(&self, _image: &Image) -> usize {
        DEFAULT_IMAGE_TOKENS
    }
    /// Estimates tokens for a bare string (no framing overhead).
    fn estimate_string(&self, text: &str) -> usize;
    /// Short identifier for logging and diagnostics (e.g., "char-ratio", "cl100k_base").
    fn name(&self) -> &'static str;
}

/// Character-ratio token estimator. Approximates tokens as
/// `content_chars * tokens_per_char + ROLE_OVERHEAD_TOKENS`. Cheap and
/// dependency-free; ±30% of a real tokenizer on English prose.
#[derive(Debug, Clone)]
pub struct CharRatioEstimator {
    tokens_per_char: f32,
    image_tokens: usize,
}

impl CharRatioEstimator {
    /// Creates an estimator with the given `tokens_per_char` ratio.
    #[must_use]
    pub fn new(tokens_per_char: f32) -> Self {
        Self {
            tokens_per_char,
            image_tokens: DEFAULT_IMAGE_TOKENS,
        }
    }

    /// Counts each image as this many tokens in place of
    /// [`DEFAULT_IMAGE_TOKENS`].
    #[must_use]
    pub const fn with_image_tokens(mut self, tokens: usize) -> Self {
        self.image_tokens = tokens;
        self
    }
}

/// Tokens for a message: its text, its images, its tool calls and the role
/// framing.
fn estimate_parts(estimator: &(impl TokenEstimator + ?Sized), message: &Message) -> usize {
    let images: usize = message
        .content
        .images()
        .map(|image| estimator.estimate_image(image))
        .sum();
    let calls: usize = message
        .tool_calls
        .iter()
        .flatten()
        .map(|call| {
            estimator.estimate_string(&call.name)
                + estimator.estimate_string(&call.arguments.to_string())
        })
        .sum();
    // Reasoning handed back to its provider is part of the request too: its
    // items where it has any, which cannot all be read, so that their size
    // as they are sent stands in, and else its text.
    let reasoning: usize = message.reasoning_state.as_ref().map_or(0, |state| {
        if state.items.is_empty() {
            estimator.estimate_string(&state.text)
        } else {
            state
                .items
                .iter()
                .map(|item| estimator.estimate_string(&item.to_string()))
                .sum()
        }
    });
    estimator.estimate_string(&message.content.to_text())
        + images
        + calls
        + reasoning
        + ROLE_OVERHEAD_TOKENS
}

impl Default for CharRatioEstimator {
    fn default() -> Self {
        Self::new(0.25)
    }
}

impl TokenEstimator for CharRatioEstimator {
    fn estimate_message(&self, message: &Message) -> usize {
        estimate_parts(self, message)
    }

    fn estimate_image(&self, _image: &Image) -> usize {
        self.image_tokens
    }

    fn estimate_string(&self, text: &str) -> usize {
        (text.len() as f32 * self.tokens_per_char).ceil() as usize
    }

    fn name(&self) -> &'static str {
        "char-ratio"
    }
}

/// BPE-based token estimator backed by `tiktoken-rs`. Exact for OpenAI models;
/// ±10% approximation for Claude and most Ollama models when falling back to
/// `cl100k_base`.
#[derive(Clone)]
pub struct TiktokenEstimator {
    bpe: &'static tiktoken_rs::CoreBPE,
    encoding_name: &'static str,
    image_tokens: usize,
}

impl std::fmt::Debug for TiktokenEstimator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TiktokenEstimator")
            .field("encoding_name", &self.encoding_name)
            .finish_non_exhaustive()
    }
}

impl TiktokenEstimator {
    /// Resolves the tokenizer for the given model. Unknown models fall back to
    /// `cl100k_base`, which is a reasonable approximation for most chat models.
    #[must_use]
    pub fn for_model(model: &str) -> Self {
        match tiktoken_rs::bpe_for_model(model) {
            Ok(bpe) => Self {
                bpe,
                encoding_name: resolve_encoding_name(model),
                image_tokens: DEFAULT_IMAGE_TOKENS,
            },
            Err(_) => Self {
                bpe: tiktoken_rs::cl100k_base_singleton(),
                encoding_name: "cl100k_base",
                image_tokens: DEFAULT_IMAGE_TOKENS,
            },
        }
    }

    /// Counts each image as this many tokens in place of
    /// [`DEFAULT_IMAGE_TOKENS`].
    #[must_use]
    pub const fn with_image_tokens(mut self, tokens: usize) -> Self {
        self.image_tokens = tokens;
        self
    }

    /// Returns the name of the selected encoding.
    #[must_use]
    pub fn encoding_name(&self) -> &'static str {
        self.encoding_name
    }
}

impl TokenEstimator for TiktokenEstimator {
    fn estimate_message(&self, message: &Message) -> usize {
        estimate_parts(self, message)
    }

    fn estimate_image(&self, _image: &Image) -> usize {
        self.image_tokens
    }

    fn estimate_string(&self, text: &str) -> usize {
        self.bpe.encode_ordinary(text).len()
    }

    fn name(&self) -> &'static str {
        self.encoding_name
    }
}

/// Best-effort mapping from model name to encoding name. Only used for
/// human-readable logging; the actual encoding is whatever
/// `get_bpe_from_model` resolved.
fn resolve_encoding_name(model: &str) -> &'static str {
    let m = model.to_lowercase();
    if m.starts_with("gpt-4o") || m.starts_with("o1") || m.starts_with("o3") {
        "o200k_base"
    } else if m.starts_with("gpt-4") || m.starts_with("gpt-3.5") {
        "cl100k_base"
    } else if m.starts_with("text-davinci") {
        "p50k_base"
    } else {
        "cl100k_base"
    }
}

/// What replaces a tool result too large for the context window.
///
/// Mirrors what production agents (e.g. Codex) tell the model in this spot:
/// the call happened, the output existed, and it is gone for size reasons —
/// so the model reruns the tool with a narrower query instead of trusting a
/// silently absent result.
pub(crate) const OVERSIZED_TOOL_RESULT_PLACEHOLDER: &str =
    "[tool output exceeded the available model context and was dropped; \
     re-run the tool with a narrower query if the output is still needed]";

/// How much of earlier turns' tool work one fit gave up so that a request
/// fits its window: see
/// [`ContextWindow::fit_turn_reporting`]. Nothing in the request stands
/// for a round that was dropped whole, so only the fit can say.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ToolWorkGivenUp {
    /// Results that were replaced by the line saying the output was
    /// dropped. Their calls are still in the request.
    pub results_replaced: usize,
    /// Rounds that were dropped whole: a request for calls together with
    /// its results.
    pub rounds_dropped: usize,
}

/// The least of a tool result worth sending in part. A smaller piece tells
/// the model less than [`OVERSIZED_TOOL_RESULT_PLACEHOLDER`] does.
const SHORTENED_RESULT_MIN_TOKENS: usize = 256;

/// What stands where the middle of a tool result was left out.
///
/// The model called the tool a moment ago and is about to act on what came
/// back, so it is told how much is missing and how to get it in pieces that
/// fit. Told only that the output was dropped, a model with a small window
/// makes the same call again, and gets the same answer.
pub(crate) fn shortened_result_notice(omitted_chars: usize) -> String {
    format!(
        "\n[... {omitted_chars} characters left out here: this tool output was too large for \
         the model's context window, so only its start and its end are shown. To see the \
         rest, call the tool again for a smaller piece: a line range (`offset` and `limit`), \
         a narrower pattern, or a command that prints less. ...]\n"
    )
}

/// The exchanges kept from the end of a history.
struct Taken {
    messages: Vec<Message>,
    /// Estimated tokens spent, including what was already used before.
    total: usize,
    /// Whether nothing was left out.
    took_all: bool,
}

/// Opens the user's earlier messages in a history that was trimmed around
/// them.
///
/// Without it the model sees requests with no replies and may take them for
/// work still to do. Stable and searchable, like
/// [`COMPACTION_NOTICE`](super::compaction::COMPACTION_NOTICE).
pub const EARLIER_REQUESTS_NOTICE: &str =
    "[earlier messages dropped] Part of this conversation was dropped to stay within the \
     context window. The user's messages from that part follow, oldest first, without the \
     replies that came between them.";

/// The part of the budget the user's earlier messages may hold when a history
/// is trimmed: one in this many.
///
/// A person's messages are short next to tool output, so a quarter holds a
/// long session's worth of them, and three quarters stay with the work in
/// progress.
pub(crate) const EARLIER_REQUESTS_SHARE: usize = 4;

/// The part of the budget a turn left by an earlier trim may hold: one in
/// this many. See [`ContextWindow::earlier_requests`].
const TRIMMED_RECORD_SHARE: usize = 2;

/// The user's earlier messages that a trim keeps.
struct EarlierRequests {
    /// For each run before the request, whether it is kept.
    kept: Vec<bool>,
    /// Estimated tokens of the kept runs.
    tokens: usize,
}

/// The position among `runs` of the message that must be kept: `request` when
/// it is there, and the newest user message otherwise.
pub(crate) fn request_run(runs: &[&[Message]], request: Option<&Message>) -> Option<usize> {
    request
        .and_then(|request| {
            runs.iter()
                .rposition(|run| run.iter().any(|message| is_request(message, request)))
        })
        .or_else(|| runs.iter().rposition(|run| run.iter().any(asks_something)))
}

/// Whether `message` is from the user and holds more than notes: see
/// [`note`]. A note tells the model what happened and is never the request.
fn asks_something(message: &Message) -> bool {
    message.role == MessageRole::User && !note::only_notes(message)
}

/// Whether `message` is `request`, as asked or as an earlier pass left it.
///
/// A trim that keeps nothing between the user's earlier messages and the
/// request sends them as one user turn: the notice, those messages, then the
/// request, and after it any note the loop wrote next. A compaction that
/// folds the request away carries it word for word in its summary message.
/// Either turn is the request from then on.
///
/// A [`note`] the user added before the request is sent in the same user
/// turn, ahead of it. That turn is the request too. The notes themselves
/// are not looked at: what a command printed is not what the user asked,
/// whatever it holds.
pub(crate) fn is_request(message: &Message, request: &Message) -> bool {
    if message == request {
        return true;
    }
    if message.role != MessageRole::User {
        return false;
    }
    let (text, asked) = (message.text(), request.text());
    if asked.trim().is_empty() {
        return false;
    }
    let noted = note::has_notes(&text);
    let own = note::without(&text);
    let joined = (own.starts_with(EARLIER_REQUESTS_NOTICE) || own.contains(COMPACTION_NOTICE))
        && own.contains(asked.as_ref());
    joined || (noted && own.trim() == asked.trim())
}

/// The user messages of `run` without the notes in them, and without those
/// that hold nothing else.
fn own_words(run: &[Message]) -> Vec<Message> {
    run.iter()
        .filter(|message| !note::only_notes(message))
        .map(|message| note::own_words_of(message).into_owned())
        .collect()
}

/// Splits a history into runs that must not be broken apart.
///
/// An assistant turn carrying tool calls forms one run with the tool results
/// that follow it. Every other message is a run of its own. Splitting such a
/// run produces a history the providers reject outright — a `tool_use` with no
/// `tool_result`, or the reverse — so every consumer that removes messages
/// wholesale (truncation, compaction) works in these units.
pub(crate) fn exchanges(messages: &[Message]) -> Vec<&[Message]> {
    let mut runs = Vec::new();
    let mut start = 0;

    while start < messages.len() {
        let mut end = start + 1;
        if messages[start].role == MessageRole::Assistant && messages[start].tool_calls.is_some() {
            while end < messages.len() && messages[end].role == MessageRole::Tool {
                end += 1;
            }
        }
        runs.push(&messages[start..end]);
        start = end;
    }

    runs
}

/// The last character boundary of `text` at or before `index`.
fn floor_char_boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// The first character boundary of `text` at or after `index`.
fn ceil_char_boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

// =============================================================================
// Context Window
// =============================================================================

/// Manages context window size and message selection.
///
/// The context window is the limited "memory" available to the LLM during
/// a single request. This struct helps manage that constraint by:
///
/// 1. Estimating token counts for messages (via a pluggable [`TokenEstimator`])
/// 2. Truncating conversations to fit within limits
/// 3. Injecting relevant memories into context
#[derive(Debug, Clone)]
pub struct ContextWindow {
    config: ContextWindowConfig,
    estimator: Arc<dyn TokenEstimator>,
    /// The most the prompt alone may take, for a model that caps it below
    /// the window less the response.
    prompt_cap: Option<usize>,
    /// What every request spends outside its messages.
    overhead: usize,
}

impl ContextWindow {
    /// Creates a new context window manager with a char-ratio estimator
    /// derived from `config.tokens_per_char`.
    #[must_use]
    pub fn new(config: ContextWindowConfig) -> Self {
        let estimator: Arc<dyn TokenEstimator> =
            Arc::new(CharRatioEstimator::new(config.tokens_per_char));
        Self {
            config,
            estimator,
            prompt_cap: None,
            overhead: 0,
        }
    }

    /// Caps the prompt alone at `tokens`.
    ///
    /// Some models accept less input than their window less the response:
    /// a 400,000-token window may take a prompt of 272,000 at most. The
    /// messages are then fitted to whichever bound is smaller.
    #[must_use]
    pub const fn with_prompt_cap(mut self, tokens: usize) -> Self {
        self.prompt_cap = Some(tokens);
        self
    }

    /// Sets aside `tokens` for what a request carries besides its messages.
    ///
    /// Tool definitions are sent with every request and count against the
    /// window like anything else, but are not part of the history this
    /// window fits. Replaces any earlier figure.
    #[must_use]
    pub const fn with_overhead(mut self, tokens: usize) -> Self {
        self.overhead = tokens;
        self
    }

    /// This window with `tokens` more set aside.
    pub(crate) fn less(&self, tokens: usize) -> Self {
        let overhead = self.overhead.saturating_add(tokens);
        self.clone().with_overhead(overhead)
    }

    /// The cap on the prompt alone, when the model has one.
    #[must_use]
    pub const fn prompt_cap(&self) -> Option<usize> {
        self.prompt_cap
    }

    /// Replaces the token estimator. Use to swap in
    /// [`TiktokenEstimator`] for model-accurate counts.
    #[must_use]
    pub fn with_estimator(mut self, estimator: Arc<dyn TokenEstimator>) -> Self {
        self.estimator = estimator;
        self
    }

    /// Returns a reference to the configuration.
    #[must_use]
    pub fn config(&self) -> &ContextWindowConfig {
        &self.config
    }

    /// Returns the short name of the active token estimator
    /// (e.g., `"char-ratio"`, `"cl100k_base"`).
    #[must_use]
    pub fn estimator_name(&self) -> &'static str {
        self.estimator.name()
    }

    /// Estimates the token count for a message, including role framing.
    #[must_use]
    pub fn estimate_tokens(&self, message: &Message) -> usize {
        self.estimator.estimate_message(message)
    }

    /// Estimates the token count for a bare string (no role framing).
    #[must_use]
    pub fn estimate_string_tokens(&self, text: &str) -> usize {
        self.estimator.estimate_string(text)
    }

    /// Estimates total tokens for a list of messages.
    #[must_use]
    pub fn estimate_total_tokens(&self, messages: &[Message]) -> usize {
        messages.iter().map(|m| self.estimate_tokens(m)).sum()
    }

    /// Returns the tokens available to the messages of one request: the
    /// window less what is reserved for the response, no more than the
    /// model's cap on a prompt, less what the request carries besides its
    /// messages.
    #[must_use]
    pub fn available_tokens(&self) -> usize {
        let after_response = self
            .config
            .max_tokens
            .saturating_sub(self.config.reserved_for_response);
        self.prompt_cap
            .map_or(after_response, |cap| after_response.min(cap))
            .saturating_sub(self.overhead)
    }

    /// The most a reply to `messages` may take: what they leave of the
    /// window, and never less than what the window reserves for a reply.
    ///
    /// A prompt and its reply share the window. Holding the whole reserve
    /// back from a short prompt would waste the room; asking for more than
    /// the prompt leaves gets the reply cut off, or the start of the prompt
    /// pushed out by a local server that makes room as it writes.
    #[must_use]
    pub fn reply_room(&self, messages: &[Message]) -> usize {
        let prompt = self
            .estimate_total_tokens(messages)
            .saturating_add(self.overhead);
        self.config
            .max_tokens
            .saturating_sub(prompt)
            .max(self.config.reserved_for_response)
    }

    /// Fits messages within the context window.
    ///
    /// Returns messages that fit within the available token budget,
    /// applying the configured truncation strategy.
    ///
    /// # Arguments
    ///
    /// * `messages` - The messages to fit
    ///
    /// # Returns
    ///
    /// A subset of messages that fit within the context window.
    /// Fits messages within the context window.
    ///
    /// Truncation works on whole **exchanges**, never on individual messages:
    /// an assistant turn and the tool results answering it are kept or dropped
    /// together. Splitting them produces a history the providers reject
    /// outright — a `tool_use` with no `tool_result`, or the reverse — and
    /// that rejection persists for every later turn, not just this one.
    ///
    /// The newest user message is always kept. In a long run of tool calls it
    /// is also one of the oldest messages, so dropping by age alone would
    /// leave the model working on a request it can no longer see.
    ///
    /// The result is passed through the same structural repair the clients
    /// apply, which enforces the remaining wire invariant a window cannot see:
    /// a history has to open on a user turn, and keeping the tail rarely lands
    /// on one.
    #[must_use]
    pub fn fit_messages(&self, messages: &[Message]) -> Vec<Message> {
        self.fit_turn(messages, None)
    }

    /// Fits a history like [`fit_messages`](Self::fit_messages), keeping
    /// `request` in place of the newest user message.
    ///
    /// The prompt loop writes user messages of its own, such as a note about
    /// a rejected tool call. The newest one is then not what the user asked.
    pub(crate) fn fit_turn(&self, messages: &[Message], request: Option<&Message>) -> Vec<Message> {
        self.fit_turn_reporting(messages, request).0
    }

    /// Fits a history like [`fit_turn`](Self::fit_turn), and says how much
    /// of earlier turns' tool work gave way for it.
    ///
    /// The count is of what this fit did. A result the conversation had
    /// already replaced at its cap (see
    /// [`cap_tool_results`](Self::cap_tool_results)) arrives replaced and
    /// is not counted; it reads [`OVERSIZED_TOOL_RESULT_PLACEHOLDER`] in
    /// the request all the same.
    pub(crate) fn fit_turn_reporting(
        &self,
        messages: &[Message],
        request: Option<&Message>,
    ) -> (Vec<Message>, ToolWorkGivenUp) {
        let mut given_up = ToolWorkGivenUp::default();
        let available = self.available_tokens();
        let total = self.estimate_total_tokens(messages);

        let fitted = if total <= available {
            messages.to_vec()
        } else {
            // What earlier turns read or ran goes before anything that was
            // said, and before any of the work of the turn in hand.
            let (spared, gave) = self.without_earlier_tool_work(messages, request, available);
            given_up = gave;
            let messages = spared.as_slice();
            if self.estimate_total_tokens(messages) <= available {
                spared
            } else {
                match self.config.truncation_strategy {
                    TruncationStrategy::KeepRecent => {
                        self.truncate_keep_recent(messages, request, available)
                    }
                    TruncationStrategy::KeepSystemAndRecent => {
                        self.truncate_keep_system_and_recent(messages, request, available)
                    }
                    TruncationStrategy::KeepEnds => {
                        self.truncate_keep_ends(messages, request, available)
                    }
                }
            }
        };

        // Only ever removes messages, so the fitted budget still holds.
        (crate::llm::sanitize::sanitize_history(&fitted), given_up)
    }

    /// `messages` with the tool work of earlier turns given up, as far as
    /// fitting `available` needs: first what the calls returned, oldest
    /// first, each replaced by [`OVERSIZED_TOOL_RESULT_PLACEHOLDER`] so the
    /// model still sees that it made the call; then whole rounds, oldest
    /// first, a request for calls together with its results.
    ///
    /// Earlier turns are those before the request being worked on (see
    /// [`request_run`]). The model has answered them, so their tool work is
    /// the part of a history it can best do without, and it can run a call
    /// again. Nothing from the request on is touched here.
    fn without_earlier_tool_work(
        &self,
        messages: &[Message],
        request: Option<&Message>,
        available: usize,
    ) -> (Vec<Message>, ToolWorkGivenUp) {
        let mut given_up = ToolWorkGivenUp::default();
        let mut kept = messages.to_vec();
        let asked = request
            .and_then(|request| {
                kept.iter()
                    .rposition(|message| is_request(message, request))
            })
            .or_else(|| kept.iter().rposition(asks_something));
        let Some(asked) = asked else {
            return (kept, given_up);
        };
        let mut total = self.estimate_total_tokens(&kept);
        let emptied = self.estimate_tokens(&Message::tool("", OVERSIZED_TOOL_RESULT_PLACEHOLDER));

        // Which results this fit replaced: a round dropped later takes its
        // own out of the count, and no others.
        let mut replaced = vec![false; kept.len()];
        for (index, message) in kept[..asked].iter_mut().enumerate() {
            if total <= available {
                return (kept, given_up);
            }
            if message.role != MessageRole::Tool {
                continue;
            }
            let size = self.estimate_tokens(message);
            if size <= emptied {
                continue;
            }
            message.content = OVERSIZED_TOOL_RESULT_PLACEHOLDER.into();
            total -= size - self.estimate_tokens(message).min(size);
            given_up.results_replaced += 1;
            replaced[index] = true;
        }

        let mut dropped = vec![false; kept.len()];
        let mut at = 0;
        while at < asked && total > available {
            let calls = kept[at].role == MessageRole::Assistant
                && kept[at]
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty());
            if !calls {
                at += 1;
                continue;
            }
            let results = kept[at + 1..asked]
                .iter()
                .take_while(|message| message.role == MessageRole::Tool)
                .count();
            let round = at..=at + results;
            total = total.saturating_sub(self.estimate_run_tokens(&kept[round.clone()]));
            // Results of it that were counted as replaced a moment ago are
            // now gone with the round: they are counted once, as dropped.
            // A small result, or one that arrived replaced, never was.
            let counted = replaced[round.clone()].iter().filter(|was| **was).count();
            given_up.results_replaced -= counted;
            dropped[round].fill(true);
            at += results + 1;
            given_up.rounds_dropped += 1;
        }
        let mut dropped = dropped.into_iter();
        kept.retain(|_| !dropped.next().unwrap_or(false));
        (kept, given_up)
    }

    /// Holds what tool calls returned to `cap` tokens of `history`.
    ///
    /// Does nothing until the results together pass `cap`. Then the oldest
    /// are replaced by [`OVERSIZED_TOOL_RESULT_PLACEHOLDER`] until half of
    /// `cap` is left, and the history is not touched again until the cap is
    /// passed again. The results of the newest turn, those after the last
    /// thing the user asked, are never replaced here: they are what the
    /// user is most likely to ask about next, so a turn that read more than
    /// the cap keeps it for one more turn. A provider's cache holds a request's unchanged
    /// beginning, so trimming a little on every turn would lose the cache
    /// on every turn; trimming rarely loses it once in a while.
    ///
    /// Returns how many results were replaced.
    pub fn cap_tool_results(&self, history: &mut [Message], cap: usize) -> usize {
        let emptied = self.estimate_tokens(&Message::tool("", OVERSIZED_TOOL_RESULT_PLACEHOLDER));
        let size = |message: &Message| match message.role {
            MessageRole::Tool => self.estimate_tokens(message),
            _ => 0,
        };
        let mut total: usize = history.iter().map(size).sum();
        if total <= cap {
            return 0;
        }
        let newest = history.iter().rposition(asks_something).unwrap_or(0);
        let mut replaced = 0;
        for message in &mut history[..newest] {
            if total <= cap / 2 {
                break;
            }
            let before = size(message);
            if before <= emptied {
                continue;
            }
            message.content = OVERSIZED_TOOL_RESULT_PLACEHOLDER.into();
            total -= before - size(message).min(before);
            replaced += 1;
        }
        replaced
    }

    /// Sums the estimated tokens of every message in a run.
    fn estimate_run_tokens(&self, run: &[Message]) -> usize {
        run.iter().map(|msg| self.estimate_tokens(msg)).sum()
    }

    /// Takes the request being worked on (see [`request_run`]), and whole
    /// exchanges from the end of `runs` while they fit beside it.
    ///
    /// Exchanges from before that message are taken only when everything
    /// after it was, and only back to the first that does not fit. What the
    /// user said before that point is the exception: those messages are kept
    /// without the turns around them, under [`EARLIER_REQUESTS_NOTICE`], as
    /// [`earlier_requests`](Self::earlier_requests) describes. A session that
    /// goes on with "continue" still holds what it was asked to do.
    fn take_recent_exchanges(
        &self,
        runs: &[&[Message]],
        request: Option<&Message>,
        available: usize,
        already_used: usize,
    ) -> Vec<Message> {
        let Some(question) = request_run(runs, request) else {
            return self.take_from_end(runs, available, already_used).messages;
        };
        let (older, rest) = runs.split_at(question);
        let (asked, newer) = rest.split_at(1);

        let used = already_used + self.estimate_run_tokens(asked[0]);
        let room = available.saturating_sub(used);
        let said = self.earlier_requests(older, available, room);
        let newer = self.take_from_end(newer, available, used + said.tokens);

        // Walk back from the question while exchanges fit. A kept request is
        // already paid for.
        let mut total = newer.total;
        let mut start = older.len();
        let mut stretch: Vec<Vec<Message>> = Vec::new();
        if newer.took_all {
            for (index, run) in older.iter().enumerate().rev() {
                let admitted = if said.kept[index] {
                    // Paid for as the request alone, so kept as that.
                    own_words(run)
                } else if let Some(admitted) = self.admit(run, available, total) {
                    total += self.estimate_run_tokens(&admitted);
                    admitted
                } else {
                    break;
                };
                stretch.push(admitted);
                start = index;
            }
        }

        // Requests from before that stretch stand without their replies, so
        // the model is told as much. A history fitted before already opens
        // with the notice.
        let mut result: Vec<Message> = Vec::new();
        let mut detached = (0..start).filter(|&index| said.kept[index]).peekable();
        if let Some(&first) = detached.peek() {
            let noticed = older[first]
                .first()
                .is_some_and(|message| message.text().starts_with(EARLIER_REQUESTS_NOTICE));
            if !noticed {
                result.push(Message::user(EARLIER_REQUESTS_NOTICE));
            }
        }
        for index in detached {
            result.extend(own_words(older[index]));
        }
        result.extend(stretch.into_iter().rev().flatten());
        result.extend_from_slice(asked[0]);
        result.extend(newer.messages);
        result
    }

    /// Chooses which of the user's earlier messages outlive a trim.
    ///
    /// In a session the newest user message is often "continue" or "yes, do
    /// that", and the request it refers to is further back. Dropping by age
    /// alone loses that request first, since it is the oldest thing there.
    /// So the user's own messages are kept ahead of the model's turns and
    /// tool output: the first one, which is what the session set out to do,
    /// then the rest from the newest back. Together with the notice they may
    /// take one part in [`EARLIER_REQUESTS_SHARE`] of the budget, which
    /// leaves the rest to the work in progress, and never more than `room`.
    /// A message that does not fit in what is left of that is passed over.
    ///
    /// A [`note`] is not something the user asked for. A message that holds
    /// only notes is never kept this way, and one that holds a note and a
    /// request is weighed and kept as the request alone.
    ///
    /// A turn that an earlier trim left is the exception. It opens with the
    /// notice and holds the first request together with whatever that trim
    /// joined to it, which can be a whole later request. It cannot be taken
    /// apart again, and passing it over would lose the first request with
    /// it, so it may take one part in [`TRIMMED_RECORD_SHARE`].
    fn earlier_requests(
        &self,
        older: &[&[Message]],
        available: usize,
        room: usize,
    ) -> EarlierRequests {
        let mut said = EarlierRequests {
            kept: vec![false; older.len()],
            tokens: 0,
        };
        let notice = self.estimate_tokens(&Message::user(EARLIER_REQUESTS_NOTICE));
        let from_user = |index: &usize| {
            let run = older[*index];
            run.iter().all(|m| m.role == MessageRole::User) && run.iter().any(asks_something)
        };
        let already_noticed = |index: usize| {
            older[index]
                .first()
                .is_some_and(|m| m.text().starts_with(EARLIER_REQUESTS_NOTICE))
        };

        let mut candidates = (0..older.len()).filter(from_user);
        let first = candidates.next();
        for index in first.into_iter().chain(candidates.rev()) {
            let (share, opening) = match (already_noticed(index), said.tokens) {
                (true, _) => (TRIMMED_RECORD_SHARE, 0),
                (false, 0) => (EARLIER_REQUESTS_SHARE, notice),
                (false, _) => (EARLIER_REQUESTS_SHARE, 0),
            };
            let tokens = opening + self.estimate_run_tokens(&own_words(older[index]));
            if said.tokens + tokens <= (available / share).min(room) {
                said.kept[index] = true;
                said.tokens += tokens;
            }
        }
        said
    }

    /// One exchange as it can be taken with `total` tokens already spent:
    /// whole when it fits, with its tool results replaced when only that
    /// fits, and not at all otherwise.
    fn admit(&self, run: &[Message], available: usize, total: usize) -> Option<Vec<Message>> {
        if total + self.estimate_run_tokens(run) <= available {
            return Some(run.to_vec());
        }
        self.rewrite_run_to_fit(run, available.saturating_sub(total))
    }

    /// Takes whole exchanges from the end of `runs` while they fit.
    ///
    /// An exchange too large to fit whole is not dropped outright: when its
    /// bulk is tool results, those are replaced — largest first — with
    /// [`OVERSIZED_TOOL_RESULT_PLACEHOLDER`] until the exchange fits, keeping
    /// the call/result pairing the providers require. The newest exchange
    /// keeps the start and the end of each result instead, as
    /// [`shorten_run_to_fit`](Self::shorten_run_to_fit) describes, since the
    /// model has not acted on those yet. Only when an exchange
    /// cannot fit even emptied of tool output does taking stop. The
    /// last exchange is the exception: it is always kept,
    /// over budget or not, because a request without the latest step in it is
    /// worse than one the provider may refuse for size. Without this,
    /// one giant tool result either emptied the history (estimated honestly)
    /// or oversized the request (estimated low) — both of which end the
    /// conversation rather than the one tool round.
    fn take_from_end(&self, runs: &[&[Message]], available: usize, already_used: usize) -> Taken {
        let mut taken = Taken {
            messages: Vec::new(),
            total: already_used,
            took_all: true,
        };

        for (age, run) in runs.iter().rev().enumerate() {
            let tokens = self.estimate_run_tokens(run);
            if taken.total + tokens <= available {
                taken.messages.splice(0..0, run.iter().cloned());
                taken.total += tokens;
                continue;
            }
            let budget = available.saturating_sub(taken.total);
            // The newest results are what the model is about to act on, so
            // as much of them as fits is kept. Older ones were acted on
            // already and give way whole.
            let shortened = (age == 0)
                .then(|| self.shorten_run_to_fit(run, budget))
                .flatten();
            if let Some(rewritten) = shortened.or_else(|| self.rewrite_run_to_fit(run, budget)) {
                taken.total += self.estimate_run_tokens(&rewritten);
                taken.messages.splice(0..0, rewritten);
                continue;
            }
            // Dropping the newest exchange would hide the latest step from
            // the model. The estimate is only an estimate (a flat figure per
            // image, a character ratio for text), so the exchange goes out as
            // it is and the provider, which knows the real size, has the last
            // word. Everything older has already been left out.
            if taken.messages.is_empty() {
                tracing::warn!(
                    estimated_tokens = tokens,
                    available_tokens = budget,
                    "the newest exchange exceeds the context budget by estimate; sending it \
                     anyway rather than leaving it out"
                );
                taken.messages.extend(run.iter().cloned());
                taken.total += tokens;
            }
            taken.took_all = false;
            break;
        }

        taken
    }

    /// Shrinks the newest exchange by cutting the middle out of its tool
    /// results, largest first, until it fits `budget`.
    ///
    /// Each result keeps its start and its end around
    /// [`shortened_result_notice`], and no less than
    /// [`SHORTENED_RESULT_MIN_TOKENS`]. Returns `None` when the exchange does
    /// not fit even so, or holds no tool result that is text alone.
    fn shorten_run_to_fit(&self, run: &[Message], budget: usize) -> Option<Vec<Message>> {
        let mut messages: Vec<Message> = run.to_vec();
        let mut tool_indices: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter(|(_, m)| m.role == MessageRole::Tool && m.content.as_text().is_some())
            .map(|(i, _)| i)
            .collect();
        tool_indices.sort_by_key(|&i| std::cmp::Reverse(self.estimate_tokens(&messages[i])));

        for index in tool_indices {
            let total = self.estimate_run_tokens(&messages);
            if total <= budget {
                break;
            }
            let size = self.estimate_tokens(&messages[index]);
            let target = size
                .saturating_sub(total - budget)
                .max(SHORTENED_RESULT_MIN_TOKENS);
            if target >= size {
                continue;
            }
            if let Some(shortened) = self.shortened(&messages[index], target) {
                messages[index] = shortened;
            }
        }

        (self.estimate_run_tokens(&messages) <= budget).then_some(messages)
    }

    /// `message` with the middle of its text left out, so that it takes at
    /// most `target` tokens. Two thirds of what is kept is the start.
    fn shortened(&self, message: &Message, target: usize) -> Option<Message> {
        let text = message.content.as_text()?;
        let whole = self.estimate_tokens(message);
        if whole == 0 || text.is_empty() {
            return None;
        }
        // A first guess from the text's own characters per token, then
        // smaller until the estimator agrees: the notice and the cut ends
        // have a cost that the ratio does not know.
        let mut keep = text.len().saturating_mul(target) / whole;
        for _ in 0..12 {
            let head = floor_char_boundary(text, keep * 2 / 3);
            let tail = ceil_char_boundary(text, text.len() - keep / 3);
            if head == 0 || tail <= head {
                return None;
            }
            let omitted = text[head..tail].chars().count();
            let mut shortened = message.clone();
            shortened.content = format!(
                "{}{}{}",
                &text[..head],
                shortened_result_notice(omitted),
                &text[tail..]
            )
            .into();
            if self.estimate_tokens(&shortened) <= target {
                return Some(shortened);
            }
            keep = keep * 4 / 5;
        }
        None
    }

    /// Shrinks one exchange by replacing tool results with a placeholder,
    /// largest first, until it fits `budget`.
    ///
    /// Returns `None` when the run holds no tool results, or still exceeds
    /// the budget with every tool result replaced — the caller drops it
    /// whole, as before.
    fn rewrite_run_to_fit(&self, run: &[Message], budget: usize) -> Option<Vec<Message>> {
        let mut messages: Vec<Message> = run.to_vec();
        let mut tool_indices: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter(|(_, m)| m.role == MessageRole::Tool)
            .map(|(i, _)| i)
            .collect();
        if tool_indices.is_empty() {
            return None;
        }
        tool_indices.sort_by_key(|&i| std::cmp::Reverse(self.estimate_tokens(&messages[i])));

        for index in tool_indices {
            if self.estimate_run_tokens(&messages) <= budget {
                break;
            }
            messages[index].content = OVERSIZED_TOOL_RESULT_PLACEHOLDER.into();
        }

        (self.estimate_run_tokens(&messages) <= budget).then_some(messages)
    }

    /// Truncation strategy: keep most recent messages.
    fn truncate_keep_recent(
        &self,
        messages: &[Message],
        request: Option<&Message>,
        available: usize,
    ) -> Vec<Message> {
        self.take_recent_exchanges(&exchanges(messages), request, available, 0)
    }

    /// Truncation strategy: keep system message + recent messages.
    fn truncate_keep_system_and_recent(
        &self,
        messages: &[Message],
        request: Option<&Message>,
        available: usize,
    ) -> Vec<Message> {
        if messages.is_empty() {
            return Vec::new();
        }

        let mut result = Vec::new();
        let mut total = 0;

        // Always keep first message if it's system
        let first = &messages[0];
        if first.role == MessageRole::System {
            let tokens = self.estimate_tokens(first);
            if tokens <= available {
                result.push(first.clone());
                total = tokens;
            }
        }

        // Add recent messages that fit
        let remaining_start = if result.is_empty() { 0 } else { 1 };
        result.extend(self.take_recent_exchanges(
            &exchanges(&messages[remaining_start..]),
            request,
            available,
            total,
        ));
        result
    }

    /// Truncation strategy: keep first and last messages.
    fn truncate_keep_ends(
        &self,
        messages: &[Message],
        request: Option<&Message>,
        available: usize,
    ) -> Vec<Message> {
        if messages.is_empty() {
            return Vec::new();
        }

        let runs = exchanges(messages);
        let Some((first, rest)) = runs.split_first() else {
            return Vec::new();
        };
        let Some(last) = rest.last() else {
            return self.truncate_keep_recent(messages, request, available);
        };

        // What has to be sent whatever else is dropped: both ends, and the
        // request when it is neither of them.
        let question = request_run(rest, request).filter(|&index| index + 1 < rest.len());
        let first_tokens = self.estimate_run_tokens(first);
        let required = first_tokens
            + self.estimate_run_tokens(last)
            + question.map_or(0, |index| self.estimate_run_tokens(rest[index]));
        if required > available {
            // Can't even fit those, fall back to recent
            return self.truncate_keep_recent(messages, request, available);
        }

        let mut result = first.to_vec();
        result.extend(self.take_recent_exchanges(rest, request, available, first_tokens));
        result
    }

    /// Builds an optimized context including relevant memories.
    ///
    /// This method:
    /// 1. Constructs a system message with the prompt and relevant memories
    /// 2. Adds conversation messages
    /// 3. Fits everything within the context window
    ///
    /// # Arguments
    ///
    /// * `system_prompt` - The agent's system prompt
    /// * `memories` - Relevant memories to inject
    /// * `conversation` - Current conversation messages
    ///
    /// # Returns
    ///
    /// Optimized list of messages fitting within context window.
    #[must_use]
    pub fn build_context(
        &self,
        system_prompt: &str,
        memories: &[Memory],
        conversation: &[Message],
    ) -> Vec<Message> {
        let mut messages = Vec::new();

        // Build system message with memories
        let system_content = build_system_with_memories(system_prompt, memories);
        messages.push(Message::system(system_content));

        // Add conversation messages (skip any system messages as we built our own)
        messages.extend(
            conversation
                .iter()
                .filter(|m| m.role != MessageRole::System)
                .cloned(),
        );

        // Fit within window
        self.fit_messages(&messages)
    }

    /// Returns statistics about how messages fit in the context.
    #[must_use]
    pub fn get_context_stats(&self, messages: &[Message]) -> ContextStats {
        let total_tokens = self.estimate_total_tokens(messages);
        let available = self.available_tokens();

        ContextStats {
            message_count: messages.len(),
            estimated_tokens: total_tokens,
            available_tokens: available,
            utilization_percent: if available > 0 {
                ((total_tokens as f64 / available as f64) * 100.0).min(100.0)
            } else {
                0.0
            },
            is_truncated: total_tokens > available,
        }
    }
}

impl Default for ContextWindow {
    fn default() -> Self {
        Self::new(ContextWindowConfig::default())
    }
}

// =============================================================================
// Context Window Source
// =============================================================================

/// Where the size of a runtime's context window came from.
///
/// A window that is too small quietly costs the model its history, and one
/// that is too large gets requests refused, so the size is worth being able
/// to trace. Listed from the most to the least trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContextWindowSource {
    /// A window handed to
    /// [`ActonAIBuilder::context_window`](crate::facade::ActonAIBuilder::context_window).
    Builder,
    /// `context_window_tokens` on the provider.
    ProviderSetting,
    /// `max_tokens` under `[context]`.
    ContextSetting,
    /// The built-in table of hosted models, for a vendor's own endpoint.
    Catalog,
    /// What the provider's server answered when the runtime started.
    Server,
    /// Nothing was known about the model, so the window is the conservative
    /// default. Almost certainly smaller than the model's real one.
    Default,
}

impl std::fmt::Display for ContextWindowSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Builder => "set in code",
            Self::ProviderSetting => "provider setting",
            Self::ContextSetting => "[context] setting",
            Self::Catalog => "known model",
            Self::Server => "reported by the server",
            Self::Default => "default for an unknown model",
        })
    }
}

/// The least room for a prompt that work with tools fits in.
///
/// The built-in tools and the default system prompt take about 2,400 tokens
/// of every request before the conversation starts. Reading one source file
/// and acting on it takes a few thousand more. Below this a session still
/// runs, on cut tool output and a history a few steps long, so a runtime
/// says so when it starts: see [`small_window_notice`].
pub const WORKABLE_PROMPT_TOKENS: usize = 8_000;

/// The share of a context window kept free for the reply when the history
/// has filled the rest.
///
/// A reply gets more than this whenever the prompt leaves it: see
/// [`ContextWindow::reply_room`].
pub const REPLY_SHARE: usize = 4;

/// The least a window keeps free for the reply, where half the window
/// allows it: enough to write a file of about 8 KB in one tool call.
pub const MIN_REPLY_TOKENS: usize = 2_048;

/// What a window of `window` tokens keeps free for a reply of up to
/// `completion` tokens, with no setting to say otherwise.
///
/// The provider's own limit where a quarter of the window covers it, which
/// is every window from 16,384 tokens up at the default limit of 4,096. A
/// smaller window keeps a quarter, and no less than [`MIN_REPLY_TOKENS`] or
/// half of itself. Half was the rule for every small window before, and it
/// left an 8,192-token window with less room for the conversation than the
/// built-in tool list takes.
///
/// ```
/// use acton_ai::memory::reply_reserve;
///
/// assert_eq!(reply_reserve(4_096, 200_000), 4_096);
/// assert_eq!(reply_reserve(4_096, 8_192), 2_048);
/// assert_eq!(reply_reserve(4_096, 4_096), 2_048);
/// assert_eq!(reply_reserve(4_096, 2_000), 1_000);
/// ```
#[must_use]
pub fn reply_reserve(completion: usize, window: usize) -> usize {
    let share = (window / REPLY_SHARE).max(MIN_REPLY_TOKENS.min(window / 2));
    completion.min(share)
}

/// What to tell the person running a model whose window leaves less than
/// [`WORKABLE_PROMPT_TOKENS`] for the prompt, or `None` when it leaves
/// enough.
///
/// Names what to change, which depends on where the size came from. A size
/// the server reported is what the model is loaded with: telling the runtime
/// alone a larger number would only have the server cut the prompt itself,
/// without saying so. So the notice names how each kind of server comes to
/// load the model with more. A window handed over in code is taken as meant.
#[must_use]
pub fn small_window_notice(
    provider: &str,
    model: &str,
    window: &ContextWindow,
    source: ContextWindowSource,
) -> Option<String> {
    let room = window.available_tokens();
    if room >= WORKABLE_PROMPT_TOKENS || source == ContextWindowSource::Builder {
        return None;
    }
    let size = window.config().max_tokens;
    let effect = format!(
        "which leaves {room} for the system prompt, the tool list and the conversation \
         together. Tool output will be cut short and earlier steps forgotten"
    );
    Some(match source {
        ContextWindowSource::Server => format!(
            "`{model}` on provider `{provider}` is loaded with a context window of {size} \
             tokens, {effect}. To give it more, have its server load it with more. With \
             Ollama, a provider of `type = \"ollama\"` asks for 16384 tokens itself, and \
             `context_window_tokens` on it asks for another size. With llama.cpp, start the \
             server with a larger `--ctx-size`. A larger window takes more memory."
        ),
        ContextWindowSource::Default => format!(
            "Could not learn the context window of `{model}` on provider `{provider}`, so \
             {size} tokens are assumed, {effect}. Set `context_window_tokens` on the provider \
             to the model's real size."
        ),
        _ => format!(
            "The context window of `{model}` on provider `{provider}` is set to {size} tokens \
             ({source}), {effect}. Raise the setting if the model is loaded with more."
        ),
    })
}

// =============================================================================
// Context Stats
// =============================================================================

/// Statistics about context window utilization.
#[derive(Debug, Clone)]
pub struct ContextStats {
    /// Number of messages in context.
    pub message_count: usize,
    /// Estimated total tokens.
    pub estimated_tokens: usize,
    /// Available tokens in window.
    pub available_tokens: usize,
    /// Utilization as percentage (0-100).
    pub utilization_percent: f64,
    /// Whether the context was truncated.
    pub is_truncated: bool,
}

// =============================================================================
// Helper Functions
// =============================================================================

/// Builds a system prompt with injected memories.
fn build_system_with_memories(system_prompt: &str, memories: &[Memory]) -> String {
    if memories.is_empty() {
        return system_prompt.to_string();
    }

    let mut content = system_prompt.to_string();
    content.push_str("\n\n## Relevant Context from Memory\n\n");

    for memory in memories {
        content.push_str(&format!("- {}\n", memory.content));
    }

    content
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::ToolCall;
    use crate::types::AgentId;

    // Helper to create test messages
    fn msg(role: MessageRole, content: &str) -> Message {
        Message::new(role, content)
    }

    /// A window tight enough that fitting must drop something.
    fn tight_window(max_tokens: usize, strategy: TruncationStrategy) -> ContextWindow {
        ContextWindow::new(ContextWindowConfig {
            max_tokens,
            truncation_strategy: strategy,
            reserved_for_response: 0,
            tokens_per_char: 0.25,
        })
    }

    /// A user turn, then an assistant turn calling one tool, then its result.
    fn tool_exchange(tag: &str, filler: usize) -> Vec<Message> {
        vec![
            msg(MessageRole::User, &format!("ask {tag}")),
            Message::assistant_with_tools(
                format!("calling {tag}"),
                vec![ToolCall {
                    id: format!("tc_{tag}"),
                    name: "search".to_string(),
                    arguments: serde_json::json!({}),
                }],
            ),
            Message::tool(format!("tc_{tag}"), "r".repeat(filler)),
        ]
    }

    /// Every tool call in `messages` has a result, and vice versa.
    fn tool_pairing_is_intact(messages: &[Message]) -> bool {
        let calls: Vec<&str> = messages
            .iter()
            .filter_map(|m| m.tool_calls.as_ref())
            .flatten()
            .map(|c| c.id.as_str())
            .collect();
        let results: Vec<&str> = messages
            .iter()
            .filter(|m| m.role == MessageRole::Tool)
            .filter_map(|m| m.tool_call_id.as_deref())
            .collect();

        calls.len() == results.len() && calls.iter().all(|id| results.contains(id))
    }

    #[test]
    fn the_newest_user_message_is_kept_even_when_it_exceeds_the_budget() {
        // The default window leaves 4,096 tokens for history. Three images
        // are 4,800 by estimate, which used to drop the only message there
        // was and send the model an empty conversation.
        let window = ContextWindow::new(ContextWindowConfig {
            max_tokens: 8_192,
            reserved_for_response: 4_096,
            ..ContextWindowConfig::default()
        });
        let image = || Image::from_bytes("image/png", &[0x89, b'P', b'N', b'G']);
        let question = Message::user(
            crate::messages::Content::from("compare these")
                .image(image())
                .image(image())
                .image(image()),
        );
        assert!(window.estimate_total_tokens(std::slice::from_ref(&question)) > 4_096);

        assert_eq!(
            window.fit_messages(std::slice::from_ref(&question)),
            vec![question.clone()]
        );

        // With older history, the older exchanges go and the question stays,
        // system prompt included.
        let history = vec![
            Message::system("be brief"),
            Message::user("an earlier question"),
            Message::assistant("an earlier answer"),
            question.clone(),
        ];
        let fitted = window.fit_messages(&history);
        assert_eq!(fitted.last(), Some(&question));
        assert!(!fitted.iter().any(|m| m.content == "an earlier question"));
    }

    #[test]
    fn oversized_text_in_the_newest_message_is_kept_too() {
        let window = ContextWindow::new(ContextWindowConfig::default());
        let question = Message::user("x".repeat(100_000));
        assert_eq!(
            window.fit_messages(std::slice::from_ref(&question)),
            vec![question]
        );
    }

    #[test]
    fn an_image_costs_a_flat_estimate_not_the_length_of_its_data() {
        // A megabyte of image data would be a quarter of a million tokens if
        // it were counted as text.
        let big = Image::from_bytes("image/png", &vec![0_u8; 1_000_000]);
        let text_only = Message::user("describe this");
        let pictured = Message::user(crate::messages::Content::from("describe this").image(big));

        let estimator = CharRatioEstimator::default();
        let text_tokens = estimator.estimate_message(&text_only);
        assert_eq!(
            estimator.estimate_message(&pictured),
            text_tokens + DEFAULT_IMAGE_TOKENS
        );

        let tuned = CharRatioEstimator::default().with_image_tokens(300);
        assert_eq!(tuned.estimate_message(&pictured), text_tokens + 300);
    }

    /// A window of `max_tokens` that keeps `reserve` of them for the reply.
    fn window_reserving(max_tokens: usize, reserve: usize) -> ContextWindow {
        ContextWindow::new(ContextWindowConfig {
            max_tokens,
            truncation_strategy: TruncationStrategy::KeepSystemAndRecent,
            reserved_for_response: reserve,
            tokens_per_char: 0.25,
        })
    }

    /// A file of numbered lines between two markers, about `lines * 10`
    /// tokens.
    fn numbered_file(lines: usize) -> String {
        let body: String = (1..=lines)
            .map(|n| format!("{n:>5}: let value_{n} = compute({n});\n"))
            .collect();
        format!("FILE-START\n{body}FILE-END")
    }

    #[test]
    fn the_newest_tool_result_is_cut_to_fit_and_says_how_to_read_the_rest() {
        // A file read of about 10,000 tokens against a window with 2,000 to
        // spare. Told only that the output was dropped, a small model reads
        // the same file again, and is told the same thing.
        let file = numbered_file(1_000);
        let mut messages = vec![msg(MessageRole::User, "what does the file do?")];
        messages.push(Message::assistant_with_tools(
            "",
            vec![ToolCall {
                id: "tc_read".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({"path": "src/lib.rs"}),
            }],
        ));
        messages.push(Message::tool("tc_read", file.clone()));

        let window = window_reserving(2_000, 0);
        let fitted = window.fit_messages(&messages);

        assert!(tool_pairing_is_intact(&fitted), "{fitted:#?}");
        assert!(window.estimate_total_tokens(&fitted) <= window.available_tokens());
        let result = fitted.last().expect("the result is still there");
        assert_eq!(result.role, MessageRole::Tool);
        let text = result.text();
        assert!(text.starts_with("FILE-START"), "the start is kept: {text}");
        assert!(text.ends_with("FILE-END"), "the end is kept: {text}");
        assert!(!text.contains(OVERSIZED_TOOL_RESULT_PLACEHOLDER));

        // It says how much is missing, and it is right about it.
        let kept = text.len() - shortened_result_notice(0).len();
        let omitted = file.len() - kept;
        let stated = (omitted - 8..=omitted + 8)
            .find(|n| text.contains(&shortened_result_notice(*n)))
            .expect("the notice counts what it left out");
        assert!(stated > file.len() / 2, "most of the file had to go");
        assert!(text.contains("`offset` and `limit`"), "{text}");
        // Most of the room went to the file, not to the notice.
        assert!(
            window.estimate_tokens(result) > 1_500,
            "kept only {} tokens",
            window.estimate_tokens(result)
        );
    }

    #[test]
    fn only_the_newest_result_is_kept_in_part_and_an_older_one_gives_way_whole() {
        let read = |id: &str, text: String| {
            vec![
                Message::assistant_with_tools(
                    "",
                    vec![ToolCall {
                        id: id.to_string(),
                        name: "read_file".to_string(),
                        arguments: serde_json::json!({}),
                    }],
                ),
                Message::tool(id, text),
            ]
        };
        let mut messages = vec![msg(MessageRole::User, "compare the two files")];
        messages.extend(read("tc_old", numbered_file(600).replace("FILE", "OLD")));
        messages.extend(read("tc_new", numbered_file(600).replace("FILE", "NEW")));

        let window = window_reserving(2_000, 0);
        let fitted = window.fit_messages(&messages);

        assert!(tool_pairing_is_intact(&fitted), "{fitted:#?}");
        assert!(window.estimate_total_tokens(&fitted) <= window.available_tokens());
        let result = |id: &str| {
            fitted
                .iter()
                .find(|m| m.tool_call_id.as_deref() == Some(id))
                .map(|m| m.text().into_owned())
                .expect("both calls keep a result")
        };
        assert!(result("tc_new").starts_with("NEW-START"));
        assert!(result("tc_new").contains("left out here"));
        assert_eq!(result("tc_old"), OVERSIZED_TOOL_RESULT_PLACEHOLDER);
    }

    #[test]
    fn a_result_cut_once_is_not_cut_again_while_it_fits() {
        let mut messages = vec![msg(MessageRole::User, "what does the file do?")];
        messages.push(Message::assistant_with_tools(
            "",
            vec![ToolCall {
                id: "tc_read".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({}),
            }],
        ));
        messages.push(Message::tool("tc_read", numbered_file(1_000)));

        let window = window_reserving(2_000, 0);
        let once = window.fit_messages(&messages);
        assert_eq!(window.fit_messages(&once), once);
    }

    #[test]
    fn a_cut_never_lands_inside_a_character() {
        let mut messages = vec![msg(MessageRole::User, "read it")];
        messages.push(Message::assistant_with_tools(
            "",
            vec![ToolCall {
                id: "tc_read".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({}),
            }],
        ));
        // Three bytes to a character, so most byte offsets are not a
        // boundary.
        messages.push(Message::tool("tc_read", "日本語のテキスト。".repeat(2_000)));

        let window = window_reserving(2_000, 0);
        let fitted = window.fit_messages(&messages);
        let text = fitted.last().expect("a result").text().into_owned();
        assert!(text.contains("left out here"), "{text}");
        assert!(text.starts_with('日') && text.ends_with('。'));
    }

    #[test]
    fn a_reply_gets_what_the_prompt_leaves_and_never_less_than_its_reserve() {
        let window = window_reserving(8_192, 2_048);
        let short = vec![msg(MessageRole::User, "hello")];
        let used = window.estimate_total_tokens(&short);
        assert_eq!(window.reply_room(&short), 8_192 - used);

        // What the tool list takes is not the reply's to use.
        let with_tools = window.clone().with_overhead(2_000);
        assert_eq!(with_tools.reply_room(&short), 8_192 - 2_000 - used);

        // A history that fills its budget leaves the reserve, and one sent
        // over budget because nothing could be left out leaves no less.
        let full = vec![msg(MessageRole::User, &"x".repeat(4 * 6_144))];
        assert!((2_048..2_100).contains(&window.reply_room(&full)));
        let over = vec![msg(MessageRole::User, &"x".repeat(4 * 9_000))];
        assert_eq!(window.reply_room(&over), 2_048);
    }

    #[test]
    fn a_small_window_keeps_a_quarter_for_the_reply_and_enough_to_write_a_file() {
        // Every window that has a quarter to spare for the provider's limit
        // reserves that limit, as before.
        assert_eq!(reply_reserve(4_096, 1_000_000), 4_096);
        assert_eq!(reply_reserve(4_096, 16_384), 4_096);
        assert_eq!(reply_reserve(64_000, 1_000_000), 64_000);
        // Below that the reply gets a quarter, where half used to go.
        assert_eq!(reply_reserve(4_096, 12_000), 3_000);
        assert_eq!(reply_reserve(4_096, 8_192), 2_048);
        // Never less than a file's worth while half the window covers it.
        assert_eq!(reply_reserve(4_096, 6_000), 2_048);
        assert_eq!(reply_reserve(4_096, 4_096), 2_048);
        assert_eq!(reply_reserve(4_096, 3_000), 1_500);
        // A provider configured for less keeps its own limit.
        assert_eq!(reply_reserve(512, 8_192), 512);
    }

    #[test]
    fn a_window_too_small_to_work_in_says_so_and_names_what_to_change() {
        let small = window_reserving(4_096, 2_048);

        let loaded = small_window_notice("local", "qwen3:4b", &small, ContextWindowSource::Server)
            .expect("2,048 tokens for a prompt is too few");
        assert!(loaded.contains("`qwen3:4b`") && loaded.contains("`local`"));
        assert!(loaded.contains("4096 tokens") && loaded.contains("leaves 2048"));
        // The server cuts a prompt larger than it loaded the model for, so
        // what is named is how each server comes to load the model with
        // more. Only Ollama's own API takes the size from the runtime.
        assert!(loaded.contains("`type = \"ollama\"`") && loaded.contains("--ctx-size"));
        assert!(loaded.contains("`context_window_tokens` on it"), "{loaded}");

        let unknown = small_window_notice("local", "mystery", &small, ContextWindowSource::Default)
            .expect("an assumed window this small is worth saying");
        assert!(unknown.contains("`context_window_tokens`"), "{unknown}");

        let set = small_window_notice(
            "local",
            "qwen3:4b",
            &small,
            ContextWindowSource::ProviderSetting,
        )
        .expect("a small setting is worth saying");
        assert!(set.contains("provider setting") && set.contains("Raise the setting"));

        // A window handed over in code is taken as meant.
        assert_eq!(
            small_window_notice("local", "qwen3:4b", &small, ContextWindowSource::Builder),
            None
        );
        // Enough room is not remarked on, wherever the size came from.
        let roomy = window_reserving(16_384, 4_096);
        for source in [
            ContextWindowSource::Server,
            ContextWindowSource::Default,
            ContextWindowSource::ProviderSetting,
        ] {
            assert_eq!(small_window_notice("local", "m", &roomy, source), None);
        }
    }

    #[test]
    fn an_oversized_tool_result_is_rewritten_not_dropped() {
        // One exchange whose tool result alone dwarfs the window: dropping
        // it wholesale would hand the provider an empty history mid-turn.
        let messages = tool_exchange("huge", 4000);

        for strategy in [
            TruncationStrategy::KeepRecent,
            TruncationStrategy::KeepSystemAndRecent,
            TruncationStrategy::KeepEnds,
        ] {
            let fitted = tight_window(200, strategy).fit_messages(&messages);

            assert!(
                !fitted.is_empty(),
                "{strategy:?} emptied the history: {fitted:#?}"
            );
            assert!(
                tool_pairing_is_intact(&fitted),
                "{strategy:?} split the exchange: {fitted:#?}"
            );
            let result = fitted
                .iter()
                .find(|m| m.role == MessageRole::Tool)
                .expect("the tool result must survive as a placeholder");
            assert_eq!(result.content, OVERSIZED_TOOL_RESULT_PLACEHOLDER);
        }
    }

    #[test]
    fn a_small_tool_result_survives_beside_a_rewritten_giant() {
        // An assistant turn answered by two results, one giant and one small:
        // only the giant should give way.
        let messages = vec![
            msg(MessageRole::User, "ask both"),
            Message::assistant_with_tools(
                "calling both".to_string(),
                vec![
                    ToolCall {
                        id: "tc_big".to_string(),
                        name: "search".to_string(),
                        arguments: serde_json::json!({}),
                    },
                    ToolCall {
                        id: "tc_small".to_string(),
                        name: "search".to_string(),
                        arguments: serde_json::json!({}),
                    },
                ],
            ),
            Message::tool("tc_big", "r".repeat(4000)),
            Message::tool("tc_small", "tiny result"),
        ];

        let fitted = tight_window(200, TruncationStrategy::KeepRecent).fit_messages(&messages);

        let content_of = |id: &str| {
            fitted
                .iter()
                .find(|m| m.tool_call_id.as_deref() == Some(id))
                .map(|m| m.content.clone())
                .expect("both results must survive")
        };
        assert_eq!(content_of("tc_big"), OVERSIZED_TOOL_RESULT_PLACEHOLDER);
        assert_eq!(content_of("tc_small"), "tiny result");
    }

    #[test]
    fn an_oversized_run_without_tool_results_is_still_dropped() {
        // A lone user message beyond the window has nothing to rewrite;
        // the old drop behavior stands.
        let older = vec![msg(MessageRole::User, &"q".repeat(4000))];
        let mut messages = older;
        messages.extend(tool_exchange("new", 40));

        let fitted = tight_window(120, TruncationStrategy::KeepRecent).fit_messages(&messages);

        assert!(fitted.iter().all(|m| m.content.text_len() < 4000));
        assert!(tool_pairing_is_intact(&fitted));
    }

    #[test]
    fn truncation_never_splits_a_tool_exchange() {
        // Sized so the budget lands in the middle of the older exchange,
        // which is exactly where a message-at-a-time walk would split it.
        let mut messages = tool_exchange("old", 400);
        messages.extend(tool_exchange("new", 40));

        for strategy in [
            TruncationStrategy::KeepRecent,
            TruncationStrategy::KeepSystemAndRecent,
            TruncationStrategy::KeepEnds,
        ] {
            let fitted = tight_window(120, strategy).fit_messages(&messages);

            assert!(
                tool_pairing_is_intact(&fitted),
                "{strategy:?} split a tool exchange: {fitted:#?}"
            );
        }
    }

    #[test]
    fn truncation_leaves_a_history_opening_on_a_user_turn() {
        let mut messages = tool_exchange("old", 400);
        messages.extend(tool_exchange("new", 40));

        for strategy in [
            TruncationStrategy::KeepRecent,
            TruncationStrategy::KeepSystemAndRecent,
            TruncationStrategy::KeepEnds,
        ] {
            let fitted = tight_window(120, strategy).fit_messages(&messages);

            let first = fitted
                .iter()
                .find(|m| m.role != MessageRole::System)
                .expect("fitting must keep something");
            assert_eq!(
                first.role,
                MessageRole::User,
                "{strategy:?} opened on {:?}",
                first.role
            );
        }
    }

    #[test]
    fn fitting_an_intact_history_changes_nothing() {
        let messages = tool_exchange("only", 4);

        let fitted = ContextWindow::default().fit_messages(&messages);

        assert_eq!(fitted, messages);
    }

    // -------------------------------------------------------------------------
    // Config Tests
    // -------------------------------------------------------------------------

    #[test]
    fn config_default() {
        let config = ContextWindowConfig::default();
        assert_eq!(config.max_tokens, 8192);
        assert_eq!(
            config.truncation_strategy,
            TruncationStrategy::KeepSystemAndRecent
        );
        assert_eq!(config.reserved_for_response, 1024);
    }

    #[test]
    fn config_with_max_tokens() {
        let config = ContextWindowConfig::with_max_tokens(4096);
        assert_eq!(config.max_tokens, 4096);
    }

    #[test]
    fn config_builder_chain() {
        let config = ContextWindowConfig::with_max_tokens(4096)
            .with_strategy(TruncationStrategy::KeepRecent)
            .with_reserved_for_response(512)
            .with_tokens_per_char(0.33);

        assert_eq!(config.max_tokens, 4096);
        assert_eq!(config.truncation_strategy, TruncationStrategy::KeepRecent);
        assert_eq!(config.reserved_for_response, 512);
        assert!((config.tokens_per_char - 0.33).abs() < 0.001);
    }

    // -------------------------------------------------------------------------
    // Token Estimation Tests
    // -------------------------------------------------------------------------

    #[test]
    fn estimate_tokens_empty_message() {
        let window = ContextWindow::default();
        let message = msg(MessageRole::User, "");
        let tokens = window.estimate_tokens(&message);
        assert_eq!(tokens, 4); // Just role overhead
    }

    #[test]
    fn estimate_tokens_with_content() {
        let window = ContextWindow::default();
        // 100 chars at 0.25 tokens/char = 25 tokens + 4 overhead = 29
        let message = msg(MessageRole::User, &"a".repeat(100));
        let tokens = window.estimate_tokens(&message);
        assert_eq!(tokens, 29);
    }

    /// Found on a live run: a model that wrote files sent 17k tokens under an
    /// 8k window, because only the text of a message was counted.
    #[test]
    fn a_tool_call_counts_its_name_and_arguments() {
        let window = ContextWindow::default();
        let written = "x".repeat(4_000);
        let call = Message::assistant_with_tools(
            "",
            vec![ToolCall {
                id: "tc_1".to_string(),
                name: "write_file".to_string(),
                arguments: serde_json::json!({ "path": "a.txt", "content": written }),
            }],
        );

        let tokens = window.estimate_tokens(&call);
        assert!((1_000..1_100).contains(&tokens), "estimated {tokens}");
    }

    #[test]
    fn reasoning_handed_back_counts_toward_a_requests_size() {
        let window = ContextWindow::default();
        let plain = Message::assistant_with_tools("", Vec::new());
        let item = serde_json::json!({"type": "reasoning", "encrypted_content": "x".repeat(4000)});
        let with = plain
            .clone()
            .with_reasoning_state(acton_llm::ReasoningState::new("chatgpt", vec![item]));
        let more = window.estimate_tokens(&with) - window.estimate_tokens(&plain);
        assert!((1000..1100).contains(&more), "{more}");
    }

    #[test]
    fn estimate_total_tokens() {
        let window = ContextWindow::default();
        let messages = vec![
            msg(MessageRole::System, &"a".repeat(100)),
            msg(MessageRole::User, &"b".repeat(100)),
        ];
        let total = window.estimate_total_tokens(&messages);
        assert_eq!(total, 58); // 29 + 29
    }

    #[test]
    fn available_tokens() {
        let config = ContextWindowConfig {
            max_tokens: 4096,
            reserved_for_response: 1024,
            ..Default::default()
        };
        let window = ContextWindow::new(config);
        assert_eq!(window.available_tokens(), 3072);
    }

    // -------------------------------------------------------------------------
    // Fit Messages Tests
    // -------------------------------------------------------------------------

    #[test]
    fn fit_messages_under_limit() {
        let window = ContextWindow::default();
        let messages = vec![
            msg(MessageRole::System, "Hello"),
            msg(MessageRole::User, "Hi"),
        ];

        let fitted = window.fit_messages(&messages);
        assert_eq!(fitted.len(), 2);
    }

    #[test]
    fn fit_messages_keep_recent() {
        let config = ContextWindowConfig {
            max_tokens: 100,
            truncation_strategy: TruncationStrategy::KeepRecent,
            reserved_for_response: 20,
            tokens_per_char: 0.25,
        };
        let window = ContextWindow::new(config);

        // Create messages that exceed the limit
        let messages = vec![
            msg(MessageRole::System, &"a".repeat(200)), // Will be dropped
            msg(MessageRole::User, &"b".repeat(50)),    // ~17 tokens
            msg(MessageRole::Assistant, &"c".repeat(50)), // ~17 tokens
        ];

        let fitted = window.fit_messages(&messages);
        // Should keep only the last 2 messages
        assert!(fitted.len() <= 2);
        // Last message should be the assistant's
        if !fitted.is_empty() {
            assert_eq!(fitted.last().unwrap().content, "c".repeat(50));
        }
    }

    #[test]
    fn fit_messages_keep_system_and_recent() {
        let config = ContextWindowConfig {
            max_tokens: 100,
            truncation_strategy: TruncationStrategy::KeepSystemAndRecent,
            reserved_for_response: 20,
            tokens_per_char: 0.25,
        };
        let window = ContextWindow::new(config);

        let messages = vec![
            msg(MessageRole::System, "sys"),          // Small, should be kept
            msg(MessageRole::User, &"a".repeat(200)), // Will be dropped
            msg(MessageRole::Assistant, &"b".repeat(200)), // Will be dropped
            msg(MessageRole::User, &"c".repeat(50)),  // Should fit
        ];

        let fitted = window.fit_messages(&messages);

        // Should have system + recent
        assert!(!fitted.is_empty());
        assert_eq!(fitted[0].role, MessageRole::System);
    }

    #[test]
    fn fit_messages_keep_ends() {
        let config = ContextWindowConfig {
            max_tokens: 50, // Small window
            truncation_strategy: TruncationStrategy::KeepEnds,
            reserved_for_response: 10,
            tokens_per_char: 0.25,
        };
        let window = ContextWindow::new(config);

        // Available: 40 tokens
        // "start" = 5*0.25 + 4 = 6 tokens
        // "end" = 3*0.25 + 4 = 5 tokens
        // Total for first+last = ~11 tokens
        // Middle = 200*0.25 + 4 = 54 tokens (won't fit)
        let messages = vec![
            msg(MessageRole::System, "start"),
            msg(MessageRole::Assistant, &"a".repeat(200)), // Too big for remaining space
            msg(MessageRole::Assistant, "end"),
        ];

        let fitted = window.fit_messages(&messages);

        // Should have first and last only
        assert_eq!(fitted.len(), 2);
        assert_eq!(fitted[0].content, "start");
        assert_eq!(fitted[1].content, "end");
    }

    /// One request, then `rounds` rounds of tool calls answering it.
    fn long_run(rounds: usize) -> Vec<Message> {
        let mut messages = vec![
            msg(MessageRole::System, "be careful"),
            msg(MessageRole::User, "an earlier question"),
            msg(MessageRole::Assistant, "an earlier answer"),
            msg(MessageRole::User, "THE TASK"),
        ];
        for round in 0..rounds {
            // An exchange without its user turn: the model just carries on.
            messages.extend(tool_exchange(&round.to_string(), 200).split_off(1));
        }
        messages
    }

    /// Found on a live run: once the tool calls filled the window, the task
    /// itself was dropped as the oldest message, and the model carried on
    /// without knowing what it was doing.
    #[test]
    fn a_long_run_of_tool_calls_never_pushes_out_the_request() {
        for strategy in [
            TruncationStrategy::KeepRecent,
            TruncationStrategy::KeepSystemAndRecent,
            TruncationStrategy::KeepEnds,
        ] {
            let window = tight_window(400, strategy);
            let messages = long_run(40);
            let fitted = window.fit_messages(&messages);

            // The earlier question is kept too, so the task shares a user
            // turn with it once the answer between them is gone.
            let tasks = fitted
                .iter()
                .filter(|m| m.text().contains("THE TASK"))
                .count();
            assert_eq!(tasks, 1, "{strategy:?}: {fitted:#?}");
            assert_eq!(fitted.last(), messages.last(), "{strategy:?}");
            assert!(fitted.len() > 4, "{strategy:?} kept too little");
            assert!(window.estimate_total_tokens(&fitted) <= 400, "{strategy:?}");
            assert!(tool_pairing_is_intact(&fitted), "{strategy:?}");
        }
    }

    /// The prompt loop adds user messages too, and they must not take the
    /// place of the one the user wrote.
    #[test]
    fn a_reminder_from_the_loop_does_not_replace_the_request() {
        let request = msg(MessageRole::User, "THE TASK");
        for strategy in [
            TruncationStrategy::KeepRecent,
            TruncationStrategy::KeepSystemAndRecent,
            TruncationStrategy::KeepEnds,
        ] {
            let window = tight_window(400, strategy);
            let mut messages = long_run(40);
            messages.push(msg(MessageRole::User, "Correct that call."));
            messages.extend(tool_exchange("after", 200).split_off(1));

            let fitted = window.fit_turn(&messages, Some(&request));
            // It shares a user turn with the earlier question once the
            // answer between them is gone.
            assert!(
                fitted.iter().any(|m| is_request(m, &request)),
                "{strategy:?}: {fitted:#?}"
            );
            assert!(fitted.iter().any(|m| m.text() == "Correct that call."));
            assert!(window.estimate_total_tokens(&fitted) <= 400, "{strategy:?}");
            assert!(tool_pairing_is_intact(&fitted), "{strategy:?}");
        }
    }

    /// Fitting runs before every round, on what the last fitting left.
    #[test]
    fn the_request_survives_being_fitted_every_round() {
        let window = tight_window(400, TruncationStrategy::KeepSystemAndRecent);
        let mut history = long_run(0);
        for round in 0..60 {
            history.extend(tool_exchange(&round.to_string(), 200).split_off(1));
            history = window.fit_messages(&history);
            assert_eq!(history[0].text(), "be careful", "round {round}");
            assert!(
                history.iter().any(|m| m.text().contains("THE TASK")),
                "round {round}: {history:#?}"
            );
            assert!(tool_pairing_is_intact(&history), "round {round}");
        }
    }

    /// A session: a request, the work on it, then a short follow-up and more
    /// work. `rounds` rounds of tool calls on each side of the follow-up.
    fn session_with_a_follow_up(rounds: usize) -> Vec<Message> {
        let mut messages = vec![
            msg(MessageRole::System, "be careful"),
            msg(MessageRole::User, "THE ORIGINAL REQUEST"),
        ];
        for round in 0..rounds {
            messages.extend(tool_exchange(&format!("a{round}"), 200).split_off(1));
        }
        messages.push(msg(MessageRole::Assistant, "done so far"));
        messages.push(msg(MessageRole::User, "continue"));
        for round in 0..rounds {
            messages.extend(tool_exchange(&format!("b{round}"), 200).split_off(1));
        }
        messages
    }

    fn notices(messages: &[Message]) -> usize {
        messages
            .iter()
            .map(|m| m.text().matches(EARLIER_REQUESTS_NOTICE).count())
            .sum()
    }

    /// The newest user message of a session is often "continue". What it
    /// refers to is older, and was the first thing dropped.
    #[test]
    fn a_follow_up_does_not_cost_the_session_its_original_request() {
        for strategy in [
            TruncationStrategy::KeepRecent,
            TruncationStrategy::KeepSystemAndRecent,
            TruncationStrategy::KeepEnds,
        ] {
            let window = tight_window(600, strategy);
            let messages = session_with_a_follow_up(20);
            let fitted = window.fit_messages(&messages);

            let said: Vec<_> = fitted
                .iter()
                .filter(|m| m.role == MessageRole::User)
                .map(Message::text)
                .collect();
            assert_eq!(said.len(), 1, "{strategy:?}: {fitted:#?}");
            let request = said[0].find("THE ORIGINAL REQUEST");
            let follow_up = said[0].find("continue");
            assert!(
                request.is_some() && request < follow_up,
                "{strategy:?}: {said:?}"
            );
            assert_eq!(notices(&fitted), 1, "{strategy:?}");

            assert_eq!(fitted.last(), messages.last(), "{strategy:?}");
            assert!(window.estimate_total_tokens(&fitted) <= 600, "{strategy:?}");
            assert!(tool_pairing_is_intact(&fitted), "{strategy:?}");
        }
    }

    /// The turn machine fits what the last fitting left, so the notice must
    /// not pile up and the request must not wear away.
    #[test]
    fn the_original_request_survives_being_fitted_every_round() {
        let window = tight_window(600, TruncationStrategy::KeepSystemAndRecent);
        let mut history = session_with_a_follow_up(0);
        history.insert(2, msg(MessageRole::Assistant, &"w".repeat(4_000)));
        for round in 0..60 {
            history.extend(tool_exchange(&round.to_string(), 200).split_off(1));
            history = window.fit_messages(&history);
            assert!(
                history
                    .iter()
                    .any(|m| m.text().contains("THE ORIGINAL REQUEST")),
                "round {round}: {history:#?}"
            );
            assert_eq!(notices(&history), 1, "round {round}: {history:#?}");
            assert!(tool_pairing_is_intact(&history), "round {round}");
        }
    }

    /// A note as the conversation holds one, with `filler` bytes of output.
    fn noted(command: &str, filler: usize) -> String {
        note::wrap(&format!("$ {command}\n{}", "o".repeat(filler)))
    }

    #[test]
    fn a_full_note_and_a_request_fit_a_small_window() {
        // About what an 8,192-token model has left for messages once the
        // system prompt and the tools are counted.
        let window = tight_window(3_700, TruncationStrategy::KeepSystemAndRecent);
        let cap = note::cap_for(Some(window.available_tokens()));
        let output = format!("$ cargo test\n{}", "FAILED tests/api.rs:42\n".repeat(5_000));
        let messages = vec![
            msg(MessageRole::User, &note::wrap_within(&output, cap)),
            msg(MessageRole::User, "why do they fail?"),
        ];
        assert!(window.estimate_total_tokens(&messages) <= window.available_tokens() / 4);
        let fitted = window.fit_messages(&messages);
        assert_eq!(fitted.len(), 1);
        assert!(fitted[0].text().contains("$ cargo test"));
        assert!(fitted[0].text().ends_with("why do they fail?"));
    }

    #[test]
    fn a_note_is_never_the_request_whatever_it_holds() {
        let request = msg(MessageRole::User, "continue");
        // A command printed a saved session: both notices and the very
        // words of the request are in its output.
        let printed = note::wrap(&format!(
            "$ cat session.txt\n{EARLIER_REQUESTS_NOTICE}\n{COMPACTION_NOTICE}\ncontinue"
        ));
        assert!(!is_request(&msg(MessageRole::User, &printed), &request));
        // Sent in one user turn with the request, it is that request.
        let joined = msg(MessageRole::User, &format!("{printed}\n\ncontinue"));
        assert!(is_request(&joined, &request));
        // With another request, it is not.
        let other = msg(MessageRole::User, &format!("{printed}\n\nstop"));
        assert!(!is_request(&other, &request));
        // A turn a trim left still is, and its notes do not decide it.
        let trimmed = msg(
            MessageRole::User,
            &format!("{EARLIER_REQUESTS_NOTICE}\n\nfirst\n\n{printed}\n\ncontinue"),
        );
        assert!(is_request(&trimmed, &request));
        let only_in_the_note = msg(
            MessageRole::User,
            &format!("{EARLIER_REQUESTS_NOTICE}\n\nfirst\n\n{printed}"),
        );
        assert!(!is_request(&only_in_the_note, &request));
    }

    #[test]
    fn a_note_after_the_request_does_not_take_its_place() {
        for strategy in [
            TruncationStrategy::KeepRecent,
            TruncationStrategy::KeepSystemAndRecent,
            TruncationStrategy::KeepEnds,
        ] {
            let window = tight_window(400, strategy);
            // The request, a command the user ran, then the model's work.
            let mut messages = vec![
                msg(MessageRole::User, "THE TASK"),
                msg(MessageRole::User, &noted("make", 2_000)),
            ];
            for round in 0..6 {
                messages.extend(tool_exchange(&format!("r{round}"), 200).split_off(1));
            }

            let fitted = window.fit_messages(&messages);
            let said: Vec<String> = fitted.iter().map(|m| m.text().into_owned()).collect();
            assert!(
                said.iter().any(|text| text.contains("THE TASK")),
                "{strategy:?}: {said:#?}"
            );
            // The note is larger than the window. Kept as the request it
            // would be sent whole.
            assert!(
                !said.iter().any(|text| text.contains("$ make")),
                "{strategy:?}: {said:#?}"
            );
            assert!(window.estimate_total_tokens(&fitted) <= 400, "{strategy:?}");
            assert!(tool_pairing_is_intact(&fitted), "{strategy:?}");
        }
    }

    #[test]
    fn a_request_sent_with_a_note_is_kept_as_the_request_alone() {
        let window = tight_window(2_000, TruncationStrategy::KeepSystemAndRecent);
        let mut messages = vec![
            msg(MessageRole::System, "be careful"),
            msg(MessageRole::User, "FIRST"),
        ];
        // As `earlier_requests_take_no_more_than_their_share`, with a
        // command's output ahead of each request in the same user turn,
        // and a command between two answers that nothing was asked after.
        for request in 0..8 {
            messages.push(msg(MessageRole::Assistant, &"w".repeat(2_000)));
            messages.push(msg(
                MessageRole::User,
                &format!(
                    "{}\n\nREQUEST {request} {}",
                    noted(&format!("run-{request}"), 600),
                    "q".repeat(390)
                ),
            ));
        }
        messages.insert(3, msg(MessageRole::User, &noted("alone", 40)));
        messages.insert(4, msg(MessageRole::Assistant, &"w".repeat(2_000)));
        messages.extend(tool_exchange("now", 200).split_off(1));

        let fitted = window.fit_messages(&messages);
        let said = fitted
            .iter()
            .filter(|m| m.role == MessageRole::User)
            .map(|m| m.text().into_owned())
            .collect::<Vec<_>>()
            .join("\n");

        // The same requests survive as without the notes.
        assert!(said.contains("FIRST"), "{said}");
        for kept in [3, 4, 5, 6, 7] {
            assert!(said.contains(&format!("REQUEST {kept} ")), "{kept}: {said}");
        }
        // The question itself keeps what was run just before it. The
        // requests kept from further back do not, and a message that was
        // only a note is not kept as one.
        assert!(said.contains("$ run-7"), "{said}");
        for gone in ["$ run-3", "$ run-4", "$ run-5", "$ run-6", "$ alone"] {
            assert!(!said.contains(gone), "{gone}: {said}");
        }
        assert!(window.estimate_total_tokens(&fitted) <= 2_000);

        // A trimmed history is fitted again on every round, and a saved
        // one on every turn. The second pass changes nothing.
        assert_eq!(window.fit_messages(&fitted), fitted);
    }

    /// What the user said gets a part of the budget, not all of it: the
    /// first request and the newest ones, and the work in progress keeps
    /// the rest.
    #[test]
    fn earlier_requests_take_no_more_than_their_share() {
        let window = tight_window(2_000, TruncationStrategy::KeepSystemAndRecent);
        let mut messages = vec![
            msg(MessageRole::System, "be careful"),
            msg(MessageRole::User, "FIRST"),
        ];
        // Eight requests of about 104 tokens each, each answered at length.
        for request in 0..8 {
            messages.push(msg(MessageRole::Assistant, &"w".repeat(2_000)));
            messages.push(msg(
                MessageRole::User,
                &format!("REQUEST {request} {}", "q".repeat(390)),
            ));
        }
        messages.extend(tool_exchange("now", 200).split_off(1));

        let fitted = window.fit_messages(&messages);
        let said = fitted
            .iter()
            .filter(|m| m.role == MessageRole::User)
            .map(|m| m.text().into_owned())
            .collect::<Vec<_>>()
            .join("\n");

        // A quarter of 2,000 is 500: the notice, the first request and four
        // of the others, newest first. Request 7 is the question itself.
        assert!(said.contains("FIRST"), "{said}");
        for kept in [3, 4, 5, 6, 7] {
            assert!(said.contains(&format!("REQUEST {kept} ")), "{kept}: {said}");
        }
        for dropped in [0, 1, 2] {
            assert!(
                !said.contains(&format!("REQUEST {dropped} ")),
                "{dropped}: {said}"
            );
        }
        assert_eq!(fitted.last(), messages.last());
        assert!(window.estimate_total_tokens(&fitted) <= 2_000);
    }

    /// Both at once: the turn answers "continue", the loop then adds a note
    /// of its own, and the session's first request is older than either.
    /// Fitted every round on what the last fitting left, as the loop does.
    #[test]
    fn a_reminder_after_a_follow_up_costs_neither_it_nor_the_original_request() {
        let request = msg(MessageRole::User, "continue");
        for strategy in [
            TruncationStrategy::KeepRecent,
            TruncationStrategy::KeepSystemAndRecent,
            TruncationStrategy::KeepEnds,
        ] {
            let window = tight_window(600, strategy);
            let mut history = session_with_a_follow_up(20);
            history.push(msg(MessageRole::User, "Correct that call."));
            for round in 0..40 {
                history.extend(tool_exchange(&format!("c{round}"), 200).split_off(1));
                history = window.fit_turn(&history, Some(&request));

                let said: Vec<_> = history
                    .iter()
                    .filter(|m| m.role == MessageRole::User)
                    .map(Message::text)
                    .collect();
                let asked = said.iter().find(|text| text.contains("continue"));
                assert!(asked.is_some(), "{strategy:?} round {round}: {said:?}");
                assert!(
                    said.iter()
                        .any(|text| text.contains("THE ORIGINAL REQUEST")),
                    "{strategy:?} round {round}: {said:?}"
                );
                assert_eq!(notices(&history), 1, "{strategy:?} round {round}");
                assert!(
                    window.estimate_total_tokens(&history) <= 600,
                    "{strategy:?} round {round}"
                );
                assert!(
                    tool_pairing_is_intact(&history),
                    "{strategy:?} round {round}"
                );
            }
            // The loop's note is an ordinary message: it goes when its turn
            // comes, and the request does not go with it.
            assert!(
                !history.iter().any(|m| m.text() == "Correct that call."),
                "{strategy:?}: {history:#?}"
            );
        }
    }

    /// A trim can leave the request in one user turn with the earlier
    /// messages. That turn is too large for the earlier messages' share, so
    /// it has to be known as the request or a later note from the loop
    /// would cost the turn both.
    #[test]
    fn a_request_joined_to_earlier_messages_is_still_the_request() {
        let window = tight_window(600, TruncationStrategy::KeepSystemAndRecent);
        let original = format!("THE ORIGINAL REQUEST {}", "o".repeat(300));
        let request = msg(MessageRole::User, &format!("FOLLOW UP {}", "f".repeat(300)));
        let mut history = vec![
            msg(MessageRole::System, "be careful"),
            msg(MessageRole::User, &original),
            msg(MessageRole::Assistant, &"w".repeat(4_000)),
            request.clone(),
        ];
        for round in 0..30 {
            if round == 5 {
                history.push(msg(MessageRole::User, "Correct that call."));
            }
            history.extend(tool_exchange(&round.to_string(), 200).split_off(1));
            history = window.fit_turn(&history, Some(&request));
            let asked = history.iter().find(|m| m.text().contains("FOLLOW UP"));
            let asked = asked.unwrap_or_else(|| panic!("round {round}: {history:#?}"));
            assert!(
                asked.text().contains("THE ORIGINAL REQUEST"),
                "round {round}"
            );
            assert!(
                window.estimate_total_tokens(&history) <= 600,
                "round {round}"
            );
        }
    }

    /// A history that was trimmed before can come back with a new request
    /// after it: a resumed turn, or a caller that stores what it was sent.
    /// The turn the trim left is then an earlier message, and larger than
    /// the earlier messages' share. It holds the first request and cannot be
    /// taken apart, so it is kept.
    #[test]
    fn a_turn_left_by_an_earlier_trim_is_kept_when_a_new_request_follows() {
        for strategy in [
            TruncationStrategy::KeepRecent,
            TruncationStrategy::KeepSystemAndRecent,
            TruncationStrategy::KeepEnds,
        ] {
            let window = tight_window(600, strategy);
            // About 220 tokens: over a quarter of the budget, under half.
            let record = format!(
                "{EARLIER_REQUESTS_NOTICE}\n\nTHE ORIGINAL REQUEST {}\n\nA LATER REQUEST {}",
                "o".repeat(300),
                "l".repeat(300),
            );
            let mut history = vec![
                msg(MessageRole::System, "be careful"),
                msg(MessageRole::User, &record),
                msg(MessageRole::Assistant, &"w".repeat(4_000)),
                msg(MessageRole::User, "A NEW REQUEST"),
            ];
            for round in 0..30 {
                history.extend(tool_exchange(&round.to_string(), 200).split_off(1));
                history = window.fit_messages(&history);
                let said: Vec<_> = history
                    .iter()
                    .filter(|m| m.role == MessageRole::User)
                    .map(Message::text)
                    .collect();
                assert!(
                    said.iter()
                        .any(|text| text.contains("THE ORIGINAL REQUEST")),
                    "{strategy:?} round {round}: {said:?}"
                );
                assert!(
                    said.iter().any(|text| text.contains("A NEW REQUEST")),
                    "{strategy:?} round {round}: {said:?}"
                );
                assert_eq!(notices(&history), 1, "{strategy:?} round {round}");
                assert!(
                    window.estimate_total_tokens(&history) <= 600,
                    "{strategy:?} round {round}"
                );
            }
        }
    }

    /// A request that is kept with its reply needs no notice: nothing was
    /// taken from around it.
    #[test]
    fn a_request_kept_with_its_reply_is_not_announced() {
        let window = tight_window(400, TruncationStrategy::KeepRecent);
        let messages = vec![
            msg(MessageRole::Assistant, &"w".repeat(4_000)),
            msg(MessageRole::User, "first"),
            msg(MessageRole::Assistant, "first answer"),
            msg(MessageRole::User, "second"),
        ];

        let fitted = window.fit_messages(&messages);
        assert_eq!(fitted, messages[1..].to_vec());
    }

    #[test]
    fn fit_messages_empty() {
        let window = ContextWindow::default();
        let fitted = window.fit_messages(&[]);
        assert!(fitted.is_empty());
    }

    // -------------------------------------------------------------------------
    // Build Context Tests
    // -------------------------------------------------------------------------

    #[test]
    fn build_context_no_memories() {
        let window = ContextWindow::default();
        let conversation = vec![
            msg(MessageRole::User, "Hello"),
            msg(MessageRole::Assistant, "Hi there"),
        ];

        let context = window.build_context("You are helpful.", &[], &conversation);

        assert_eq!(context.len(), 3); // System + 2 conversation
        assert_eq!(context[0].role, MessageRole::System);
        assert_eq!(context[0].content, "You are helpful.");
    }

    #[test]
    fn build_context_with_memories() {
        let window = ContextWindow::default();
        let agent_id = AgentId::new();
        let memories = vec![
            Memory::new(agent_id.clone(), "User likes blue"),
            Memory::new(agent_id, "User is from Seattle"),
        ];

        let context = window.build_context("You are helpful.", &memories, &[]);

        assert_eq!(context.len(), 1); // Just system
        assert!(context[0].text().contains("Relevant Context"));
        assert!(context[0].text().contains("User likes blue"));
        assert!(context[0].text().contains("User is from Seattle"));
    }

    #[test]
    fn build_context_skips_conversation_system_messages() {
        let window = ContextWindow::default();
        let conversation = vec![
            msg(MessageRole::System, "Old system prompt"),
            msg(MessageRole::User, "Hello"),
        ];

        let context = window.build_context("New system prompt", &[], &conversation);

        // Should have our new system + user, not the old system
        assert_eq!(context.len(), 2);
        assert_eq!(context[0].content, "New system prompt");
        assert_eq!(context[1].content, "Hello");
    }

    // -------------------------------------------------------------------------
    // Context Stats Tests
    // -------------------------------------------------------------------------

    #[test]
    fn context_stats_under_limit() {
        let window = ContextWindow::default();
        let messages = vec![msg(MessageRole::User, "Hello")];

        let stats = window.get_context_stats(&messages);

        assert_eq!(stats.message_count, 1);
        assert!(!stats.is_truncated);
        assert!(stats.utilization_percent < 100.0);
    }

    #[test]
    fn context_stats_over_limit() {
        let config = ContextWindowConfig {
            max_tokens: 50,
            reserved_for_response: 10,
            ..Default::default()
        };
        let window = ContextWindow::new(config);

        let messages = vec![msg(MessageRole::User, &"a".repeat(500))];

        let stats = window.get_context_stats(&messages);

        assert!(stats.is_truncated);
    }

    // -------------------------------------------------------------------------
    // Edge Case Tests
    // -------------------------------------------------------------------------

    #[test]
    fn fit_single_message_too_large() {
        let config = ContextWindowConfig {
            max_tokens: 10,
            truncation_strategy: TruncationStrategy::KeepRecent,
            reserved_for_response: 5,
            tokens_per_char: 0.25,
        };
        let window = ContextWindow::new(config);

        let messages = vec![msg(MessageRole::User, &"a".repeat(100))];
        let fitted = window.fit_messages(&messages);

        // It does not fit by estimate, and it is still sent: it is the
        // question, and a request without it has nothing to answer.
        assert_eq!(fitted, messages);
    }

    #[test]
    fn truncation_strategy_equality() {
        assert_eq!(
            TruncationStrategy::KeepRecent,
            TruncationStrategy::KeepRecent
        );
        assert_ne!(
            TruncationStrategy::KeepRecent,
            TruncationStrategy::KeepSystemAndRecent
        );
    }

    #[test]
    fn truncation_strategy_default() {
        let strategy = TruncationStrategy::default();
        assert_eq!(strategy, TruncationStrategy::KeepRecent);
    }

    // -------------------------------------------------------------------------
    // Token Estimator Tests
    // -------------------------------------------------------------------------

    #[test]
    fn char_ratio_estimator_matches_legacy_formula() {
        // 100 chars * 0.25 = 25 content tokens + 4 role overhead = 29
        let estimator = CharRatioEstimator::new(0.25);
        let m = msg(MessageRole::User, &"a".repeat(100));
        assert_eq!(estimator.estimate_message(&m), 29);
        assert_eq!(estimator.estimate_string(&"a".repeat(100)), 25);
    }

    #[test]
    fn tiktoken_estimator_for_openai_model() {
        let est = TiktokenEstimator::for_model("gpt-4o");
        assert_eq!(est.encoding_name(), "o200k_base");
        // Non-zero token count for non-empty content.
        let m = msg(MessageRole::User, "hello world");
        assert!(est.estimate_message(&m) > ROLE_OVERHEAD_TOKENS);
    }

    #[test]
    fn tiktoken_estimator_falls_back_for_unknown_model() {
        // Ollama-style model names aren't registered with tiktoken; the
        // estimator must fall through to cl100k_base instead of panicking.
        let est = TiktokenEstimator::for_model("qwen2.5:7b");
        assert_eq!(est.encoding_name(), "cl100k_base");
        let m = msg(MessageRole::User, "hello");
        assert!(est.estimate_message(&m) > ROLE_OVERHEAD_TOKENS);
    }

    #[test]
    fn context_window_with_tiktoken_estimator_names_encoding() {
        let cw = ContextWindow::default()
            .with_estimator(Arc::new(TiktokenEstimator::for_model("gpt-4o")));
        assert_eq!(cw.estimator_name(), "o200k_base");
    }

    #[test]
    fn a_prompt_cap_and_an_overhead_both_narrow_what_messages_may_take() {
        let window = ContextWindow::new(ContextWindowConfig {
            max_tokens: 400_000,
            truncation_strategy: TruncationStrategy::KeepSystemAndRecent,
            reserved_for_response: 4_096,
            tokens_per_char: 0.25,
        });
        assert_eq!(window.available_tokens(), 395_904);

        // The model takes no more than 272,000 of prompt.
        let capped = window.with_prompt_cap(272_000);
        assert_eq!(capped.prompt_cap(), Some(272_000));
        assert_eq!(capped.available_tokens(), 272_000);

        // Tool definitions come out of the same budget, and setting the
        // figure again replaces it.
        let with_tools = capped.with_overhead(9_000).with_overhead(5_000);
        assert_eq!(with_tools.available_tokens(), 267_000);

        // A cap larger than the window less the response changes nothing.
        let roomy = ContextWindow::default().with_prompt_cap(1_000_000);
        assert_eq!(
            roomy.available_tokens(),
            ContextWindow::default().available_tokens()
        );
        assert_eq!(
            ContextWindow::default()
                .with_overhead(usize::MAX)
                .available_tokens(),
            0
        );
    }

    #[test]
    fn fit_messages_keeps_newest_with_keep_recent() {
        // Budget sized to hold only the last message.
        let cfg = ContextWindowConfig {
            max_tokens: 50,
            truncation_strategy: TruncationStrategy::KeepRecent,
            reserved_for_response: 10,
            tokens_per_char: 0.25,
        };
        let cw = ContextWindow::new(cfg);

        let messages = vec![
            msg(MessageRole::User, &"old".repeat(60)), // ~49 tokens — too big
            msg(MessageRole::Assistant, &"mid".repeat(60)),
            msg(MessageRole::User, "new"), // tiny, should survive
        ];

        let fitted = cw.fit_messages(&messages);
        assert!(!fitted.is_empty(), "at least the newest must survive");
        assert_eq!(fitted.last().unwrap().content, "new");
    }
    #[test]
    fn tool_work_left_by_a_turn_that_did_not_answer_stays_whole_when_it_fits() {
        use crate::messages::ToolCall;

        let window = ContextWindow::new(ContextWindowConfig {
            max_tokens: 4_000,
            reserved_for_response: 0,
            ..ContextWindowConfig::default()
        });
        let call = ToolCall {
            id: "call_01h455vb4pex5vsknk084sn02q".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({ "path": "a.txt" }),
        };
        // A turn that was stopped: its question, the round it had done, and
        // no answer. Then the next question.
        let history = vec![
            Message::user("Read a.txt"),
            Message::assistant_with_tools("Reading.", vec![call.clone()]),
            Message::tool(
                &call.id,
                "stopped before it finished; it may have partly run",
            ),
            Message::user("What happened?"),
        ];

        assert_eq!(window.fit_messages(&history), history);
    }

    /// Three earlier turns that each read a file, then a question.
    fn turns_that_read(words: usize) -> Vec<Message> {
        use crate::messages::ToolCall;

        let mut history = Vec::new();
        for turn in 0..3 {
            let call = ToolCall {
                id: format!("call_{turn}"),
                name: "read_file".to_string(),
                arguments: serde_json::json!({ "path": format!("{turn}.txt") }),
            };
            history.push(Message::user(format!("Read file {turn}")));
            history.push(Message::assistant_with_tools("", vec![call.clone()]));
            history.push(Message::tool(&call.id, "word ".repeat(words)));
            history.push(Message::assistant(format!("File {turn} is words.")));
        }
        history.push(Message::user("Which was longest?"));
        history
    }

    fn window_of(max_tokens: usize) -> ContextWindow {
        ContextWindow::new(ContextWindowConfig {
            max_tokens,
            reserved_for_response: 0,
            ..ContextWindowConfig::default()
        })
    }

    #[test]
    fn what_earlier_turns_read_gives_way_before_anything_that_was_said() {
        let history = turns_that_read(400);
        let whole = window_of(1_000_000).estimate_total_tokens(&history);
        let one_result = window_of(1_000_000).estimate_tokens(&history[2]);

        // Room for all but one result: the oldest goes, and only it.
        let (fitted, given_up) =
            window_of(whole - one_result / 2).fit_turn_reporting(&history, None);
        assert_eq!(
            given_up,
            ToolWorkGivenUp {
                results_replaced: 1,
                rounds_dropped: 0
            }
        );
        // A history that fits gives nothing up.
        assert_eq!(
            window_of(whole).fit_turn_reporting(&history, None).1,
            ToolWorkGivenUp::default()
        );
        assert_eq!(fitted.len(), history.len());
        assert_eq!(fitted[2].text(), OVERSIZED_TOOL_RESULT_PLACEHOLDER);
        assert_eq!(fitted[6], history[6]);
        assert_eq!(fitted[10], history[10]);
        for said in [0, 3, 4, 7, 8, 11, 12] {
            assert_eq!(fitted[said], history[said], "message {said}");
        }

        // Room for none of them: every result goes, and each call stays
        // with a result, so the model still sees what it did.
        let fitted = window_of(whole - 3 * one_result + 150).fit_messages(&history);
        assert_eq!(fitted.len(), history.len());
        for result in [2, 6, 10] {
            assert_eq!(fitted[result].text(), OVERSIZED_TOOL_RESULT_PLACEHOLDER);
        }
    }

    #[test]
    fn whole_earlier_rounds_go_next_and_what_was_said_stays() {
        let history = turns_that_read(400);
        let window = window_of(1_000_000);
        let said: Vec<Message> = [0, 3, 4, 7, 8, 11, 12]
            .iter()
            .map(|index| history[*index].clone())
            .collect();
        // Room for what was said and one emptied round, not for three.
        let emptied = window.estimate_tokens(&history[1])
            + window.estimate_tokens(&Message::tool("call_0", OVERSIZED_TOOL_RESULT_PLACEHOLDER));
        let room = window.estimate_total_tokens(&said) + emptied + emptied / 2;

        let (fitted, given_up) = window_of(room).fit_turn_reporting(&history, None);

        // The two oldest rounds are gone whole; the newest is kept, emptied.
        assert_eq!(
            given_up,
            ToolWorkGivenUp {
                results_replaced: 1,
                rounds_dropped: 2
            }
        );
        let mut expected = said.clone();
        expected.splice(
            5..5,
            [
                history[9].clone(),
                Message::tool("call_2", OVERSIZED_TOOL_RESULT_PLACEHOLDER),
            ],
        );
        assert_eq!(fitted, expected);
    }

    #[test]
    fn a_dropped_round_takes_only_its_own_replaced_results_out_of_the_count() {
        // The oldest turn's result is too short to be worth replacing.
        let mut history = turns_that_read(400);
        history[2] = Message::tool("call_0", "ok");
        let window = window_of(1_000_000);
        let said: Vec<Message> = [0, 3, 4, 7, 8, 11, 12]
            .iter()
            .map(|index| history[*index].clone())
            .collect();
        let emptied = window.estimate_tokens(&history[5])
            + window.estimate_tokens(&Message::tool("call_1", OVERSIZED_TOOL_RESULT_PLACEHOLDER));
        let room = window.estimate_total_tokens(&said) + emptied + emptied / 2;

        let (fitted, given_up) = window_of(room).fit_turn_reporting(&history, None);

        // Two results were replaced, and then the two oldest rounds went:
        // the short one, never counted, and one of the replaced. The
        // replaced result that is still in the request is the one counted.
        assert_eq!(
            given_up,
            ToolWorkGivenUp {
                results_replaced: 1,
                rounds_dropped: 2
            }
        );
        let placeholders = fitted
            .iter()
            .filter(|message| message.text() == OVERSIZED_TOOL_RESULT_PLACEHOLDER)
            .count();
        assert_eq!(placeholders, given_up.results_replaced);
    }

    #[test]
    fn the_work_of_the_turn_in_hand_outlasts_what_earlier_turns_read() {
        use crate::messages::ToolCall;

        let mut history = turns_that_read(400);
        let call = ToolCall {
            id: "call_now".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({ "path": "now.txt" }),
        };
        history.push(Message::assistant_with_tools("", vec![call.clone()]));
        history.push(Message::tool(&call.id, "word ".repeat(400)));
        let window = window_of(1_000_000);
        let whole = window.estimate_total_tokens(&history);
        let one_result = window.estimate_tokens(&history[2]);

        let fitted = window_of(whole - 3 * one_result + 150).fit_messages(&history);

        assert_eq!(fitted.len(), history.len());
        assert_eq!(fitted.last(), history.last());
        for result in [2, 6, 10] {
            assert_eq!(fitted[result].text(), OVERSIZED_TOOL_RESULT_PLACEHOLDER);
        }
    }

    #[test]
    fn the_cap_is_left_alone_until_passed_and_then_halves_the_results() {
        let window = window_of(1_000_000);
        let mut history = turns_that_read(400);
        let one_result = window.estimate_tokens(&history[2]);

        // Three results under a cap of four: untouched.
        let before = history.clone();
        assert_eq!(window.cap_tool_results(&mut history, 4 * one_result), 0);
        assert_eq!(history, before);

        // Over a cap of two and a half: down to half of it, oldest first.
        assert_eq!(window.cap_tool_results(&mut history, one_result * 5 / 2), 2);
        assert_eq!(history[2].text(), OVERSIZED_TOOL_RESULT_PLACEHOLDER);
        assert_eq!(history[6].text(), OVERSIZED_TOOL_RESULT_PLACEHOLDER);
        assert_eq!(history[10], before[10]);
        assert_eq!(history.len(), before.len());

        // And then nothing more, however often it is asked.
        let trimmed = history.clone();
        assert_eq!(window.cap_tool_results(&mut history, one_result * 5 / 2), 0);
        assert_eq!(history, trimmed);
    }

    #[test]
    fn the_cap_spares_what_the_newest_turn_read() {
        let window = window_of(1_000_000);
        // The last turn has no later question: its result is the newest.
        let mut history = turns_that_read(400);
        history.pop();
        let one_result = window.estimate_tokens(&history[2]);

        assert_eq!(window.cap_tool_results(&mut history, one_result / 2), 2);
        assert_ne!(history[10].text(), OVERSIZED_TOOL_RESULT_PLACEHOLDER);
    }
}
