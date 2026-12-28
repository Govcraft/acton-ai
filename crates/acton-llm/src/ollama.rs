//! A client for Ollama's own API.
//!
//! Ollama also serves an OpenAI-compatible `/v1`, and
//! [`OpenAIClient`](crate::OpenAIClient) can talk to it. What `/v1` cannot do
//! is say how large a context window the model is loaded with: the model
//! gets the server's default, which is 4096 tokens on a machine with less
//! than 24 GiB of video memory. An agent's system prompt and tool list take
//! more than half of that. The server's own `/api/chat` takes the window as
//! `options.num_ctx` on each request, so this client speaks that.
//!
//! # The window
//!
//! [`LLMClient::settle_window`] chooses the window once, before the first
//! request, and every request then names it. A request that named another
//! would make the server load the model again.
//!
//! - A window the user set is asked for as it is. If the model cannot be
//!   loaded with it, that is an error, and nothing smaller is tried. A
//!   window written by hand as `options.num_ctx` in `extra_body` is one the
//!   user set.
//! - A model that is running, or that the server loads by default, with
//!   [`OLLAMA_WORKABLE_WINDOW`] tokens or more keeps what it has. Another
//!   program may be using it, and a person may have set it on the server.
//! - Otherwise [`OLLAMA_DEFAULT_WINDOW`] is asked for. If the model does not
//!   fit in memory with it, [`OLLAMA_WORKABLE_WINDOW`] is tried, and then the
//!   server's default stands.
//! - A model that Ollama runs on another machine, or any model at Ollama's
//!   hosted API, has the window it is given there. Nothing is asked for and
//!   nothing is loaded.
//!
//! The server does not report free memory, and may be another machine, so
//! the only way to learn whether a window fits is to load the model with it.

use crate::client::{
    ClientRequest, LLMClient, LLMClientResponse, LLMEventStream, LLMStreamEvent, WindowSettlement,
};
use crate::config::{ProviderConfig, ReasoningEffort, ResponseFormat};
use crate::content::ImageSource;
use crate::error::{BrokenCall, LLMError};
use crate::limits::{self, ModelLimits};
use crate::messages::{Message, MessageRole, StopReason, ToolCall, ToolChoice, Usage};
use crate::models::{not_listed, read_models, ListedModel, LIST_TIMEOUT};
use crate::transport::{no_response, not_read};
use crate::ExtraBody;
use async_trait::async_trait;
use futures::StreamExt;
use mti::prelude::*;
use reqwest::{Client, StatusCode};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// The context window asked for when the user set none and the server
/// would give the model less than [`OLLAMA_WORKABLE_WINDOW`].
///
/// An agent's system prompt and tool list take about 2,400 tokens before
/// the first message. 16,384 leaves about 10,000 for the work after the
/// reply's share. A 4-billion-parameter model takes about 1.8 GiB more
/// memory with it than with 4,096.
pub const OLLAMA_DEFAULT_WINDOW: usize = 16_384;

/// The smallest window an agent can do useful work in.
///
/// A model the server already gives this much is left as it is, and it is
/// the one smaller window tried when [`OLLAMA_DEFAULT_WINDOW`] does not fit.
pub const OLLAMA_WORKABLE_WINDOW: usize = 8_192;

/// The host of Ollama's hosted API.
const OLLAMA_HOSTED: &str = "ollama.com";

/// How long settling a window may take in all. Past it no further load is
/// started, and the window the model has by then stands.
const SETTLE_BUDGET: Duration = Duration::from_secs(70);

/// The least time worth starting another load with.
const LEAST_LOAD_TIME: Duration = Duration::from_secs(5);

/// What a tool message says when its result was an image and nothing else.
const IMAGE_ONLY_TOOL_RESULT: &str = "The tool returned an image. It follows in the next message.";

/// Client for Ollama's own API (`/api/chat`).
///
/// Build one with [`build_client`](crate::build_client) from
/// [`ProviderConfig::ollama`], or directly with [`OllamaClient::new`].
#[derive(Debug, Clone)]
pub struct OllamaClient {
    client: Client,
    /// How long a request may take, to the end of its answer.
    timeout: Duration,
    /// The server's address, with no path.
    root: String,
    api_key: Option<String>,
    model: String,
    max_tokens: u32,
    extra_body: ExtraBody,
}

// =============================================================================
// Wire types
// =============================================================================

/// One object of a reply: the whole reply, or one line of a stream.
#[derive(Debug, Default, Deserialize)]
struct ChatChunk {
    #[serde(default)]
    message: Option<ChunkMessage>,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    done_reason: Option<String>,
    #[serde(default)]
    prompt_eval_count: Option<u64>,
    #[serde(default)]
    eval_count: Option<u64>,
    /// A failure reported in place of a reply, which a stream can carry
    /// after its headers said 200.
    #[serde(default)]
    error: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChunkMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    thinking: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<WireToolCall>>,
}

#[derive(Debug, Deserialize)]
struct WireToolCall {
    #[serde(default)]
    id: Option<String>,
    function: WireFunction,
}

#[derive(Debug, Deserialize)]
struct WireFunction {
    name: String,
    #[serde(default)]
    arguments: Value,
}

impl ChatChunk {
    fn usage(&self) -> Usage {
        Usage {
            input_tokens: self.prompt_eval_count.unwrap_or_default(),
            output_tokens: self.eval_count.unwrap_or_default(),
            ..Usage::default()
        }
    }

    /// Why the reply ended. A reply that called a tool stopped to have it
    /// run, whatever the server calls that.
    fn stop_reason(&self, called_a_tool: bool) -> StopReason {
        if called_a_tool {
            return StopReason::ToolUse;
        }
        if self.reached_limit() {
            StopReason::MaxTokens
        } else {
            StopReason::EndTurn
        }
    }

    /// Whether the reply's token limit ended it.
    fn reached_limit(&self) -> bool {
        self.done_reason.as_deref() == Some("length")
    }
}

impl WireToolCall {
    /// The call as the rest of the crate knows it.
    ///
    /// Ollama sends the arguments as JSON, whole, in one object of a stream,
    /// so there are no fragments to put together. A server that sends them
    /// as a string of JSON is read too. The server names each call; one that
    /// does not gets a name here, since a result is matched to its call by
    /// it.
    fn into_tool_call(self) -> Result<ToolCall, BrokenCall> {
        let name = self.function.name;
        let arguments = match self.function.arguments {
            Value::Null => Value::Object(Map::new()),
            Value::String(raw) if raw.trim().is_empty() => Value::Object(Map::new()),
            Value::String(raw) => {
                serde_json::from_str(&raw).map_err(|why| BrokenCall::new(&name, &raw, why))?
            }
            arguments => arguments,
        };
        let id = self
            .id
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| "call".create_type_id::<V7>().to_string());
        Ok(ToolCall {
            id,
            name,
            arguments,
        })
    }
}

/// The message Ollama puts in an error body, `{"error": "..."}`.
fn error_message(body: &str) -> Option<String> {
    serde_json::from_str::<Value>(body)
        .ok()?
        .get("error")?
        .as_str()
        .map(str::to_string)
}

// =============================================================================
// Settling the window
// =============================================================================

/// No server answered: the connection failed or timed out.
#[derive(Debug)]
struct Unreachable;

/// A model as the server has it loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Loaded {
    /// The context window it is loaded with.
    context: usize,
    /// Whether part of it sits outside video memory though some of it is
    /// in. A model on a machine with no video card is not spilled: there is
    /// nowhere faster it could have been.
    spilled: bool,
}

/// Why a model is not known to be loaded as asked.
#[derive(Debug)]
enum NotLoaded {
    /// The server refused, and said why: usually that memory ran out.
    Refused(String),
    /// The server did not answer in time, or does not list the model.
    Unknown,
}

/// Reads how `model` is loaded from `GET /api/ps`.
fn loaded_in(running: &Value, model: &str) -> Option<Loaded> {
    let entry = running["models"].as_array()?.iter().find(|entry| {
        [&entry["name"], &entry["model"]]
            .iter()
            .filter_map(|name| name.as_str())
            .any(|name| limits::same_ollama_model(name, model))
    })?;
    let context = entry["context_length"]
        .as_u64()
        .and_then(|count| usize::try_from(count).ok())
        .filter(|&count| count > 0)?;
    let size = entry["size"].as_u64().unwrap_or_default();
    let in_video_memory = entry["size_vram"].as_u64().unwrap_or_default();
    Some(Loaded {
        context,
        spilled: in_video_memory > 0 && in_video_memory < size,
    })
}

/// The most tokens the model was trained to take, from `POST /api/show`:
/// `model_info["<architecture>.context_length"]`.
fn trained_context(shown: &Value) -> Option<usize> {
    shown["model_info"]
        .as_object()?
        .iter()
        .filter(|(key, _)| key.ends_with(".context_length"))
        .filter_map(|(_, value)| value.as_u64())
        .filter_map(|count| usize::try_from(count).ok())
        .find(|&count| count > 0)
}

/// Whether Ollama runs this model on another machine, from `POST /api/show`.
///
/// Such a model is not loaded here, and its window is set where it runs.
fn runs_remotely(shown: &Value) -> bool {
    ["remote_host", "remote_model"]
        .iter()
        .any(|key| shown[key].as_str().is_some_and(|value| !value.is_empty()))
}

impl OllamaClient {
    /// Creates a client for the Ollama server at `base_url`.
    ///
    /// The address is the server's, with no path: `http://localhost:11434`.
    /// A trailing `/v1` or `/api` is dropped, so an address written for the
    /// OpenAI-compatible endpoint works as it is.
    ///
    /// # Errors
    ///
    /// Returns `LLMError::network` if the HTTP client cannot be created.
    pub fn new(base_url: &str, config: &ProviderConfig) -> Result<Self, LLMError> {
        #[cfg(feature = "fips")]
        crate::ensure_fips()?;
        let client = Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|e| LLMError::network(format!("failed to create HTTP client: {e}")))?;
        let root = match crate::ProviderType::ollama_at(base_url) {
            crate::ProviderType::Ollama { base_url } => base_url,
            _ => base_url.to_string(),
        };
        Ok(Self {
            client,
            timeout: config.timeout,
            root,
            api_key: (!config.api_key.is_empty()).then(|| config.api_key.clone()),
            model: config.model.clone(),
            max_tokens: config.max_tokens,
            extra_body: config.extra_body.clone(),
        })
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}{path}", self.root)
    }

    fn authorized(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.api_key {
            Some(key) => request.header("Authorization", format!("Bearer {key}")),
            None => request,
        }
    }

    /// What to tell someone whose `type = "ollama"` points at a server that
    /// is not Ollama.
    fn not_ollama(&self) -> LLMError {
        LLMError::invalid_config(
            "type",
            format!(
                "the server at {root} does not answer Ollama's own API, which the \"ollama\" \
                 provider type speaks. For llama.cpp, LM Studio, vLLM or another \
                 OpenAI-compatible server, set `type = \"openai-compatible\"` and \
                 `base_url = \"{root}/v1\"` on the provider \
                 (`ProviderConfig::openai_compatible` in code)",
                root = self.root
            ),
        )
    }

    // -- asking the server about itself ------------------------------------

    /// Sends a question about the server or the model. `Err` when no server
    /// answered at all.
    async fn ask(
        &self,
        request: reqwest::RequestBuilder,
        timeout: Duration,
    ) -> Result<(StatusCode, String), Unreachable> {
        let response = self
            .authorized(request)
            .timeout(timeout)
            .send()
            .await
            .map_err(|_| Unreachable)?;
        let status = response.status();
        let body = response.text().await.map_err(|_| Unreachable)?;
        Ok((status, body))
    }

    /// Whether an Ollama server is at the address. `Err` when nothing is.
    async fn is_ollama(&self) -> Result<bool, Unreachable> {
        let (status, body) = self
            .ask(
                self.client.get(self.endpoint("/api/version")),
                limits::PROBE_TIMEOUT,
            )
            .await?;
        Ok(status.is_success()
            && serde_json::from_str::<Value>(&body)
                .is_ok_and(|answer| answer["version"].is_string()))
    }

    /// Asks the server for the models that were pulled.
    async fn fetch_models(&self) -> Result<Vec<ListedModel>, LLMError> {
        let response = self
            .authorized(self.client.get(self.endpoint("/api/tags")))
            .timeout(LIST_TIMEOUT)
            .send()
            .await
            .map_err(not_listed)?;
        if !response.status().is_success() {
            return Err(self.refusal(response).await);
        }
        read_models(response, "models", "name").await
    }

    /// How the model is loaded now, if it is.
    async fn running(&self) -> Option<Loaded> {
        let (status, body) = self
            .ask(
                self.client.get(self.endpoint("/api/ps")),
                limits::PROBE_TIMEOUT,
            )
            .await
            .ok()?;
        if !status.is_success() {
            return None;
        }
        loaded_in(&serde_json::from_str(&body).ok()?, &self.model)
    }

    /// Loads the model with `window`, or with the server's default, and
    /// reads back how it was loaded.
    ///
    /// A generate request with no prompt loads the model and returns.
    async fn load(&self, window: Option<usize>, timeout: Duration) -> Result<Loaded, NotLoaded> {
        let mut body = json!({ "model": self.model });
        if let Some(window) = window {
            body["options"] = json!({ "num_ctx": window });
        }
        let (status, answer) = self
            .ask(
                self.client.post(self.endpoint("/api/generate")).json(&body),
                timeout,
            )
            .await
            .map_err(|_| NotLoaded::Unknown)?;
        if !status.is_success() {
            // The server's reason is its runner's last output, which goes
            // on for lines. The first one says what went wrong.
            return Err(match error_message(&answer) {
                Some(why) => {
                    NotLoaded::Refused(why.lines().next().unwrap_or_default().trim().to_string())
                }
                None => NotLoaded::Unknown,
            });
        }
        self.running().await.ok_or(NotLoaded::Unknown)
    }

    /// Whether the address is Ollama's own hosted API, where every model
    /// runs with the largest window it takes and nothing is loaded by asking.
    fn is_hosted(&self) -> bool {
        limits::host_of(&self.root)
            .is_some_and(|host| host == OLLAMA_HOSTED || host.ends_with(".ollama.com"))
    }

    /// A context window written by hand, as `options.num_ctx` in the
    /// provider's `extra_body`.
    fn window_by_hand(&self) -> Option<usize> {
        let by_hand = self.extra_body.as_object().get("options")?.get("num_ctx")?;
        usize::try_from(by_hand.as_u64()?).ok()
    }

    /// Settles the window. See the [module documentation](self).
    async fn settle(&self, wanted: Option<usize>) -> Result<Option<WindowSettlement>, LLMError> {
        let started = Instant::now();
        // A window written by hand is a window the user set. Two that
        // differ cannot both be honoured, and choosing one silently would
        // leave the history trimmed to a size the model is not loaded with.
        let wanted = match (wanted, self.window_by_hand()) {
            (Some(set), Some(by_hand)) if set != by_hand => {
                return Err(LLMError::invalid_config(
                    "extra_body",
                    format!(
                        "`options.num_ctx` is {by_hand} and the provider's context window is \
                         set to {set}. Keep one of them: `context_window_tokens` is the \
                         setting that sizes both the model's window and the history sent to it"
                    ),
                ));
            }
            (set, by_hand) => set.or(by_hand),
        };
        match self.is_ollama().await {
            // Nothing is listening. The first request says so.
            Err(Unreachable) => return Ok(None),
            Ok(false) => return Err(self.not_ollama()),
            Ok(true) => {}
        }

        let named = json!({ "model": self.model });
        let Ok((status, shown)) = self
            .ask(
                self.client.post(self.endpoint("/api/show")).json(&named),
                limits::PROBE_TIMEOUT,
            )
            .await
        else {
            return Ok(None);
        };
        // A model the server does not have. The first request reports it,
        // in the server's own words.
        if !status.is_success() {
            return Ok(None);
        }
        let shown: Value = serde_json::from_str(&shown).unwrap_or_default();
        let trained = trained_context(&shown);
        let settled = self.settle_shown(wanted, &shown, trained, started).await?;
        Ok(settled.map(|settled| WindowSettlement {
            reasoning_efforts: crate::efforts_from_ollama_show(&shown),
            thinking: crate::thinking_from_ollama_show(&shown),
            ..settled
        }))
    }

    /// Settles the window of a model `/api/show` described as `shown`.
    async fn settle_shown(
        &self,
        wanted: Option<usize>,
        shown: &Value,
        trained: Option<usize>,
        started: Instant,
    ) -> Result<Option<WindowSettlement>, LLMError> {
        if runs_remotely(shown) || self.is_hosted() {
            return Ok(trained.map(|tokens| WindowSettlement::fixed(ModelLimits::new(tokens))));
        }
        if let Some(wanted) = wanted {
            return self.settle_on(wanted, trained).await.map(Some);
        }
        // A window the model's own Modelfile pins is a setting a person
        // made. It holds however the server is configured.
        if let Some(pinned) = limits::limits_from_ollama_show(shown) {
            return Ok(Some(WindowSettlement::per_request(pinned.context_tokens)));
        }
        Ok(self.settle_by_default(trained, started).await)
    }

    /// Loads the model with the window the user set, or says why not.
    async fn settle_on(
        &self,
        wanted: usize,
        trained: Option<usize>,
    ) -> Result<WindowSettlement, LLMError> {
        let model = &self.model;
        if let Some(most) = trained.filter(|&most| wanted > most) {
            return Err(LLMError::invalid_config(
                "context_window_tokens",
                format!(
                    "{model} takes at most {most} tokens, and a context window of {wanted} \
                     was asked for. Set {most} or less"
                ),
            ));
        }
        let loaded = match self.running().await {
            Some(now) if now.context == wanted => Ok(now),
            _ => self.load(Some(wanted), limits::MODEL_LOAD_TIMEOUT).await,
        };
        let settled = WindowSettlement::per_request(wanted);
        match loaded {
            Ok(loaded) if loaded.context == wanted => Ok(if loaded.spilled {
                settled.with_notice(format!(
                    "{model} does not fit in video memory with the {wanted}-token context \
                     window it was given, so part of it runs on the CPU, which is slower. A \
                     smaller `context_window_tokens` may fit"
                ))
            } else {
                settled
            }),
            Ok(loaded) => Err(LLMError::invalid_config(
                "context_window_tokens",
                format!(
                    "a context window of {wanted} tokens was asked for, and the server loaded \
                     {model} with {got}. Set {got} or less",
                    got = loaded.context
                ),
            )),
            Err(NotLoaded::Refused(why)) => Err(LLMError::invalid_config(
                "context_window_tokens",
                format!(
                    "{model} could not be loaded with a context window of {wanted} tokens: \
                     {why}. A larger window takes more memory. Set a smaller \
                     `context_window_tokens`, or remove it to get the largest of \
                     {OLLAMA_DEFAULT_WINDOW} and {OLLAMA_WORKABLE_WINDOW} that fits"
                ),
            )),
            // The server was slow, not unwilling. The window is the user's
            // to set, and the first request loads the model with it.
            Err(NotLoaded::Unknown) => Ok(settled),
        }
    }

    /// Chooses a window when the user set none.
    async fn settle_by_default(
        &self,
        trained: Option<usize>,
        started: Instant,
    ) -> Option<WindowSettlement> {
        let model = &self.model;
        let within = |tokens: usize| trained.map_or(tokens, |most| tokens.min(most));
        let time_left = || {
            let left = SETTLE_BUDGET.saturating_sub(started.elapsed());
            (left >= LEAST_LOAD_TIME).then(|| left.min(limits::MODEL_LOAD_TIMEOUT))
        };

        // What the model has now, or what the server gives it when asked
        // for nothing. Only a loaded model says.
        let given = match self.running().await {
            Some(now) => now,
            None => self.load(None, time_left()?).await.ok()?,
        };
        let keep = WindowSettlement::per_request(given.context);
        let larger = within(OLLAMA_DEFAULT_WINDOW);
        if given.context >= OLLAMA_WORKABLE_WINDOW || larger <= given.context {
            return Some(keep);
        }
        let choose = "Set `context_window_tokens` on the provider to choose a window yourself";
        let Some(time) = time_left() else {
            return Some(keep.with_notice(format!(
                "{model} took too long to load for a larger context window to be tried, so \
                 it keeps the server's {} tokens for now. The next start tries again. {choose}",
                given.context
            )));
        };

        let smaller = within(OLLAMA_WORKABLE_WINDOW);
        let try_smaller = smaller > given.context && smaller < larger;
        match self.load(Some(larger), time).await {
            // A spill the server's own default has too is not the window's
            // doing, and a smaller window would not undo it.
            Ok(loaded) if !loaded.spilled || given.spilled => {
                Some(WindowSettlement::per_request(loaded.context))
            }
            Ok(_) => {
                let in_video_memory = match time_left() {
                    Some(time) if try_smaller => self
                        .load(Some(smaller), time)
                        .await
                        .is_ok_and(|loaded| !loaded.spilled),
                    _ => false,
                };
                Some(if in_video_memory {
                    WindowSettlement::per_request(smaller).with_notice(format!(
                        "{model} does not fit in video memory with a {larger}-token context \
                         window, so it is loaded with {smaller}. {choose}"
                    ))
                } else {
                    // Slow with room to work beats fast with none.
                    WindowSettlement::per_request(larger).with_notice(format!(
                        "{model} does not fit in video memory with a {larger}-token context \
                         window, so part of it runs on the CPU, which is slower. No smaller \
                         window that is large enough to work in fits either. {choose}"
                    ))
                })
            }
            Err(NotLoaded::Refused(why)) => {
                let loaded = match time_left() {
                    Some(time) if try_smaller => self.load(Some(smaller), time).await.ok(),
                    _ => None,
                };
                Some(match loaded {
                    Some(loaded) => {
                        WindowSettlement::per_request(loaded.context).with_notice(format!(
                            "{model} could not be loaded with a {larger}-token context \
                             window ({why}), so it is loaded with {}. {choose}",
                            loaded.context
                        ))
                    }
                    None => keep.with_notice(format!(
                        "{model} could not be loaded with a context window larger than the \
                         server's {} tokens ({why}). {choose}",
                        given.context
                    )),
                })
            }
            Err(NotLoaded::Unknown) => Some(keep.with_notice(format!(
                "{model} took too long to load with a {larger}-token context window, so it \
                 keeps the server's {} tokens. {choose}",
                given.context
            ))),
        }
    }

    // -- requests ----------------------------------------------------------

    /// Converts the history to Ollama's messages.
    ///
    /// The history is structurally repaired first (see
    /// [`crate::sanitize_history`]). A tool message takes text only, so an
    /// image a tool returned is sent in a user message placed after the last
    /// result of that round, where the model sees it before it answers.
    fn convert_messages(messages: &[Message]) -> Result<Vec<Value>, LLMError> {
        let mut converted = Vec::with_capacity(messages.len());
        // The tool each call named, since a result has to say which tool it
        // is from.
        let mut called: HashMap<String, String> = HashMap::new();
        // Images from the tool results of the round being converted.
        let mut tool_images: Vec<String> = Vec::new();
        let mut tool_image_calls: Vec<String> = Vec::new();

        let flush =
            |converted: &mut Vec<Value>, images: &mut Vec<String>, calls: &mut Vec<String>| {
                if images.is_empty() {
                    return;
                }
                converted.push(json!({
                    "role": "user",
                    "content": format!(
                        "Images returned by tool calls, in order: {}.",
                        std::mem::take(calls).join(", ")
                    ),
                    "images": std::mem::take(images),
                }));
            };

        for message in &crate::sanitize::sanitize_history(messages) {
            if message.role != MessageRole::Tool {
                flush(&mut converted, &mut tool_images, &mut tool_image_calls);
            }
            let images = message
                .content
                .images()
                .map(|image| match &image.source {
                    ImageSource::Base64 { data, .. } => Ok(data.to_string()),
                    _ => Err(LLMError::invalid_request(
                        "Ollama takes an image as its bytes, not as an address. Read the \
                         image and send it as data",
                    )),
                })
                .collect::<Result<Vec<String>, LLMError>>()?;
            let text = message.content.to_text();

            converted.push(match message.role {
                MessageRole::System => json!({ "role": "system", "content": text }),
                MessageRole::User if images.is_empty() => {
                    json!({ "role": "user", "content": text })
                }
                MessageRole::User => {
                    json!({ "role": "user", "content": text, "images": images })
                }
                MessageRole::Assistant => {
                    let mut turn = json!({ "role": "assistant", "content": text });
                    if let Some(calls) = message.tool_calls.as_deref().filter(|c| !c.is_empty()) {
                        for call in calls {
                            called.insert(call.id.clone(), call.name.clone());
                        }
                        turn["tool_calls"] = calls
                            .iter()
                            .map(|call| {
                                json!({
                                    "id": call.id,
                                    "type": "function",
                                    "function": {
                                        "name": call.name,
                                        "arguments": call.arguments,
                                    },
                                })
                            })
                            .collect();
                    }
                    turn
                }
                MessageRole::Tool => {
                    let id = message.tool_call_id.clone().unwrap_or_default();
                    let only_an_image = !images.is_empty() && text.trim().is_empty();
                    if !images.is_empty() {
                        tool_image_calls.extend(std::iter::repeat_n(id.clone(), images.len()));
                        tool_images.extend(images);
                    }
                    let mut result = json!({
                        "role": "tool",
                        "content": if only_an_image {
                            IMAGE_ONLY_TOOL_RESULT
                        } else {
                            text.as_ref()
                        },
                        "tool_call_id": id,
                    });
                    if let Some(name) = called.get(&id) {
                        result["tool_name"] = json!(name);
                    }
                    result
                }
            });
        }
        flush(&mut converted, &mut tool_images, &mut tool_image_calls);
        Ok(converted)
    }

    /// The body of a chat request.
    ///
    /// Ollama has no setting for how a tool is chosen. `ToolChoice::None`
    /// offers no tools and `ToolChoice::Tool` offers only the one named,
    /// which is as near as it comes. `ToolChoice::Any` offers them all and
    /// cannot make the model call one.
    fn chat_body(&self, request: ClientRequest<'_>, stream: bool) -> Result<Value, LLMError> {
        let reply_limit = request.reply_limit(self.max_tokens);
        let ClientRequest {
            messages,
            tools,
            sampling,
            tool_choice,
            context_window,
            reasoning_efforts,
            ..
        } = request;
        crate::validate_images(messages)?;
        // Ollama takes a level the model lacks, uses the model's default
        // and says nothing.
        if let (Some(levels), Some(effort)) = (
            reasoning_efforts,
            sampling.and_then(|sampling| sampling.reasoning_effort),
        ) {
            crate::check_effort(&self.model, levels, effort)?;
        }

        // The user's own fields first: a typed setting replaces the same
        // field written by hand.
        let mut body = self.extra_body.for_request(sampling).as_object().clone();
        let mut options = match body.remove("options") {
            Some(Value::Object(theirs)) => theirs,
            _ => Map::new(),
        };

        if let Some(window) = context_window {
            options.insert("num_ctx".to_string(), json!(window));
        }
        options.insert("num_predict".to_string(), json!(reply_limit));
        if let Some(sampling) = sampling {
            let set = [
                ("temperature", sampling.temperature.map(Value::from)),
                ("top_p", sampling.top_p.map(Value::from)),
                ("top_k", sampling.top_k.map(Value::from)),
                (
                    "frequency_penalty",
                    sampling.frequency_penalty.map(Value::from),
                ),
                (
                    "presence_penalty",
                    sampling.presence_penalty.map(Value::from),
                ),
                ("seed", sampling.seed.map(Value::from)),
                ("stop", sampling.stop_sequences.clone().map(Value::from)),
            ];
            for (name, value) in set {
                if let Some(value) = value {
                    options.insert(name.to_string(), value);
                }
            }
            if let Some(effort) = sampling.reasoning_effort {
                body.insert("think".to_string(), think(effort));
            }
            if let Some(ResponseFormat::JsonSchema { json_schema }) = &sampling.response_format {
                body.insert("format".to_string(), json_schema.schema.clone());
            }
        }

        let offered: Vec<Value> = tools
            .unwrap_or_default()
            .iter()
            .filter(|tool| match tool_choice {
                Some(ToolChoice::None) => false,
                Some(ToolChoice::Tool(name)) => &tool.name == name,
                _ => true,
            })
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                })
            })
            .collect();
        if !offered.is_empty() {
            body.insert("tools".to_string(), Value::Array(offered));
        }

        body.insert("model".to_string(), json!(self.model));
        body.insert(
            "messages".to_string(),
            Value::Array(Self::convert_messages(messages)?),
        );
        body.insert("stream".to_string(), json!(stream));
        body.insert("options".to_string(), Value::Object(options));
        Ok(Value::Object(body))
    }

    /// Sends a chat request and returns the response once its status is
    /// known to be a success.
    async fn dispatch(
        &self,
        request: ClientRequest<'_>,
        stream: bool,
    ) -> Result<reqwest::Response, LLMError> {
        let body = self.chat_body(request, stream)?;
        let response = self
            .authorized(self.client.post(self.endpoint("/api/chat")).json(&body))
            .send()
            .await
            .map_err(|e| no_response(&e, self.timeout))?;
        if response.status().is_success() {
            return Ok(response);
        }
        Err(self.refusal(response).await)
    }

    /// Turns a failed response into the error to report.
    async fn refusal(&self, response: reqwest::Response) -> LLMError {
        let status = response.status();
        if status == StatusCode::TOO_MANY_REQUESTS {
            let retry_after = response
                .headers()
                .get("retry-after")
                .and_then(|value| value.to_str().ok())
                .and_then(|seconds| seconds.parse::<u64>().ok())
                .unwrap_or(60);
            return LLMError::rate_limited(Duration::from_secs(retry_after));
        }
        let body = response.text().await.unwrap_or_default();
        let body = crate::openai::without_key(&body, self.api_key.as_deref());
        let said = error_message(&body);
        match (status, said) {
            (StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN, said) => {
                LLMError::authentication_failed(said.unwrap_or_else(|| body.into_owned()))
            }
            // Ollama answers everything it refuses with `{"error": ...}`. A
            // 404 or 405 with anything else is another kind of server.
            (StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED, None) => self.not_ollama(),
            (StatusCode::BAD_REQUEST, Some(said)) => LLMError::invalid_request(said),
            (status, said) => LLMError::api_error(
                status.as_u16(),
                said.unwrap_or_else(|| {
                    if body.trim().is_empty() {
                        status
                            .canonical_reason()
                            .unwrap_or("unknown error")
                            .to_string()
                    } else {
                        body.into_owned()
                    }
                }),
                None,
            ),
        }
    }
}

/// Ollama's `think` for a reasoning effort.
///
/// `false` turns thinking off. A model that thinks at levels takes the
/// level by its name, and one that only thinks or does not takes any level
/// as "think".
fn think(effort: ReasoningEffort) -> Value {
    match effort {
        ReasoningEffort::None => json!(false),
        level => json!(level),
    }
}

/// Reads one object of a reply, which may be an error in a reply's place.
fn parse_chunk(text: &str) -> Result<ChatChunk, LLMError> {
    let chunk: ChatChunk = serde_json::from_str(text)
        .map_err(|e| LLMError::parse_error(format!("failed to parse the reply: {e}")))?;
    match chunk.error {
        Some(said) => Err(LLMError::stream_error(format!(
            "provider reported an error mid-stream: {said}"
        ))),
        None => Ok(chunk),
    }
}

#[async_trait]
impl LLMClient for OllamaClient {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let response = self.dispatch(request, false).await?;
        let body = response.text().await.map_err(|e| {
            not_read(&e, self.timeout, |e| {
                LLMError::network(format!("failed to read the reply: {e}"))
            })
        })?;
        let mut chunk = parse_chunk(&body)?;
        let message = chunk.message.take().unwrap_or_default();
        let tool_calls = message
            .tool_calls
            .unwrap_or_default()
            .into_iter()
            .map(WireToolCall::into_tool_call)
            .collect::<Result<Vec<_>, BrokenCall>>()
            .map_err(|broken| broken.error(chunk.reached_limit(), chunk.usage()))?;

        Ok(LLMClientResponse {
            reasoning_state: None,
            content: message.content.unwrap_or_default(),
            reasoning: message.thinking.filter(|thinking| !thinking.is_empty()),
            stop_reason: chunk.stop_reason(!tool_calls.is_empty()),
            tool_calls,
            usage: chunk.usage(),
        })
    }

    async fn send_streaming_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMEventStream, LLMError> {
        use std::collections::VecDeque;

        let response = self.dispatch(request, true).await?;

        // One JSON object to a line. A network chunk can end anywhere in
        // one, so whole lines are put together before any is read.
        struct StreamState<S> {
            lines: S,
            pending: VecDeque<Result<LLMStreamEvent, LLMError>>,
            /// A call that did not parse. The reply ends with it.
            broken: Option<BrokenCall>,
            called_a_tool: bool,
            finished: bool,
        }

        let events = futures::stream::unfold(
            StreamState {
                lines: crate::sse::lines(response.bytes_stream(), self.timeout),
                pending: VecDeque::new(),
                broken: None,
                called_a_tool: false,
                finished: false,
            },
            |mut state| async move {
                loop {
                    if let Some(event) = state.pending.pop_front() {
                        return Some((event, state));
                    }
                    if state.finished {
                        return None;
                    }
                    let Some(batch) = state.lines.next().await else {
                        // The last object of a reply says it is the last. A
                        // stream that stops without one was cut off.
                        state.finished = true;
                        let error = match state.broken.take() {
                            Some(broken) => broken.error_without_an_end(),
                            None => LLMError::stream_error(
                                "the stream ended before the reply was complete",
                            ),
                        };
                        return Some((Err(error), state));
                    };
                    let lines = match batch {
                        Ok(lines) => lines,
                        Err(e) => return Some((Err(e), state)),
                    };
                    for line in lines.iter().map(|line| line.trim()) {
                        if line.is_empty() || state.finished {
                            continue;
                        }
                        let mut chunk = match parse_chunk(line) {
                            Ok(chunk) => chunk,
                            Err(e) => {
                                state.pending.push_back(Err(e));
                                continue;
                            }
                        };
                        let message = chunk.message.take().unwrap_or_default();
                        if let Some(text) = message.thinking.filter(|text| !text.is_empty()) {
                            state
                                .pending
                                .push_back(Ok(LLMStreamEvent::Reasoning { text }));
                        }
                        if let Some(text) = message.content.filter(|text| !text.is_empty()) {
                            state.pending.push_back(Ok(LLMStreamEvent::Token { text }));
                        }
                        for call in message.tool_calls.unwrap_or_default() {
                            match call.into_tool_call() {
                                Ok(tool_call) => state
                                    .pending
                                    .push_back(Ok(LLMStreamEvent::ToolCall { tool_call })),
                                // Held until the last object says what the
                                // reply used.
                                Err(broken) => {
                                    state.broken.get_or_insert(broken);
                                }
                            }
                            state.called_a_tool = true;
                        }
                        if chunk.done {
                            state.finished = true;
                            state.pending.push_back(match state.broken.take() {
                                Some(broken) => {
                                    Err(broken.error(chunk.reached_limit(), chunk.usage()))
                                }
                                None => Ok(LLMStreamEvent::End {
                                    stop_reason: chunk.stop_reason(state.called_a_tool),
                                    usage: chunk.usage(),
                                }),
                            });
                        }
                    }
                }
            },
        );

        Ok(Box::pin(events))
    }

    /// The window the model has now, without changing it.
    ///
    /// A runtime calls [`settle_window`](LLMClient::settle_window), which
    /// may load the model with a larger one. This only looks.
    async fn model_limits(&self) -> Option<ModelLimits> {
        self.running()
            .await
            .map(|loaded| ModelLimits::new(loaded.context))
    }

    async fn available_models(&self) -> Result<Option<Vec<ListedModel>>, LLMError> {
        self.fetch_models().await.map(Some)
    }

    async fn settle_window(
        &self,
        wanted: Option<usize>,
    ) -> Result<Option<WindowSettlement>, LLMError> {
        self.settle(wanted).await
    }

    fn provider_name(&self) -> &'static str {
        "ollama"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SamplingParams;
    use crate::content::{Content, Image};
    use crate::messages::ToolDefinition;

    fn client() -> OllamaClient {
        OllamaClient::new(
            "http://localhost:11434",
            &ProviderConfig::ollama("qwen3:4b"),
        )
        .unwrap()
    }

    #[test]
    fn only_ollamas_own_address_is_its_hosted_api() {
        let at = |address: &str| {
            OllamaClient::new(address, &ProviderConfig::ollama("gpt-oss:20b"))
                .unwrap()
                .is_hosted()
        };
        assert!(at("https://ollama.com"));
        assert!(at("https://ollama.com/api"));
        assert!(at("https://OLLAMA.com:443/v1"));
        assert!(!at("http://localhost:11434"));
        assert!(!at("https://ollama.com.example.org"));
        assert!(!at("https://notollama.com"));
    }

    fn read_file() -> ToolDefinition {
        ToolDefinition::new(
            "read_file",
            "Reads a file",
            json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        )
    }

    fn body_of(request: ClientRequest<'_>) -> Value {
        client().chat_body(request, true).unwrap()
    }

    #[test]
    fn an_address_written_for_the_openai_endpoint_reaches_the_native_one() {
        let config = ProviderConfig::ollama("qwen3:4b");
        for written in [
            "http://box:11434/v1",
            "http://box:11434/",
            "http://box:11434",
        ] {
            let client = OllamaClient::new(written, &config).unwrap();
            assert_eq!(client.endpoint("/api/chat"), "http://box:11434/api/chat");
        }
    }

    #[test]
    fn every_request_names_the_settled_window_and_its_reply_limit() {
        let messages = [Message::user("hi")];
        let body = body_of(
            ClientRequest::new(&messages)
                .context_window(16_384)
                .max_tokens(1_000),
        );
        assert_eq!(body["model"], "qwen3:4b");
        assert_eq!(body["stream"], true);
        assert_eq!(body["options"]["num_ctx"], 16_384);
        // The request's own limit, which is under the configured 4096.
        assert_eq!(body["options"]["num_predict"], 1_000);
        assert!(body.get("tools").is_none());
        assert!(body.get("think").is_none());
        assert!(body.get("format").is_none());

        // With no window settled none is named, and the server's stands.
        let body = body_of(ClientRequest::new(&messages));
        assert!(body["options"].get("num_ctx").is_none());
        assert_eq!(body["options"]["num_predict"], 4_096);
    }

    #[test]
    fn sampling_settings_go_where_ollama_reads_them() {
        let messages = [Message::user("hi")];
        let sampling = SamplingParams {
            temperature: Some(0.2),
            top_p: Some(0.9),
            top_k: Some(40),
            frequency_penalty: Some(0.1),
            presence_penalty: Some(0.3),
            seed: Some(7),
            stop_sequences: Some(vec!["END".to_string()]),
            reasoning_effort: Some(ReasoningEffort::None),
            response_format: Some(ResponseFormat::json_schema(
                "answer",
                json!({"type": "object", "properties": {"n": {"type": "integer"}}}),
            )),
            ..SamplingParams::default()
        };
        let body = body_of(ClientRequest::new(&messages).sampling(&sampling));
        let options = &body["options"];
        assert_eq!(options["temperature"], 0.2);
        assert_eq!(options["top_p"], 0.9);
        assert_eq!(options["top_k"], 40);
        assert_eq!(options["frequency_penalty"], 0.1);
        assert_eq!(options["presence_penalty"], 0.3);
        assert_eq!(options["seed"], 7);
        assert_eq!(options["stop"], json!(["END"]));
        // None of them at the top, where the OpenAI format has them.
        for key in ["temperature", "top_p", "seed", "stop", "max_tokens"] {
            assert!(body.get(key).is_none(), "{key}");
        }
        assert_eq!(body["think"], false);
        assert_eq!(body["format"]["properties"]["n"]["type"], "integer");
    }

    #[test]
    fn a_reasoning_effort_becomes_a_thinking_level() {
        assert_eq!(think(ReasoningEffort::None), json!(false));
        assert_eq!(think(ReasoningEffort::Minimal), json!("minimal"));
        assert_eq!(think(ReasoningEffort::Low), json!("low"));
        assert_eq!(think(ReasoningEffort::Medium), json!("medium"));
        assert_eq!(think(ReasoningEffort::High), json!("high"));
        assert_eq!(think(ReasoningEffort::Max), json!("max"));
    }

    #[test]
    fn a_level_the_server_did_not_name_is_refused() {
        let messages = [Message::user("Hello")];
        let sampling = SamplingParams::default().with_reasoning_effort(ReasoningEffort::Max);
        let request = ClientRequest::new(&messages).sampling(&sampling);
        let levels = [ReasoningEffort::Low, ReasoningEffort::High];

        assert_eq!(body_of(request)["think"], "max", "the server named none");
        let refused = client()
            .chat_body(request.reasoning_efforts(&levels), true)
            .expect_err("refused");
        assert!(refused.to_string().contains("It takes low or high"));
    }

    #[test]
    fn extra_fields_ride_along_and_typed_settings_win() {
        let messages = [Message::user("hi")];
        let config = ProviderConfig::ollama("qwen3:4b")
            .with_extra_body(json!({
                "keep_alive": "30m",
                "think": true,
                "options": {"num_ctx": 2_048, "num_gpu": 0, "temperature": 1.5},
            }))
            .unwrap();
        let client = OllamaClient::new("http://localhost:11434", &config).unwrap();
        let sampling = SamplingParams {
            temperature: Some(0.2),
            ..SamplingParams::default()
        };
        let body = client
            .chat_body(
                ClientRequest::new(&messages)
                    .sampling(&sampling)
                    .context_window(16_384),
                false,
            )
            .unwrap();
        assert_eq!(body["keep_alive"], "30m");
        assert_eq!(body["think"], true, "no effort was set, so theirs stays");
        assert_eq!(body["options"]["num_gpu"], 0);
        // The settled window and a typed setting replace the same field
        // written by hand: two windows would load the model twice.
        assert_eq!(body["options"]["num_ctx"], 16_384);
        assert_eq!(body["options"]["temperature"], 0.2);
    }

    #[test]
    fn tools_are_offered_as_the_choice_allows() {
        let messages = [Message::user("hi")];
        let other = ToolDefinition {
            name: "bash".to_string(),
            ..read_file()
        };
        let tools = [read_file(), other];
        let names = |choice: Option<&ToolChoice>| -> Vec<String> {
            let mut request = ClientRequest::new(&messages).tools(&tools);
            if let Some(choice) = choice {
                request = request.tool_choice(choice);
            }
            body_of(request)["tools"]
                .as_array()
                .map(|offered| {
                    offered
                        .iter()
                        .map(|tool| tool["function"]["name"].as_str().unwrap().to_string())
                        .collect()
                })
                .unwrap_or_default()
        };
        assert_eq!(names(None), ["read_file", "bash"]);
        assert_eq!(names(Some(&ToolChoice::Auto)), ["read_file", "bash"]);
        assert_eq!(names(Some(&ToolChoice::Any)), ["read_file", "bash"]);
        assert_eq!(names(Some(&ToolChoice::Tool("bash".to_string()))), ["bash"]);
        assert!(names(Some(&ToolChoice::None)).is_empty());

        let body = body_of(ClientRequest::new(&messages).tools(&tools));
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][0]["function"]["parameters"]["type"], "object");
        assert!(body.get("tool_choice").is_none());
    }

    #[test]
    fn a_tool_round_keeps_its_arguments_as_json_and_names_the_tool() {
        let call = ToolCall {
            id: "call_1".to_string(),
            name: "read_file".to_string(),
            arguments: json!({"path": "/etc/hostname"}),
        };
        let messages = [
            Message::system("Be brief."),
            Message::user("Read it."),
            Message::assistant_with_tools("", vec![call]),
            Message::tool("call_1", "blue-heron"),
        ];
        let converted = OllamaClient::convert_messages(&messages).unwrap();
        assert_eq!(converted.len(), 4);
        assert_eq!(
            converted[0],
            json!({"role": "system", "content": "Be brief."})
        );
        assert_eq!(converted[1], json!({"role": "user", "content": "Read it."}));
        // An object, where the OpenAI format has a string of JSON.
        assert_eq!(
            converted[2]["tool_calls"][0]["function"]["arguments"],
            json!({"path": "/etc/hostname"})
        );
        assert_eq!(converted[2]["tool_calls"][0]["id"], "call_1");
        assert_eq!(
            converted[3],
            json!({
                "role": "tool",
                "content": "blue-heron",
                "tool_call_id": "call_1",
                "tool_name": "read_file",
            })
        );
    }

    fn png() -> Image {
        Image::from_bytes(
            "image/png",
            &[
                0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0x0D, b'I', b'H', b'D',
                b'R',
            ],
        )
    }

    #[test]
    fn an_image_goes_as_bare_base64_beside_the_text() {
        let image = png();
        let ImageSource::Base64 { data, .. } = &image.source else {
            panic!("an image built from bytes holds them");
        };
        let data = data.to_string();
        let messages = [Message::user(
            Content::new().text("What is this?").image(image),
        )];
        let converted = OllamaClient::convert_messages(&messages).unwrap();
        assert_eq!(converted[0]["content"], "What is this?");
        assert_eq!(converted[0]["images"], json!([data]));
        assert!(!data.starts_with("data:"));
    }

    #[test]
    fn an_image_a_tool_returned_follows_the_rounds_results_in_a_user_message() {
        let call = |id: &str| ToolCall {
            id: id.to_string(),
            name: "screenshot".to_string(),
            arguments: json!({}),
        };
        let messages = [
            Message::user("Look at both."),
            Message::assistant_with_tools("", vec![call("call_1"), call("call_2")]),
            Message::tool("call_1", Content::new().image(png())),
            Message::tool("call_2", ""),
            Message::assistant("Seen."),
        ];
        let converted = OllamaClient::convert_messages(&messages).unwrap();

        // A tool message takes text only, so it says where the image is.
        assert_eq!(converted[2]["role"], "tool");
        assert_eq!(converted[2]["content"], IMAGE_ONLY_TOOL_RESULT);
        assert!(converted[2].get("images").is_none());
        // A result with nothing in it does not claim an image.
        assert_eq!(converted[3]["role"], "tool");
        assert_eq!(converted[3]["content"], "(no output)");
        // The image comes after every result of the round, before the
        // model's next turn.
        assert_eq!(converted[4]["role"], "user");
        assert_eq!(converted[4]["images"].as_array().unwrap().len(), 1);
        assert!(converted[4]["content"].as_str().unwrap().contains("call_1"));
        assert_eq!(converted[5]["role"], "assistant");
        assert_eq!(converted.len(), 6);
    }

    #[test]
    fn an_image_given_as_an_address_is_refused_before_it_is_sent() {
        let messages = [Message::user(
            Content::new().image(Image::from_url("https://example.com/cat.png")),
        )];
        let error = client()
            .chat_body(ClientRequest::new(&messages), false)
            .unwrap_err();
        assert!(error.to_string().contains("not as an address"), "{error}");
    }

    #[test]
    fn a_reply_is_read_with_its_thinking_its_calls_and_its_counts() {
        let mut chunk = parse_chunk(
            r#"{"model":"qwen3:4b","message":{"role":"assistant","content":"","thinking":"hm",
                "tool_calls":[{"id":"call_z85la5ut","function":{"index":0,"name":"read_file",
                "arguments":{"path":"/etc/hostname"}}}]},
                "done":true,"done_reason":"stop","prompt_eval_count":147,"eval_count":22}"#,
        )
        .unwrap();
        let message = chunk.message.take().unwrap();
        assert_eq!(message.thinking.as_deref(), Some("hm"));
        let call = message
            .tool_calls
            .unwrap()
            .pop()
            .unwrap()
            .into_tool_call()
            .unwrap();
        assert_eq!(call.id, "call_z85la5ut");
        assert_eq!(call.name, "read_file");
        assert_eq!(call.arguments, json!({"path": "/etc/hostname"}));
        // The server says "stop", and a call was made all the same.
        assert_eq!(chunk.stop_reason(true), StopReason::ToolUse);
        assert_eq!(chunk.stop_reason(false), StopReason::EndTurn);
        assert_eq!(chunk.usage().input_tokens, 147);
        assert_eq!(chunk.usage().output_tokens, 22);
    }

    #[test]
    fn a_reply_cut_at_its_limit_says_so() {
        let chunk = parse_chunk(
            r#"{"message":{"content":"Hello! What can I"},"done":true,"done_reason":"length"}"#,
        )
        .unwrap();
        assert_eq!(chunk.stop_reason(false), StopReason::MaxTokens);
    }

    #[test]
    fn a_call_the_server_did_not_name_gets_a_name_of_its_own() {
        let call = |raw: &str| {
            serde_json::from_str::<WireToolCall>(raw)
                .unwrap()
                .into_tool_call()
                .unwrap()
        };
        let first = call(r#"{"function":{"name":"bash","arguments":{}}}"#);
        let second = call(r#"{"id":"","function":{"name":"bash"}}"#);
        assert!(first.id.starts_with("call_"), "{}", first.id);
        assert_ne!(first.id, second.id);
        assert_eq!(second.arguments, json!({}));
        // Arguments as a string of JSON are read too.
        let stringly =
            call(r#"{"id":"c1","function":{"name":"bash","arguments":"{\"cmd\":\"ls\"}"}}"#);
        assert_eq!(stringly.arguments, json!({"cmd": "ls"}));
    }

    #[test]
    fn arguments_that_are_not_json_are_an_error_not_an_empty_call() {
        let error = serde_json::from_str::<WireToolCall>(
            r#"{"id":"c1","function":{"name":"bash","arguments":"{\"cmd\": "}}"#,
        )
        .unwrap()
        .into_tool_call()
        .unwrap_err()
        .error(false, Usage::default());
        assert!(
            error.to_string().contains("unparseable arguments"),
            "{error}"
        );
    }

    #[test]
    fn an_error_in_a_replys_place_is_reported_as_one() {
        let error =
            parse_chunk(r#"{"error":"model runner has unexpectedly stopped"}"#).unwrap_err();
        assert!(
            error.to_string().contains("unexpectedly stopped"),
            "{error}"
        );
    }

    #[test]
    fn how_a_model_is_loaded_is_read_from_the_running_list() {
        let running = json!({"models": [
            {"name": "other:1b", "context_length": 2_048, "size": 10, "size_vram": 10},
            {"name": "qwen3:4b", "model": "qwen3:4b", "context_length": 16_384,
             "size": 5_000, "size_vram": 5_000},
        ]});
        assert_eq!(
            loaded_in(&running, "qwen3:4b"),
            Some(Loaded {
                context: 16_384,
                spilled: false
            })
        );
        assert_eq!(loaded_in(&running, "absent"), None);

        let spilled = json!({"models": [{"name": "m:latest", "context_length": 8_192,
            "size": 5_000, "size_vram": 3_000}]});
        assert_eq!(
            loaded_in(&spilled, "m"),
            Some(Loaded {
                context: 8_192,
                spilled: true
            })
        );
        // No video card: nowhere faster it could have been.
        let on_cpu = json!({"models": [{"name": "m:latest", "context_length": 8_192,
            "size": 5_000, "size_vram": 0}]});
        assert_eq!(
            loaded_in(&on_cpu, "m"),
            Some(Loaded {
                context: 8_192,
                spilled: false
            })
        );
    }

    #[test]
    fn what_a_model_was_trained_for_and_where_it_runs_are_read_from_show() {
        let local =
            json!({"model_info": {"qwen3.context_length": 40_960, "qwen3.block_count": 28}});
        assert_eq!(trained_context(&local), Some(40_960));
        assert!(!runs_remotely(&local));
        assert_eq!(trained_context(&json!({})), None);

        let remote = json!({
            "remote_model": "gpt-oss:120b",
            "remote_host": "https://ollama.com:443",
            "model_info": {"gptoss.context_length": 131_072},
        });
        assert!(runs_remotely(&remote));
    }
}
