//! Client for OpenAI's Responses API on a person's ChatGPT plan.
//!
//! A person who signs in with ChatGPT can let an open-source app that runs
//! on their own machine use their plan. The app then sends its requests to
//! `POST /v1/responses` with the access token of that sign-in instead of an
//! API key. OpenAI documents the route at
//! <https://developers.openai.com/siwc/token-sharing-open-source>.
//!
//! This client speaks the part of the Responses API that route accepts,
//! and nothing else:
//!
//! - every request is sent with `store: false` and `stream: true`, and
//!   carries the whole history in `input`;
//! - system messages go in `instructions` or as developer messages, since a
//!   system item is refused;
//! - function tools are grouped in one namespace;
//! - a reply's length, temperature and nucleus cannot be set, so a request
//!   that sets one is refused here, by name, before it is sent.
//!
//! Signing in, keeping the tokens and renewing them is the application's
//! work. The client only asks an [`AccessTokens`] source for the token to
//! send.

mod failure;
mod input;
mod plan;
mod reply;

pub use plan::{AccessToken, AccessTokens, PlanModel, CHATGPT_USAGE_URL};

use crate::client::{ClientRequest, LLMClient, LLMClientResponse, LLMEventStream, LLMStreamEvent};
use crate::config::ProviderConfig;
use crate::error::LLMError;
use crate::limits::{self, ModelLimits};
use crate::messages::StopReason;
use crate::ExtraBody;
use async_trait::async_trait;
use failure::Failure;
use futures::StreamExt;
use input::{convert_messages, namespace_of, text_format, tool_choice};
use plan::{refusal, refused_extra, refused_setting};
use reply::{Event, Reply};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::sync::Arc;

/// What this client calls itself, and what marks reasoning as its own.
const PROVIDER_NAME: &str = crate::config::CHATGPT_ORIGIN;

/// Client for OpenAI's Responses API on a person's ChatGPT plan.
///
/// The route is OpenAI's documented one for open-source apps that run on the
/// person's own machine, at
/// <https://developers.openai.com/siwc/token-sharing-open-source>. A paid or
/// remotely hosted product is not covered by it.
///
/// It accepts less than the API does with a key, and the client sends
/// nothing else:
///
/// - every request has `store: false` and `stream: true`, and carries the
///   whole history;
/// - system messages go in `instructions`, or as developer messages when
///   they come later in a history;
/// - function tools are grouped in one namespace;
/// - a reply's length, temperature and nucleus cannot be set. A request or a
///   configuration that sets one is refused by name before anything is sent.
///
/// A reply counts only once the service reports it complete.
///
/// ```no_run
/// use acton_llm::{
///     async_trait, AccessToken, AccessTokens, ClientRequest, LLMClient, LLMError, Message,
///     ProviderConfig, ResponsesClient,
/// };
/// use std::sync::Arc;
///
/// /// A token that was read from somewhere and is never renewed.
/// #[derive(Debug)]
/// struct Fixed(AccessToken);
///
/// #[async_trait]
/// impl AccessTokens for Fixed {
///     async fn current(&self) -> Result<AccessToken, LLMError> {
///         Ok(self.0.clone())
///     }
///     async fn replace(&self, _refused: &AccessToken) -> Result<AccessToken, LLMError> {
///         Err(LLMError::sign_in_required("the access token was refused"))
///     }
/// }
///
/// # async fn example(token: AccessToken) -> Result<(), LLMError> {
/// let config = ProviderConfig::chatgpt_plan("gpt-5.2");
/// let client = ResponsesClient::new(&config, Arc::new(Fixed(token)))?;
/// let reply = client
///     .send_request(ClientRequest::new(&[Message::user("Hello!")]))
///     .await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct ResponsesClient {
    client: Client,
    base_url: String,
    model: String,
    tokens: Arc<dyn AccessTokens>,
    extra_body: ExtraBody,
}

impl ResponsesClient {
    /// Creates a client that sends to `config`'s base URL as `config`'s
    /// model, with tokens from `tokens`.
    ///
    /// # Errors
    ///
    /// [`LLMError::invalid_config`] when the configuration sets a sampling
    /// parameter or an extra body field this route does not accept, naming
    /// it; and [`LLMError::network`] if the HTTP client cannot be created.
    pub fn new(config: &ProviderConfig, tokens: Arc<dyn AccessTokens>) -> Result<Self, LLMError> {
        if let Some(setting) =
            refused_setting(&config.sampling).or_else(|| refused_extra(&config.extra_body))
        {
            return Err(LLMError::invalid_config(&setting, refusal(&setting)));
        }
        #[cfg(feature = "fips")]
        crate::ensure_fips()?;
        let client = Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|e| LLMError::network(format!("failed to create HTTP client: {e}")))?;
        Ok(Self {
            client,
            base_url: config.base_url.trim_end_matches('/').to_string(),
            model: config.model.clone(),
            tokens,
            extra_body: config.extra_body.clone(),
        })
    }

    /// The models the signed-in account may choose from, in the order the
    /// service lists them.
    ///
    /// The list belongs to the account: ask again after another account
    /// signs in.
    ///
    /// # Errors
    ///
    /// As a request: a sign-in that has ended, a plan that may not be used
    /// here, or the network.
    pub async fn list_models(&self) -> Result<Vec<PlanModel>, LLMError> {
        #[derive(Deserialize)]
        struct Listed {
            #[serde(default)]
            visibility: String,
            #[serde(flatten)]
            model: PlanModel,
        }
        #[derive(Deserialize)]
        struct Catalog {
            models: Vec<Listed>,
        }

        let url = format!("{}/models", self.base_url);
        let response = self.send(|| self.client.get(&url)).await?;
        let catalog: Catalog = response
            .json()
            .await
            .map_err(|e| LLMError::parse_error(format!("the model list was not readable: {e}")))?;
        Ok(catalog
            .models
            .into_iter()
            .filter(|listed| listed.visibility == "list")
            .map(|listed| listed.model)
            .collect())
    }

    /// Sends a request with the current token, and once more with a
    /// replacement when the API refuses the token.
    async fn send(
        &self,
        build: impl Fn() -> reqwest::RequestBuilder,
    ) -> Result<reqwest::Response, LLMError> {
        let mut token = self.tokens.current().await?;
        let mut renewed = false;
        loop {
            let response = build()
                .bearer_auth(token.expose())
                .send()
                .await
                .map_err(|e| {
                    if e.is_connect() {
                        LLMError::connection_failed(format!("request failed: {e}"))
                    } else {
                        LLMError::network(format!("request failed: {e}"))
                    }
                })?;
            if response.status().is_success() {
                return Ok(response);
            }
            let failure = Failure::read(response, token.expose()).await;
            if failure.status == 401 && !renewed {
                // The token may have been revoked or have expired on the
                // way. Whoever owns the sign-in decides whether it can be
                // renewed; a second refusal is final.
                token = self.tokens.replace(&token).await?;
                renewed = true;
                continue;
            }
            return Err(failure.into_error());
        }
    }

    /// The body of a request for a reply.
    fn body(&self, request: &ClientRequest<'_>) -> Result<Value, LLMError> {
        if let Some(setting) = request.sampling.and_then(refused_setting) {
            // A setting of ours and not the server's verdict: nothing is
            // sent, and the caller is told which setting to remove.
            return Err(LLMError::invalid_config(&setting, refusal(&setting)));
        }
        crate::validate_images(request.messages)?;

        let (instructions, input) = convert_messages(request.messages, PROVIDER_NAME);
        let mut body = Map::new();
        body.insert("model".into(), json!(self.model));
        if let Some(instructions) = instructions {
            body.insert("instructions".into(), json!(instructions));
        }
        body.insert("input".into(), Value::Array(input));
        if let Some(tools) = request.tools.filter(|tools| !tools.is_empty()) {
            body.insert("tools".into(), json!([namespace_of(tools)]));
            if let Some(choice) = request.tool_choice {
                body.insert("tool_choice".into(), tool_choice(choice));
            }
        }
        if let Some(effort) = request.sampling.and_then(|s| s.reasoning_effort) {
            body.insert("reasoning".into(), json!({ "effort": effort }));
        }
        if let Some(format) = request.sampling.and_then(|s| s.response_format.as_ref()) {
            body.insert("text".into(), json!({ "format": text_format(format) }));
        }
        for (key, value) in self.extra_body.for_request(request.sampling).as_object() {
            body.insert(key.clone(), value.clone());
        }
        // Last, so that nothing above can change them: the route takes no
        // other values.
        body.insert("store".into(), json!(false));
        body.insert("stream".into(), json!(true));
        Ok(Value::Object(body))
    }
}

#[async_trait]
impl LLMClient for ResponsesClient {
    /// Waits for the whole reply. The route only streams, so this reads the
    /// stream to its end.
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let mut events = self.send_streaming_request(request).await?;
        let mut reply = LLMClientResponse::new(String::new(), StopReason::EndTurn);
        let mut reasoning = String::new();
        while let Some(event) = events.next().await {
            match event? {
                LLMStreamEvent::Token { text } => reply.content.push_str(&text),
                LLMStreamEvent::Reasoning { text } => reasoning.push_str(&text),
                LLMStreamEvent::ToolCall { tool_call } => reply.tool_calls.push(tool_call),
                LLMStreamEvent::ReasoningState { state } => reply.reasoning_state = Some(state),
                LLMStreamEvent::End { stop_reason, usage } => {
                    reply.stop_reason = stop_reason;
                    reply.usage = usage;
                }
                LLMStreamEvent::Error {
                    error_type,
                    message,
                } => {
                    return Err(LLMError::stream_error(format!("{error_type}: {message}")));
                }
                LLMStreamEvent::Start { .. } => {}
            }
        }
        reply.reasoning = (!reasoning.is_empty()).then_some(reasoning);
        Ok(reply)
    }

    async fn send_streaming_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMEventStream, LLMError> {
        let body = self.body(&request)?;
        let url = format!("{}/responses", self.base_url);
        let response = self.send(|| self.client.post(&url).json(&body)).await?;

        // A network chunk can end anywhere, so lines are put back together
        // before they are read.
        let lines = crate::sse::lines(response.bytes_stream());
        let events = futures::stream::unfold(
            (lines, Reply::new(PROVIDER_NAME), VecDeque::<Event>::new()),
            |(mut lines, mut reply, mut pending)| async move {
                loop {
                    if let Some(event) = pending.pop_front() {
                        return Some((event, (lines, reply, pending)));
                    }
                    if reply.over {
                        return None;
                    }
                    match lines.next().await {
                        Some(Ok(batch)) => {
                            for line in &batch {
                                pending.extend(reply.read_line(line));
                            }
                        }
                        Some(Err(error)) => pending.push_back(Err(error)),
                        None => pending.extend(reply.at_end()),
                    }
                }
            },
        );
        Ok(Box::pin(events))
    }

    /// The model's size, where the model is one this crate knows. The
    /// account's model list does not state it.
    async fn model_limits(&self) -> Option<ModelLimits> {
        limits::catalog_limits(&limits::host_of(&self.base_url)?, &self.model)
    }

    fn provider_name(&self) -> &'static str {
        PROVIDER_NAME
    }
}
