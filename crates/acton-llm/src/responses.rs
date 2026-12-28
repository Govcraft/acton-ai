//! Client for OpenAI's Responses API, on a person's ChatGPT plan or with an
//! API key.
//!
//! The two routes go to the same address and share everything but what a
//! request is authorized with and what it may carry. On both:
//!
//! - every request has `store: false` and carries the whole history in
//!   `input`, so OpenAI is not asked to keep a conversation;
//! - system messages go in `instructions` or as developer messages;
//! - the reasoning a model returned with its tool calls is handed back with
//!   the next request, sealed as it came.
//!
//! **With an API key** the request has a reply limit, a temperature and a
//! nucleus, the tools stand one by one, and the reply can come in one piece.
//!
//! **On a ChatGPT plan** a person who signs in lets an open-source app that
//! runs on their own machine use their plan. The request goes with the
//! access token of that sign-in. OpenAI documents the route at
//! <https://developers.openai.com/siwc/token-sharing-open-source>. It
//! always streams, function tools are grouped in one namespace, and a
//! reply's length, temperature and nucleus cannot be set. Signing in,
//! keeping the tokens and renewing them is the application's work: the
//! client only asks an [`AccessTokens`] source for the token to send.
//!
//! A setting a route does not take is refused here, by name, before
//! anything is sent. See [`SettingRules`].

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
use crate::models::ListedModel;
use crate::openai::OpenAIClient;
use crate::openai_api::SettingRules;
use crate::transport::{no_response, not_read};
use crate::ExtraBody;
use async_trait::async_trait;
use failure::Failure;
use futures::StreamExt;
use input::{
    convert_messages, functions_of, namespace_of, text_format, tool_choice, TOOL_NAMESPACE,
};
use reply::{Event, Reply};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

/// What this client calls itself on a ChatGPT plan, and what marks
/// reasoning as the plan's.
const PLAN: &str = crate::config::CHATGPT_ORIGIN;

/// Client for OpenAI's Responses API.
///
/// [`with_key`](Self::with_key) makes one for an account with an API key,
/// and [`build_client`](crate::build_client) does so where
/// [`ProviderConfig::openai_api`] says so. [`new`](Self::new) makes one for
/// a person's ChatGPT plan.
///
/// The plan's route is OpenAI's documented one for open-source apps that
/// run on the person's own machine, at
/// <https://developers.openai.com/siwc/token-sharing-open-source>. A paid or
/// remotely hosted product is not covered by it. It accepts less than the
/// API does with a key: a reply's length, temperature and nucleus cannot be
/// set there.
///
/// Every request has `store: false` and carries the whole history. A
/// request or a configuration that sets something its route does not take is
/// refused by name before anything is sent.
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
    /// How long a request may take, to the end of its answer.
    timeout: Duration,
    base_url: String,
    model: String,
    route: Route,
    rules: SettingRules,
    extra_body: ExtraBody,
}

/// Who a request is paid by, which decides what it may carry.
#[derive(Debug, Clone)]
enum Route {
    /// A person's ChatGPT plan, with the token of their sign-in.
    Plan(Arc<dyn AccessTokens>),
    /// An account with an API key, or a server that asks for none.
    Key(Box<KeyRoute>),
}

#[derive(Debug, Clone)]
struct KeyRoute {
    key: Option<AccessToken>,
    /// The most a reply may be, its reasoning included.
    max_tokens: u32,
    /// Whether the server is sent `top_k`, which OpenAI has no field for.
    takes_top_k: bool,
    /// The name this provider's reasoning goes by.
    origin: String,
    /// The same server over its other API, for asking what its model takes.
    server: OpenAIClient,
}

impl Route {
    fn origin(&self) -> &str {
        match self {
            Self::Plan(_) => PLAN,
            Self::Key(route) => &route.origin,
        }
    }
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
        Self::on(config, Route::Plan(tokens))
    }

    /// Creates a client that sends to `config`'s base URL with its API key,
    /// or with none when that is empty.
    ///
    /// [`build_client`](crate::build_client) makes one of these where
    /// [`ProviderConfig::openai_api`] says
    /// [`Responses`](crate::OpenAiApi::Responses).
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new), for the settings the Responses API has no
    /// field for.
    pub fn with_key(config: &ProviderConfig) -> Result<Self, LLMError> {
        let route = KeyRoute {
            key: (!config.api_key.is_empty()).then(|| AccessToken::new(&config.api_key)),
            max_tokens: config.max_tokens,
            takes_top_k: config.openai_extensions,
            origin: config.reasoning_origin().unwrap_or_default(),
            server: OpenAIClient::new(config.base_url.clone(), config)?,
        };
        Self::on(config, Route::Key(Box::new(route)))
    }

    fn on(config: &ProviderConfig, route: Route) -> Result<Self, LLMError> {
        config.check_settings()?;
        #[cfg(feature = "fips")]
        crate::ensure_fips()?;
        let client = Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|e| LLMError::network(format!("failed to create HTTP client: {e}")))?;
        Ok(Self {
            client,
            timeout: config.timeout,
            base_url: config.base_url.trim_end_matches('/').to_string(),
            model: config.model.clone(),
            route,
            rules: config.setting_rules(),
            extra_body: config.extra_body.clone(),
        })
    }

    /// The models the signed-in account may choose from, in the order the
    /// service lists them.
    ///
    /// The list belongs to the account: ask again after another account
    /// signs in. It is for a ChatGPT plan; with an API key the list has
    /// another shape, and this reads it as an error.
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
        let response = self
            .send(&ExtraBody::default(), || self.client.get(&url))
            .await?;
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

    /// Sends a request that carries the fields of `extra`. On a plan it goes
    /// with the current token, and once more with a replacement when the
    /// API refuses the token.
    async fn send(
        &self,
        extra: &ExtraBody,
        build: impl Fn() -> reqwest::RequestBuilder,
    ) -> Result<reqwest::Response, LLMError> {
        let mut credential = match &self.route {
            Route::Plan(tokens) => Some(tokens.current().await?),
            Route::Key(route) => route.key.clone(),
        };
        let mut renewed = false;
        loop {
            let request = match &credential {
                Some(credential) => build().bearer_auth(credential.expose()),
                None => build(),
            };
            let response = request
                .send()
                .await
                .map_err(|e| no_response(&e, self.timeout))?;
            if response.status().is_success() {
                return Ok(response);
            }
            let sent = credential.as_ref().map(AccessToken::expose);
            let failure = Failure::read(response, sent).await;
            match (&self.route, &credential) {
                (Route::Plan(tokens), Some(refused)) if failure.status == 401 && !renewed => {
                    // The token may have been revoked or have expired on the
                    // way. Whoever owns the sign-in decides whether it can be
                    // renewed; a second refusal is final.
                    credential = Some(tokens.replace(refused).await?);
                    renewed = true;
                }
                (Route::Plan(_), _) => return Err(failure.into_plan_error()),
                (Route::Key(_), _) => return Err(failure.into_key_error(extra)),
            }
        }
    }

    /// The body of a request for a reply, which is streamed when `stream`
    /// says so.
    fn body(&self, request: &ClientRequest<'_>, stream: bool) -> Result<Value, LLMError> {
        if let Some(sampling) = request.sampling {
            // A setting of ours and not the server's verdict: nothing is
            // sent, and the caller is told which setting to remove.
            self.rules.check(sampling)?;
        }
        crate::validate_images(request.messages)?;

        let namespace = match self.route {
            Route::Plan(_) => Some(TOOL_NAMESPACE),
            Route::Key(_) => None,
        };
        let (instructions, input) =
            convert_messages(request.messages, self.route.origin(), namespace);
        // Under everything the client writes itself.
        let mut body = self
            .extra_body
            .for_request(request.sampling)
            .as_object()
            .clone();
        body.insert("model".into(), json!(self.model));
        if let Some(instructions) = instructions {
            body.insert("instructions".into(), json!(instructions));
        }
        body.insert("input".into(), Value::Array(input));
        if let Some(tools) = request.tools.filter(|tools| !tools.is_empty()) {
            let tools = match self.route {
                Route::Plan(_) => json!([namespace_of(tools)]),
                Route::Key(_) => functions_of(tools),
            };
            body.insert("tools".into(), tools);
            if let Some(choice) = request.tool_choice {
                body.insert("tool_choice".into(), tool_choice(choice));
            }
        }
        if let Some(effort) = request.sampling.and_then(|s| s.reasoning_effort) {
            set_part(&mut body, "reasoning", "effort", json!(effort));
        }
        if let Some(format) = request.sampling.and_then(|s| s.response_format.as_ref()) {
            set_part(&mut body, "text", "format", text_format(format));
        }
        if let Route::Key(route) = &self.route {
            let limit = request.reply_limit(route.max_tokens);
            body.insert("max_output_tokens".into(), json!(limit));
            let sampling = request.sampling;
            for (name, value) in [
                (
                    "temperature",
                    sampling.and_then(|s| s.temperature).map(Value::from),
                ),
                ("top_p", sampling.and_then(|s| s.top_p).map(Value::from)),
                (
                    "top_k",
                    sampling
                        .and_then(|s| s.top_k)
                        .filter(|_| route.takes_top_k)
                        .map(Value::from),
                ),
            ] {
                if let Some(value) = value {
                    body.insert(name.into(), value);
                }
            }
        }
        // OpenAI keeps a stored response for 30 days or more. Nothing here
        // reads one back: the history is sent whole each time.
        body.insert("store".into(), json!(false));
        body.insert("stream".into(), json!(stream));
        Ok(Value::Object(body))
    }

    /// Sends the request for a reply.
    async fn ask(
        &self,
        request: &ClientRequest<'_>,
        stream: bool,
    ) -> Result<reqwest::Response, LLMError> {
        let body = self.body(request, stream)?;
        let extra = self.extra_body.for_request(request.sampling);
        let url = format!("{}/responses", self.base_url);
        self.send(&extra, || self.client.post(&url).json(&body))
            .await
    }
}

/// Sets one part of a field, and leaves the parts an extra body gave it.
fn set_part(body: &mut Map<String, Value>, field: &str, part: &str, value: Value) {
    match body.get_mut(field) {
        Some(Value::Object(parts)) => {
            parts.insert(part.into(), value);
        }
        _ => {
            body.insert(field.into(), json!({ part: value }));
        }
    }
}

/// The events of a reply, put together into the whole of it.
struct Whole {
    reply: LLMClientResponse,
    reasoning: String,
}

impl Whole {
    fn new() -> Self {
        Self {
            reply: LLMClientResponse::new(String::new(), StopReason::EndTurn),
            reasoning: String::new(),
        }
    }

    fn take(&mut self, event: LLMStreamEvent) -> Result<(), LLMError> {
        let reply = &mut self.reply;
        match event {
            LLMStreamEvent::Token { text } => reply.content.push_str(&text),
            LLMStreamEvent::Reasoning { text } => self.reasoning.push_str(&text),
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
        Ok(())
    }

    fn finish(mut self) -> LLMClientResponse {
        self.reply.reasoning = (!self.reasoning.is_empty()).then_some(self.reasoning);
        self.reply
    }
}

#[async_trait]
impl LLMClient for ResponsesClient {
    /// Waits for the whole reply. A plan only streams, so there this reads
    /// the stream to its end. With a key the reply is asked for in one
    /// piece.
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let mut whole = Whole::new();
        match &self.route {
            Route::Plan(_) => {
                let mut events = self.send_streaming_request(request).await?;
                while let Some(event) = events.next().await {
                    whole.take(event?)?;
                }
            }
            Route::Key(route) => {
                let response = self.ask(&request, false).await?;
                let response: Value = response.json().await.map_err(|e| {
                    not_read(&e, self.timeout, |e| {
                        LLMError::parse_error(format!("the response was not readable: {e}"))
                    })
                })?;
                for event in Reply::new(&route.origin).read_whole(&response) {
                    whole.take(event?)?;
                }
            }
        }
        Ok(whole.finish())
    }

    async fn send_streaming_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMEventStream, LLMError> {
        let response = self.ask(&request, true).await?;

        // A network chunk can end anywhere, so lines are put back together
        // before they are read.
        let lines = crate::sse::lines(response.bytes_stream(), self.timeout);
        let events = futures::stream::unfold(
            (
                lines,
                Reply::new(self.route.origin()),
                VecDeque::<Event>::new(),
            ),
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

    /// The model's size. On a plan it is known where the model is one this
    /// crate knows, since the account's model list does not state it. A
    /// server with a key is asked what the Chat Completions client asks.
    async fn model_limits(&self) -> Option<ModelLimits> {
        match &self.route {
            Route::Plan(_) => {
                limits::catalog_limits(&limits::host_of(&self.base_url)?, &self.model)
            }
            Route::Key(route) => route.server.model_limits().await,
        }
    }

    /// The models of the plan or of the key. A plan's list belongs to the
    /// account that is signed in.
    async fn available_models(&self) -> Result<Option<Vec<ListedModel>>, LLMError> {
        match &self.route {
            Route::Plan(_) => {
                let models = self.list_models().await?.into_iter();
                Ok(Some(
                    models
                        .map(|model| ListedModel::named(model.slug).with_label(model.display_name))
                        .collect(),
                ))
            }
            Route::Key(route) => route.server.available_models().await,
        }
    }

    fn provider_name(&self) -> &'static str {
        match self.route {
            Route::Plan(_) => PLAN,
            Route::Key(_) => "openai",
        }
    }
}
