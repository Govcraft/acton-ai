//! What only the ChatGPT plan route has: the sign-in's token, its list of
//! models, and the settings it refuses.

use crate::config::SamplingParams;
use crate::error::LLMError;
use crate::ExtraBody;
use async_trait::async_trait;
use serde::Deserialize;
use std::fmt;

/// Where a person reviews what apps have used of their ChatGPT plan, and
/// sets each app's limit. Show it wherever plan usage or a plan limit is
/// shown.
pub const CHATGPT_USAGE_URL: &str = "https://chatgpt.com/settings/usage";

/// The provider name in errors about a setting this route does not take.
const ROUTE: &str = "ChatGPT plan usage (provider type `chatgpt`)";

/// An access token from a person's sign-in.
///
/// It is a credential. It never appears in `Debug` output, and the only way
/// to read it is [`expose`](Self::expose), so that each place it is read
/// can be found.
#[derive(Clone, PartialEq, Eq)]
pub struct AccessToken(String);

impl AccessToken {
    /// Wraps a token as the token endpoint returned it.
    #[must_use]
    pub fn new(token: impl Into<String>) -> Self {
        Self(token.into())
    }

    /// The token itself, for the `Authorization` header or the credential
    /// store. Never log it.
    #[must_use]
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for AccessToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AccessToken([redacted])")
    }
}

/// Where a [`ResponsesClient`] gets the access token for each request.
///
/// The application implements this over whatever owns the sign-in. An
/// access token lasts about an hour, so the source renews it; the client
/// never keeps one between requests.
///
/// Both methods are called from the task a request runs on, never from the
/// owner's own message handling, so an implementation may wait for the
/// owner's answer.
#[async_trait]
pub trait AccessTokens: Send + Sync + fmt::Debug {
    /// A token that is valid now, renewed first if it is about to expire.
    ///
    /// # Errors
    ///
    /// [`LLMError::sign_in_required`] when nobody is signed in or the
    /// sign-in has ended, and the error of the renewal when that failed for
    /// another reason.
    async fn current(&self) -> Result<AccessToken, LLMError>;

    /// A replacement for a token the API has just refused.
    ///
    /// The client calls this once for a refused request and sends the
    /// request again with the answer. An implementation whose current token
    /// already differs from `refused` hands that one back, so that several
    /// requests refused at once cause one renewal.
    ///
    /// # Errors
    ///
    /// As [`current`](Self::current).
    async fn replace(&self, refused: &AccessToken) -> Result<AccessToken, LLMError>;
}

/// A model the signed-in account may use.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub struct PlanModel {
    /// The name to send as the model of a request.
    pub slug: String,
    /// The name to show a person.
    pub display_name: String,
}

/// The request fields this route refuses, as OpenAI lists them, and the
/// ones this client sets itself. An extra body may name none of them.
const CLOSED_FIELDS: &[&str] = &[
    "background",
    "conversation",
    "max_output_tokens",
    "max_tool_calls",
    "metadata",
    "moderation",
    "multi_agent",
    "prompt",
    "prompt_cache_retention",
    "safety_identifier",
    "temperature",
    "top_logprobs",
    "top_p",
    "truncation",
    "user",
    "previous_response_id",
    "store",
    "stream",
    "input",
    "instructions",
    "reasoning",
    "text",
];

/// The first sampling setting in `sampling` that this route does not take.
pub(super) fn refused_setting(sampling: &SamplingParams) -> Option<String> {
    let named = [
        ("temperature", sampling.temperature.is_some()),
        ("top_p", sampling.top_p.is_some()),
        ("top_k", sampling.top_k.is_some()),
        ("frequency_penalty", sampling.frequency_penalty.is_some()),
        ("presence_penalty", sampling.presence_penalty.is_some()),
        ("seed", sampling.seed.is_some()),
        ("stop_sequences", sampling.stop_sequences.is_some()),
    ];
    named
        .into_iter()
        .find_map(|(name, set)| set.then(|| name.to_string()))
        .or_else(|| refused_extra(&sampling.extra_body))
}

/// The first field of an extra body that this route does not take.
pub(super) fn refused_extra(extra: &ExtraBody) -> Option<String> {
    extra
        .as_object()
        .keys()
        .find(|key| CLOSED_FIELDS.contains(&key.as_str()))
        .map(|key| format!("extra_body.{key}"))
}

/// What to tell someone who set `setting`.
pub(super) fn refusal(setting: &str) -> String {
    format!(
        "`{setting}` is set, and {ROUTE} does not accept it; remove it for this provider, or \
         use a provider with an API key"
    )
}
