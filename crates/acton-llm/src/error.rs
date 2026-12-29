//! LLM error types.
//!
//! Custom error types for LLM operations including network errors,
//! rate limiting, API errors, and streaming errors.

use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::messages::Usage;

/// Errors that can occur in the LLM provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LLMError {
    /// The specific error that occurred
    pub kind: LLMErrorKind,
}

/// Specific LLM error types.
///
/// Marked `#[non_exhaustive]` so new failure kinds can be added without
/// breaking downstream `match`es.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LLMErrorKind {
    /// Network error when communicating with the API
    Network {
        /// Description of the network error
        message: String,
    },
    /// The connection to the API could not be made at all: the name did not
    /// resolve, the connection was refused, or the TLS handshake failed.
    /// The request was never sent.
    ConnectionFailed {
        /// Description of the failure
        message: String,
    },
    /// Rate limit exceeded
    RateLimited {
        /// Time to wait before retrying
        retry_after: Duration,
    },
    /// API returned an error response
    ApiError {
        /// HTTP status code
        status_code: u16,
        /// Error message from the API
        message: String,
        /// Error type from the API (if available)
        error_type: Option<String>,
    },
    /// Authentication failed
    AuthenticationFailed {
        /// Reason for authentication failure
        reason: String,
    },
    /// Invalid request parameters
    InvalidRequest {
        /// Description of what was invalid
        reason: String,
    },
    /// Streaming error
    StreamError {
        /// Description of the streaming error
        message: String,
    },
    /// The client panicked while working on the request.
    ///
    /// Reported by a runtime that catches the panic. How far the request got
    /// is not known: the client may have sent it, and the model may have
    /// worked on it, before the panic. Not retried, since a bug in the
    /// client fails the same way again.
    ClientPanicked {
        /// What the panic said, when it said it in words
        message: String,
    },
    /// JSON parsing error
    ParseError {
        /// Description of the parse error
        message: String,
    },
    /// The model called a tool with arguments that do not parse, most often
    /// because the reply's token limit cut the call off.
    ///
    /// The provider worked and charges for the reply. Not transient: the
    /// same request is likely to break in the same place.
    BrokenToolCall {
        /// What arrived of the call. The words of this error leave the
        /// arguments out.
        call: Box<BrokenToolCall>,
        /// Why the arguments do not parse
        reason: String,
        /// Whether the provider said that the reply reached its token limit
        reached_limit: bool,
        /// What the provider reported for the reply, or [`Usage::default()`]
        /// when it reported nothing. `None` when the stream ended before the
        /// provider said that the reply was over: what it charges for such a
        /// reply is not known.
        usage: Option<Usage>,
    },
    /// Provider is shutting down
    ShuttingDown,
    /// Configuration error
    InvalidConfig {
        /// The configuration field that was invalid
        field: String,
        /// Why it was invalid
        reason: String,
    },
    /// Model overloaded or unavailable
    ModelOverloaded {
        /// The model that was overloaded
        model: String,
    },
    /// Request timeout
    Timeout {
        /// The timeout duration that was exceeded
        duration: Duration,
    },
    /// The provider's circuit breaker is open, so the request was refused
    /// without reaching the API.
    ///
    /// Deliberately *not* retriable and deliberately not carrying a
    /// `retry_after`: retrying immediately is the exact behavior the breaker
    /// exists to prevent, and the provider's own retry machinery keys off
    /// [`LLMError::retry_after`] to decide what to re-queue.
    CircuitOpen {
        /// How much of the cooldown is left.
        remaining: Duration,
        /// Consecutive failures that tripped the circuit.
        consecutive_failures: u32,
    },
    /// The person's ChatGPT plan, or this app's share of it, has no usage
    /// left for now.
    ///
    /// Not retried: OpenAI does not say when the limit resets, and the same
    /// request would be refused again. The person reviews the limit in
    /// their ChatGPT usage settings.
    PlanLimitReached {
        /// What the service said, with its request ID when it gave one
        message: String,
    },
    /// The account behind an API key has no quota or credit left. The
    /// provider answers this the way it answers a rate limit, but waiting
    /// does not clear it: only the account's owner can, in its billing
    /// settings.
    QuotaExhausted {
        /// What the provider said
        message: String,
    },
    /// The signed-in account, its workspace or a policy does not allow
    /// ChatGPT plan usage in other apps. Signing in again does not help.
    PlanNotEligible {
        /// What the service said, with its request ID when it gave one
        message: String,
    },
    /// The sign-in a request needs is missing or has ended, and only the
    /// person can renew it by signing in again.
    SignInRequired {
        /// Why the sign-in cannot be used
        reason: String,
    },
}

/// Whether a provider's mid-stream diagnostic describes the *model's* bad
/// tool call rather than provider unhealth.
///
/// Hosts that validate tool calls server-side (Groq, among others) kill the
/// stream when the model calls a tool that does not exist, violates its
/// schema, or emits unparseable arguments. Those rounds failed because of
/// what the model wrote, not because the provider is struggling — so they
/// must not trip the circuit breaker, and the useful retry is one that
/// feeds the diagnostic back to the model, not a blind re-dispatch.
///
/// The same goes for the clients' own errors about arguments that do not
/// parse, which is what a call cut off by the reply's token limit becomes.
pub fn describes_model_tool_fault(message: &str) -> bool {
    message.contains("not in request.tools")
        || message.contains("Tool call validation failed")
        || message.contains("Failed to parse tool call arguments")
        || message.contains("unparseable arguments")
}

/// Said of a tool call where the provider reported that the reply had
/// reached its token limit.
const AT_THE_LIMIT: &str = "when the reply reached its token limit";

/// Whether an error about a tool call says that the token limit cut the call
/// off, as the provider reported it. An error without that may still be about
/// the limit: not every provider says why a reply ended.
#[must_use]
pub fn names_the_token_limit(message: &str) -> bool {
    message.contains(AT_THE_LIMIT)
}

/// A tool call whose arguments do not parse, with what arrived of them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BrokenToolCall {
    /// The tool the model called.
    pub name: String,
    /// The arguments as they arrived. Not JSON: often the first part of it.
    pub arguments: String,
}

/// A [`BrokenToolCall`] and why it does not parse. A client that hears later
/// why the reply ended, or what it used, holds it until then.
#[cfg(feature = "transport")]
#[derive(Debug)]
pub(crate) struct BrokenCall {
    call: BrokenToolCall,
    why: serde_json::Error,
}

#[cfg(feature = "transport")]
impl BrokenCall {
    pub(crate) fn new(name: &str, arguments: &str, why: serde_json::Error) -> Self {
        Self {
            call: BrokenToolCall {
                name: name.to_owned(),
                arguments: arguments.to_owned(),
            },
            why,
        }
    }

    /// The error it is in a reply that ended, with whether the reply
    /// `reached_limit` and what the provider reported of it.
    pub(crate) fn error(self, reached_limit: bool, usage: Usage) -> LLMError {
        self.into_error(reached_limit, Some(usage))
    }

    /// The error it is when the stream ended before the reply did.
    pub(crate) fn error_without_an_end(self) -> LLMError {
        self.into_error(false, None)
    }

    fn into_error(self, reached_limit: bool, usage: Option<Usage>) -> LLMError {
        LLMError::new(LLMErrorKind::BrokenToolCall {
            call: Box::new(self.call),
            reason: self.why.to_string(),
            reached_limit,
            usage,
        })
    }
}

impl LLMError {
    /// The stream of a reply stopped before the server said that it is over.
    pub(crate) fn ended_early() -> Self {
        Self::stream_error("the stream ended before the reply was complete")
    }

    /// Creates a new LLMError with the given kind.
    #[must_use]
    pub fn new(kind: LLMErrorKind) -> Self {
        Self { kind }
    }

    /// Creates the error for a connection that could not be made, so the
    /// request was never sent.
    #[must_use]
    pub fn connection_failed(message: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::ConnectionFailed {
            message: message.into(),
        })
    }

    /// Whether the request certainly never reached the provider.
    #[must_use]
    pub fn never_sent(&self) -> bool {
        matches!(
            self.kind,
            LLMErrorKind::ConnectionFailed { .. }
                | LLMErrorKind::InvalidConfig { .. }
                | LLMErrorKind::CircuitOpen { .. }
                | LLMErrorKind::ShuttingDown
        )
    }

    /// Creates a network error.
    #[must_use]
    pub fn network(message: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::Network {
            message: message.into(),
        })
    }

    /// Creates a rate limited error.
    #[must_use]
    pub fn rate_limited(retry_after: Duration) -> Self {
        Self::new(LLMErrorKind::RateLimited { retry_after })
    }

    /// Creates an API error.
    #[must_use]
    pub fn api_error(
        status_code: u16,
        message: impl Into<String>,
        error_type: Option<String>,
    ) -> Self {
        Self::new(LLMErrorKind::ApiError {
            status_code,
            message: message.into(),
            error_type,
        })
    }

    /// Creates an authentication failed error.
    #[must_use]
    pub fn authentication_failed(reason: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::AuthenticationFailed {
            reason: reason.into(),
        })
    }

    /// Creates an invalid request error.
    #[must_use]
    pub fn invalid_request(reason: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::InvalidRequest {
            reason: reason.into(),
        })
    }

    /// Creates a stream error.
    #[must_use]
    pub fn stream_error(message: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::StreamError {
            message: message.into(),
        })
    }

    /// Creates the error for a client that panicked mid-request.
    #[must_use]
    pub fn client_panicked(message: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::ClientPanicked {
            message: message.into(),
        })
    }

    /// Creates a parse error.
    #[must_use]
    pub fn parse_error(message: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::ParseError {
            message: message.into(),
        })
    }

    /// Creates a shutting down error.
    #[must_use]
    pub fn shutting_down() -> Self {
        Self::new(LLMErrorKind::ShuttingDown)
    }

    /// Creates an invalid config error.
    #[must_use]
    pub fn invalid_config(field: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::InvalidConfig {
            field: field.into(),
            reason: reason.into(),
        })
    }

    /// Creates a model overloaded error.
    #[must_use]
    pub fn model_overloaded(model: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::ModelOverloaded {
            model: model.into(),
        })
    }

    /// Creates a timeout error.
    #[must_use]
    pub fn timeout(duration: Duration) -> Self {
        Self::new(LLMErrorKind::Timeout { duration })
    }

    /// Creates a circuit-open error.
    ///
    /// ```
    /// use acton_llm::LLMError;
    /// use std::time::Duration;
    ///
    /// let err = LLMError::circuit_open(Duration::from_secs(30), 5);
    ///
    /// assert!(!err.is_retriable(), "retrying is what the breaker exists to stop");
    /// assert_eq!(err.retry_after(), None);
    /// ```
    #[must_use]
    pub fn circuit_open(remaining: Duration, consecutive_failures: u32) -> Self {
        Self::new(LLMErrorKind::CircuitOpen {
            remaining,
            consecutive_failures,
        })
    }

    /// Creates the error for a ChatGPT plan with no usage left.
    #[must_use]
    pub fn plan_limit_reached(message: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::PlanLimitReached {
            message: message.into(),
        })
    }

    /// Creates the error for an API account with no quota or credit left.
    ///
    /// ```
    /// use acton_llm::LLMError;
    ///
    /// let err = LLMError::quota_exhausted("You exceeded your current quota");
    /// assert!(!err.is_retriable(), "waiting does not refill an account");
    /// assert!(err.is_account_state());
    /// assert_eq!(err.retry_after(), None);
    /// ```
    #[must_use]
    pub fn quota_exhausted(message: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::QuotaExhausted {
            message: message.into(),
        })
    }

    /// Creates the error for an account that may not use its ChatGPT plan
    /// in other apps.
    #[must_use]
    pub fn plan_not_eligible(message: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::PlanNotEligible {
            message: message.into(),
        })
    }

    /// Creates the error for a sign-in that is missing or has ended.
    ///
    /// ```
    /// use acton_llm::LLMError;
    ///
    /// let err = LLMError::sign_in_required("the session was disconnected");
    /// assert!(!err.is_transient(), "only the person can sign in again");
    /// ```
    #[must_use]
    pub fn sign_in_required(reason: impl Into<String>) -> Self {
        Self::new(LLMErrorKind::SignInRequired {
            reason: reason.into(),
        })
    }

    /// Returns true when the failure is about the person's account and
    /// says nothing about whether the provider is working: a ChatGPT plan
    /// that has run out, an account that may not use its plan in other
    /// apps, or a sign-in that is missing or has ended.
    ///
    /// The service answered correctly, so a circuit breaker should not
    /// count these against it.
    ///
    /// ```
    /// use acton_llm::LLMError;
    ///
    /// assert!(LLMError::plan_limit_reached("try again later").is_account_state());
    /// assert!(!LLMError::network("connection reset").is_account_state());
    /// ```
    #[must_use]
    pub fn is_account_state(&self) -> bool {
        matches!(
            self.kind,
            LLMErrorKind::PlanLimitReached { .. }
                | LLMErrorKind::QuotaExhausted { .. }
                | LLMErrorKind::PlanNotEligible { .. }
                | LLMErrorKind::SignInRequired { .. }
        )
    }

    /// Whether a provider that is down or overloaded could cause this.
    ///
    /// `false` for a request that the provider understood and refused: it
    /// does not know the model or the key, the conversation is too long, or
    /// [the account](Self::is_account_state) does not allow it. The next
    /// request can be served, so a circuit breaker should not count these.
    /// Nor do they show that the provider works: a proxy in front of a server
    /// that is down can refuse a request too.
    ///
    /// ```
    /// use acton_llm::LLMError;
    ///
    /// assert!(LLMError::api_error(503, "unavailable", None).is_the_providers_failure());
    /// assert!(!LLMError::api_error(404, "no such model", None).is_the_providers_failure());
    /// ```
    #[must_use]
    pub fn is_the_providers_failure(&self) -> bool {
        match &self.kind {
            LLMErrorKind::ApiError { status_code, .. } => {
                !matches!(status_code, 400..=499) || matches!(status_code, 408 | 429)
            }
            LLMErrorKind::Network { .. }
            | LLMErrorKind::ConnectionFailed { .. }
            | LLMErrorKind::RateLimited { .. }
            | LLMErrorKind::StreamError { .. }
            | LLMErrorKind::ClientPanicked { .. }
            | LLMErrorKind::ParseError { .. }
            | LLMErrorKind::ModelOverloaded { .. }
            | LLMErrorKind::Timeout { .. } => true,
            LLMErrorKind::AuthenticationFailed { .. }
            | LLMErrorKind::InvalidRequest { .. }
            | LLMErrorKind::InvalidConfig { .. }
            | LLMErrorKind::BrokenToolCall { .. }
            | LLMErrorKind::ShuttingDown
            | LLMErrorKind::CircuitOpen { .. }
            | LLMErrorKind::PlanLimitReached { .. }
            | LLMErrorKind::QuotaExhausted { .. }
            | LLMErrorKind::PlanNotEligible { .. }
            | LLMErrorKind::SignInRequired { .. } => false,
        }
    }

    /// Returns true if this error is retriable.
    #[must_use]
    pub fn is_retriable(&self) -> bool {
        matches!(
            self.kind,
            LLMErrorKind::Network { .. }
                | LLMErrorKind::ConnectionFailed { .. }
                | LLMErrorKind::RateLimited { .. }
                | LLMErrorKind::ModelOverloaded { .. }
                | LLMErrorKind::Timeout { .. }
                | LLMErrorKind::ApiError {
                    status_code: 500..=599,
                    ..
                }
        )
    }

    /// Returns true when re-dispatching the whole request may succeed.
    ///
    /// A superset of [`is_retriable`](Self::is_retriable): a stream that
    /// died mid-flight ([`LLMErrorKind::StreamError`]) is not something the
    /// provider retries in place — partial tokens already went out — but a
    /// caller that owns the whole round can safely run the round again from
    /// scratch. Permanent failures (bad credentials, an invalid request, an
    /// unparseable response) stay non-transient: they would fail identically
    /// on every retry.
    #[must_use]
    pub fn is_transient(&self) -> bool {
        self.is_retriable() || matches!(self.kind, LLMErrorKind::StreamError { .. })
    }

    /// Returns the retry-after duration if this is a rate limit error.
    #[must_use]
    pub fn retry_after(&self) -> Option<Duration> {
        match &self.kind {
            LLMErrorKind::RateLimited { retry_after } => Some(*retry_after),
            _ => None,
        }
    }
}

impl fmt::Display for LLMError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            LLMErrorKind::Network { message } => {
                write!(
                    f,
                    "network error communicating with LLM API: {}; check network connectivity",
                    message
                )
            }
            LLMErrorKind::ConnectionFailed { message } => {
                write!(
                    f,
                    "network error communicating with LLM API: {}; check network connectivity",
                    message
                )
            }
            LLMErrorKind::RateLimited { retry_after } => {
                write!(
                    f,
                    "rate limit exceeded; retry after {} seconds",
                    retry_after.as_secs()
                )
            }
            LLMErrorKind::ApiError {
                status_code,
                message,
                error_type,
            } => {
                if let Some(error_type) = error_type {
                    write!(
                        f,
                        "API error (HTTP {}): {} (type: {})",
                        status_code, message, error_type
                    )
                } else {
                    write!(f, "API error (HTTP {}): {}", status_code, message)
                }
            }
            LLMErrorKind::AuthenticationFailed { reason } => {
                write!(
                    f,
                    "authentication failed: {}; verify API key is valid",
                    reason
                )
            }
            LLMErrorKind::InvalidRequest { reason } => {
                write!(f, "invalid request: {}; check request parameters", reason)
            }
            LLMErrorKind::StreamError { message } => {
                write!(f, "streaming error: {}", message)
            }
            LLMErrorKind::ClientPanicked { message } => {
                write!(
                    f,
                    "the model client panicked: {}; this is a bug in the client",
                    message
                )
            }
            LLMErrorKind::ParseError { message } => {
                write!(f, "failed to parse API response: {}", message)
            }
            LLMErrorKind::BrokenToolCall {
                call,
                reason,
                reached_limit,
                ..
            } => {
                write!(
                    f,
                    "failed to parse API response: tool call `{}` supplied unparseable arguments",
                    call.name
                )?;
                if *reached_limit {
                    write!(f, " {AT_THE_LIMIT}")?;
                }
                write!(f, ": {reason}")
            }
            LLMErrorKind::ShuttingDown => {
                write!(
                    f,
                    "LLM provider is shutting down; cannot accept new requests"
                )
            }
            LLMErrorKind::InvalidConfig { field, reason } => {
                write!(f, "invalid configuration for '{}': {}", field, reason)
            }
            LLMErrorKind::ModelOverloaded { model } => {
                write!(
                    f,
                    "model '{}' is overloaded; retry after a short delay",
                    model
                )
            }
            LLMErrorKind::Timeout { duration } => {
                write!(f, "request timed out after {} seconds", duration.as_secs())
            }
            LLMErrorKind::CircuitOpen {
                remaining,
                consecutive_failures,
            } => {
                write!(
                    f,
                    "circuit breaker is open after {consecutive_failures} consecutive failures; \
                     refusing requests for another {:.1}s. Configure a failover chain, widen the \
                     breaker, or turn it off with `enabled = false` under \
                     [providers.<name>.circuit_breaker]",
                    remaining.as_secs_f64()
                )
            }
            LLMErrorKind::PlanLimitReached { message } => {
                write!(
                    f,
                    "ChatGPT plan limit reached: {message}; review your plan's limit and this \
                     app's limit at https://chatgpt.com/settings/usage"
                )
            }
            LLMErrorKind::QuotaExhausted { message } => {
                write!(
                    f,
                    "the account has no quota left: {message}; check the plan and billing \
                     of the account this key belongs to"
                )
            }
            LLMErrorKind::PlanNotEligible { message } => {
                write!(
                    f,
                    "this ChatGPT account cannot use its plan here: {message}; use another \
                     account or an API key"
                )
            }
            LLMErrorKind::SignInRequired { reason } => {
                write!(f, "sign-in needed: {reason}; sign in again to continue")
            }
        }
    }
}

impl std::error::Error for LLMError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn network_error_display() {
        let error = LLMError::network("connection refused");

        let message = error.to_string();
        assert!(message.contains("network error"));
        assert!(message.contains("connection refused"));
    }

    #[test]
    fn rate_limited_error_display() {
        let error = LLMError::rate_limited(Duration::from_secs(30));

        let message = error.to_string();
        assert!(message.contains("rate limit"));
        assert!(message.contains("30"));
    }

    #[test]
    fn api_error_with_type_display() {
        let error = LLMError::api_error(
            400,
            "invalid model parameter",
            Some("invalid_request_error".to_string()),
        );

        let message = error.to_string();
        assert!(message.contains("400"));
        assert!(message.contains("invalid model parameter"));
        assert!(message.contains("invalid_request_error"));
    }

    #[test]
    fn api_error_without_type_display() {
        let error = LLMError::api_error(500, "internal server error", None);

        let message = error.to_string();
        assert!(message.contains("500"));
        assert!(message.contains("internal server error"));
        assert!(!message.contains("type:"));
    }

    #[test]
    fn a_refused_request_is_not_the_providers_failure() {
        let after = Duration::from_secs(1);
        for down in [
            LLMError::network("lost"),
            LLMError::connection_failed("nobody is there"),
            LLMError::rate_limited(after),
            LLMError::stream_error("cut off"),
            LLMError::api_error(500, "oops", None),
            LLMError::api_error(408, "too slow", None),
            LLMError::api_error(302, "elsewhere", None),
        ] {
            assert!(down.is_the_providers_failure(), "{down:?}");
        }
        for refused in [
            LLMError::authentication_failed("no"),
            LLMError::invalid_request("too long"),
            LLMError::api_error(400, "no", None),
            LLMError::api_error(403, "no", None),
            LLMError::api_error(404, "no such model", None),
            LLMError::api_error(413, "too large", None),
            LLMError::plan_limit_reached("used up"),
            LLMError::circuit_open(after, 5),
        ] {
            assert!(!refused.is_the_providers_failure(), "{refused:?}");
        }
    }

    #[test]
    fn is_retriable_for_network_errors() {
        assert!(LLMError::network("timeout").is_retriable());
    }

    #[test]
    fn is_retriable_for_rate_limited() {
        assert!(LLMError::rate_limited(Duration::from_secs(10)).is_retriable());
    }

    #[test]
    fn is_retriable_for_server_errors() {
        assert!(LLMError::api_error(500, "internal error", None).is_retriable());
        assert!(LLMError::api_error(503, "service unavailable", None).is_retriable());
    }

    #[test]
    fn is_not_retriable_for_client_errors() {
        assert!(!LLMError::api_error(400, "bad request", None).is_retriable());
        assert!(!LLMError::api_error(401, "unauthorized", None).is_retriable());
    }

    #[test]
    fn is_not_retriable_for_auth_errors() {
        assert!(!LLMError::authentication_failed("invalid key").is_retriable());
    }

    #[test]
    fn transient_covers_broken_streams_but_not_permanent_failures() {
        assert!(LLMError::stream_error("error decoding response body").is_transient());
        assert!(LLMError::network("connection reset").is_transient());
        assert!(LLMError::api_error(503, "service unavailable", None).is_transient());
        assert!(!LLMError::api_error(400, "bad request", None).is_transient());
        assert!(!LLMError::authentication_failed("invalid key").is_transient());
        assert!(!LLMError::parse_error("garbled chunk").is_transient());
    }

    #[test]
    fn retry_after_returns_duration_for_rate_limited() {
        let error = LLMError::rate_limited(Duration::from_secs(60));
        assert_eq!(error.retry_after(), Some(Duration::from_secs(60)));
    }

    #[test]
    fn retry_after_returns_none_for_other_errors() {
        let error = LLMError::network("connection refused");
        assert_eq!(error.retry_after(), None);
    }

    #[test]
    fn errors_are_clone() {
        let error1 = LLMError::shutting_down();
        let error2 = error1.clone();
        assert_eq!(error1, error2);
    }

    #[test]
    fn errors_are_eq() {
        let error1 = LLMError::shutting_down();
        let error2 = LLMError::shutting_down();
        assert_eq!(error1, error2);

        let error3 = LLMError::network("different");
        assert_ne!(error1, error3);
    }

    #[test]
    fn timeout_error_display() {
        let error = LLMError::timeout(Duration::from_secs(120));

        let message = error.to_string();
        assert!(message.contains("timed out"));
        assert!(message.contains("120"));
    }

    #[test]
    fn model_overloaded_is_retriable() {
        let error = LLMError::model_overloaded("claude-3-opus-20240229");
        assert!(error.is_retriable());
    }

    #[test]
    fn a_connection_that_could_not_be_made_was_never_sent_and_can_be_retried() {
        let error = LLMError::connection_failed("connection refused");
        assert!(error.never_sent());
        assert!(error.is_retriable());
        assert!(error.to_string().contains("connection refused"));

        // A failure after the connection was made says nothing either way.
        assert!(!LLMError::network("connection reset").never_sent());
        assert!(!LLMError::timeout(Duration::from_secs(1)).never_sent());
    }

    #[test]
    fn a_client_panic_is_its_own_kind_and_says_nothing_about_delivery() {
        let error = LLMError::client_panicked("index out of bounds");
        assert!(matches!(error.kind, LLMErrorKind::ClientPanicked { .. }));
        assert!(error.to_string().contains("index out of bounds"));
        // The request may have gone out before the panic.
        assert!(!error.never_sent());
        // A bug fails the same way again.
        assert!(!error.is_retriable());
        assert!(!error.is_transient());
        assert_eq!(error.retry_after(), None);
    }
}
