//! A request or a reply that failed, as the error a caller can act on.

use crate::error::LLMError;
use serde::Deserialize;
use serde_json::Value;
use std::time::Duration;

/// A response that was not a success, read once.
pub(super) struct Failure {
    pub(super) status: u16,
    /// `error.code`, when the body is the API's error object.
    code: Option<String>,
    /// `error.param`, which names the unsupported part of a request.
    param: Option<String>,
    /// The API's message, or the body as text when it has another shape.
    message: String,
    request_id: Option<String>,
    retry_after: Option<Duration>,
}

/// The parts of the API's error object this client reads.
#[derive(Debug, Default, Deserialize)]
struct ErrorObject {
    #[serde(default)]
    code: Option<Value>,
    #[serde(default)]
    param: Option<Value>,
    #[serde(default)]
    message: Option<String>,
}

impl Failure {
    pub(super) async fn read(response: reqwest::Response, sent: &str) -> Self {
        let status = response.status().as_u16();
        let header = |name: &str| {
            response
                .headers()
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
        };
        let request_id = header("x-request-id");
        let retry_after = header("retry-after")
            .and_then(|seconds| seconds.parse().ok())
            .map(Duration::from_secs);
        let body = response.text().await.unwrap_or_default();
        // A server that refuses a token may quote it back.
        let body = crate::openai::without_key(&body, Some(sent));
        let mut failure = Self::of_body(status, &body);
        failure.request_id = request_id;
        failure.retry_after = retry_after;
        failure
    }

    /// Reads a body that is the API's `{"error": {...}}`, the admission
    /// check's `{"detail": "..."}`, or anything else.
    fn of_body(status: u16, body: &str) -> Self {
        let parsed: Option<Value> = serde_json::from_str(body).ok();
        let error = parsed
            .as_ref()
            .and_then(|value| value.get("error"))
            .and_then(|error| ErrorObject::deserialize(error).ok());
        let detail = parsed
            .as_ref()
            .and_then(|value| value.get("detail"))
            .and_then(Value::as_str);
        let (code, param, message) = match error {
            Some(error) => (text_of(error.code), text_of(error.param), error.message),
            None => (None, None, detail.map(str::to_owned)),
        };
        Self {
            status,
            code,
            param,
            message: message
                .filter(|message| !message.trim().is_empty())
                .unwrap_or_else(|| {
                    if body.trim().is_empty() {
                        format!("HTTP {status} with no explanation")
                    } else {
                        body.to_owned()
                    }
                }),
            request_id: None,
            retry_after: None,
        }
    }

    /// The message with what a person needs to report the failure.
    fn described(&self) -> String {
        let mut text = self.message.clone();
        if let Some(param) = &self.param {
            text.push_str(&format!(" (parameter: {param})"));
        }
        if let Some(request_id) = &self.request_id {
            text.push_str(&format!(" (request ID: {request_id})"));
        }
        text
    }

    pub(super) fn into_error(self) -> LLMError {
        let described = self.described();
        match (self.code.as_deref(), self.status) {
            (Some("subscription_sharing_usage_limit_exceeded"), _) => {
                LLMError::plan_limit_reached(described)
            }
            (Some("subscription_sharing_user_not_eligible"), _) => {
                LLMError::plan_not_eligible(described)
            }
            (Some("subscription_sharing_unsupported_capability"), _) => {
                LLMError::invalid_request(described)
            }
            (Some("subscription_sharing_invalid_user"), _) | (_, 401) => {
                LLMError::sign_in_required(format!(
                    "OpenAI did not accept the sign-in: {described}"
                ))
            }
            // An account with nothing left to spend. Waiting does not help,
            // so it is not retried.
            (Some("insufficient_quota"), _) => LLMError::quota_exhausted(described),
            // Any other 429 is a rate limit, whatever code it carries: the
            // plan limit is matched above. It is waited out and retried.
            (_, 429) => LLMError::rate_limited(self.retry_after.unwrap_or(Duration::from_secs(60))),
            (None, 400) => LLMError::invalid_request(described),
            // Everything else keeps its status and code. A 503, such as
            // `subscription_sharing_usage_unavailable`, is retried with
            // backoff by whoever dispatches; a 403 is not.
            (code, status) => LLMError::api_error(status, described, code.map(str::to_owned)),
        }
    }
}

/// An error field that is a string, or a number written as one.
fn text_of(value: Option<Value>) -> Option<String> {
    match value? {
        Value::String(text) => Some(text),
        Value::Null => None,
        other => Some(other.to_string()),
    }
}

/// A failure reported inside a stream that had already opened with a
/// success status: a usage limit can arrive this way.
pub(super) fn in_band_failure(error: Option<&Value>) -> LLMError {
    let error = error
        .and_then(|error| ErrorObject::deserialize(error).ok())
        .unwrap_or_default();
    let code = text_of(error.code);
    let failure = Failure {
        // Only the code decides the kind of an in-band failure. Without
        // one it is a stream that failed, which a caller may run again.
        status: 0,
        param: text_of(error.param),
        message: error
            .message
            .unwrap_or_else(|| "the response failed without saying why".to_owned()),
        request_id: None,
        retry_after: None,
        code,
    };
    match failure.code.as_deref() {
        Some(code)
            if code.starts_with("subscription_sharing_") || code.starts_with("chatpass_") =>
        {
            let status = match code {
                "subscription_sharing_usage_unavailable"
                | "subscription_sharing_user_unavailable" => 503,
                _ => 403,
            };
            Failure { status, ..failure }.into_error()
        }
        Some(code) => LLMError::stream_error(format!(
            "the response failed: {} (code: {code})",
            failure.described()
        )),
        None => LLMError::stream_error(format!("the response failed: {}", failure.described())),
    }
}
