//! A request or a reply that failed, as the error a caller can act on.

use crate::error::LLMError;
use crate::openai::{is_out_of_quota, NAMED_REFUSALS};
use crate::ExtraBody;
use serde::Deserialize;
use serde_json::Value;
use std::time::Duration;

/// A response that was not a success, read once.
pub(super) struct Failure {
    pub(super) status: u16,
    /// `error.code`, when the body is the API's error object.
    code: Option<String>,
    /// `error.type`, the broad kind of failure.
    kind: Option<String>,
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
    #[serde(default, rename = "type")]
    kind: Option<Value>,
    #[serde(default)]
    param: Option<Value>,
    #[serde(default)]
    message: Option<String>,
}

impl Failure {
    pub(super) async fn read(response: reqwest::Response, sent: Option<&str>) -> Self {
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
        let body = crate::openai::without_key(&body, sent);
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
        let (code, kind, param, message) = match error {
            Some(error) => (
                text_of(error.code),
                text_of(error.kind),
                text_of(error.param),
                error.message,
            ),
            None => (None, None, None, detail.map(str::to_owned)),
        };
        Self {
            status,
            code,
            kind,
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

    /// The failure of a request that was authorized with an API key and
    /// carried the fields of `extra`.
    ///
    /// The kinds are those the Chat Completions client reports, so that a
    /// caller need not know which API was used.
    pub(super) fn into_key_error(self, extra: &ExtraBody) -> LLMError {
        let (code, kind) = (self.code.as_deref(), self.kind.as_deref());
        let described = self.described();
        if self.status == 401
            || code == Some("invalid_api_key")
            || matches!(kind, Some("authentication_error" | "invalid_api_key"))
        {
            LLMError::authentication_failed(described)
        } else if is_out_of_quota(code) || is_out_of_quota(kind) {
            LLMError::quota_exhausted(described)
        } else if let Some(code) = code.filter(|code| NAMED_REFUSALS.contains(code)) {
            LLMError::api_error(self.status, described, Some(code.to_owned()))
        } else if self.status == 429 {
            LLMError::rate_limited(self.retry_after.unwrap_or(Duration::from_secs(60)))
        } else if self.status == 400 || kind == Some("invalid_request_error") {
            LLMError::invalid_request(match self.refused_extra(extra) {
                Some(key) => format!(
                    "{described}. `extra_body.{key}` is from your settings. If it is a field of \
                     Chat Completions, move the provider to that API with \
                     api = \"chat-completions\""
                ),
                None => described,
            })
        } else {
            LLMError::api_error(self.status, described, self.kind.or(self.code))
        }
    }

    /// The field of `extra` the API refused, when it named one of them.
    fn refused_extra(&self, extra: &ExtraBody) -> Option<String> {
        // `text.verbosity` and `items[0]` are about their first part.
        let named = self.param.as_deref()?.split(['.', '[']).next()?;
        extra
            .as_object()
            .contains_key(named)
            .then(|| named.to_owned())
    }

    /// The failure of a request on a person's ChatGPT plan.
    pub(super) fn into_plan_error(self) -> LLMError {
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
            (code, _) if is_out_of_quota(code) => LLMError::quota_exhausted(described),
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
        kind: text_of(error.kind),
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
            Failure { status, ..failure }.into_plan_error()
        }
        // Waiting does not refill an account, so it is not run again.
        code if is_out_of_quota(code) => LLMError::quota_exhausted(failure.described()),
        // The request itself, as when it is refused before the stream opens:
        // the same one fails again.
        Some(code) if NAMED_REFUSALS.contains(&code) => {
            LLMError::api_error(400, failure.described(), Some(code.to_owned()))
        }
        Some(code) => LLMError::stream_error(format!(
            "the response failed: {} (code: {code})",
            failure.described()
        )),
        None => LLMError::stream_error(format!("the response failed: {}", failure.described())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::LLMErrorKind;
    use serde_json::json;

    #[test]
    fn a_conversation_too_long_is_named_when_the_stream_has_opened_too() {
        let error = in_band_failure(Some(&json!({
            "code": "context_length_exceeded",
            "message": "Your input exceeds the context window of this model.",
        })));
        assert!(
            matches!(
                error.kind,
                LLMErrorKind::ApiError { status_code: 400, error_type: Some(ref code), .. }
                    if code == "context_length_exceeded"
            ),
            "{error}"
        );
        assert!(!error.is_transient(), "the same request fails again");

        // Anything else that ends a stream may pass.
        let failed = in_band_failure(Some(&json!({"code": "server_error", "message": "oh"})));
        assert!(failed.is_transient());
    }
}
