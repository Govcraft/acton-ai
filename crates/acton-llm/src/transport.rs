//! What went wrong between a client and its server, before anything of the
//! provider's own can be read.

use std::time::Duration;

use crate::error::LLMError;

/// Why a request that was `allowed` this long got no response.
pub(crate) fn no_response(error: &reqwest::Error, allowed: Duration) -> LLMError {
    // The system can give up on a connection too, and says that it timed
    // out. Nothing was sent then, and not after the time that was allowed.
    if error.is_connect() {
        LLMError::connection_failed(format!("request failed: {error}"))
    } else if error.is_timeout() {
        LLMError::timeout(allowed)
    } else {
        LLMError::network(format!("request failed: {error}"))
    }
}

/// Why a response that had begun was not read to its end. `otherwise` says
/// what it was when the time `allowed` was not over.
pub(crate) fn not_read(
    error: &reqwest::Error,
    allowed: Duration,
    otherwise: impl FnOnce(&reqwest::Error) -> LLMError,
) -> LLMError {
    if error.is_timeout() {
        LLMError::timeout(allowed)
    } else {
        otherwise(error)
    }
}
