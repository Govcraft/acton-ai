//! A string that must not be printed.

use serde::{Deserialize, Serialize};
use std::fmt;

/// A token, a code verifier or another value that is a credential.
///
/// `Debug` never shows it. It serializes as the plain string, which only
/// the credential store does; reading it anywhere else goes through
/// [`expose`](Self::expose), so that each such place can be found.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct Secret(String);

impl Secret {
    pub(crate) fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub(crate) fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[redacted]")
    }
}
