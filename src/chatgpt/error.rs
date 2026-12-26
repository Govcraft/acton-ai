//! What can go wrong while signing in, staying signed in and signing out.

use std::fmt;
use std::path::PathBuf;

/// An error from Sign in with ChatGPT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatGptError {
    /// The specific error that occurred
    pub kind: ChatGptErrorKind,
}

/// Specific sign-in errors.
///
/// Marked `#[non_exhaustive]`: match with a wildcard arm.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChatGptErrorKind {
    /// Nobody is signed in on this machine for this app.
    NotSignedIn,
    /// The person declined in the browser.
    Declined,
    /// The person signed in, and the sign-in does not include permission
    /// to use their ChatGPT plan. No request may be made with it.
    PlanNotEnabled,
    /// The browser came back with a `state` that is not this attempt's.
    /// The result is discarded: it may not be an answer to our request.
    StateMismatch,
    /// Nobody finished the sign-in in the browser in time.
    TimedOut,
    /// The app gave the sign-in up before the person finished.
    Cancelled,
    /// OpenAI's sign-in page reported an error.
    Authorization {
        /// The OAuth error code
        error: String,
        /// What the page said about it, when it said anything
        description: Option<String>,
    },
    /// The ID token that came back did not pass a check.
    IdToken {
        /// Which check, in words
        reason: String,
    },
    /// The account that signed in is not the saved account that was being
    /// signed in again. The saved credentials are left as they were.
    AccountMismatch,
    /// The token endpoint refused a request.
    TokenEndpoint {
        /// HTTP status
        status: u16,
        /// The OAuth error code, when the body had one
        code: Option<String>,
        /// What the endpoint said
        message: String,
    },
    /// The sign-in can no longer be renewed: it expired, was revoked, or
    /// the person disconnected the app. They have to sign in again.
    SessionEnded {
        /// The error code that said so
        code: String,
    },
    /// OpenAI could not be reached.
    Network {
        /// Description of the failure
        message: String,
    },
    /// A credential file could not be read or written.
    Store {
        /// The file or folder
        path: PathBuf,
        /// What the system said
        message: String,
    },
    /// The local address the browser returns to could not be opened.
    Listener {
        /// What the system said
        message: String,
    },
    /// The system's secure random source or a digest was not available.
    Crypto,
    /// An address that tokens would be sent to is not OpenAI's.
    Endpoint {
        /// The address
        url: String,
        /// Why it is refused
        reason: String,
    },
    /// The runtime is stopping.
    ShuttingDown,
}

impl ChatGptError {
    /// Creates an error of the given kind.
    #[must_use]
    pub fn new(kind: ChatGptErrorKind) -> Self {
        Self { kind }
    }

    pub(crate) fn id_token(reason: impl Into<String>) -> Self {
        Self::new(ChatGptErrorKind::IdToken {
            reason: reason.into(),
        })
    }

    pub(crate) fn network(message: impl fmt::Display) -> Self {
        Self::new(ChatGptErrorKind::Network {
            message: message.to_string(),
        })
    }

    pub(crate) fn store(path: impl Into<PathBuf>, message: impl fmt::Display) -> Self {
        Self::new(ChatGptErrorKind::Store {
            path: path.into(),
            message: message.to_string(),
        })
    }

    /// Whether signing in again is what fixes this.
    #[must_use]
    pub fn needs_sign_in(&self) -> bool {
        matches!(
            self.kind,
            ChatGptErrorKind::NotSignedIn | ChatGptErrorKind::SessionEnded { .. }
        )
    }
}

impl From<ChatGptErrorKind> for ChatGptError {
    fn from(kind: ChatGptErrorKind) -> Self {
        Self::new(kind)
    }
}

impl fmt::Display for ChatGptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use ChatGptErrorKind as Kind;
        match &self.kind {
            Kind::NotSignedIn => write!(f, "not signed in with ChatGPT"),
            Kind::Declined => write!(f, "the sign-in was declined in the browser"),
            Kind::PlanNotEnabled => write!(
                f,
                "signed in, but without permission to use the ChatGPT plan; sign in again and \
                 allow plan usage, or use an API key"
            ),
            Kind::StateMismatch => write!(
                f,
                "the browser returned an answer that does not belong to this sign-in; it was \
                 discarded"
            ),
            Kind::TimedOut => write!(f, "the sign-in was not finished in the browser in time"),
            Kind::Cancelled => write!(f, "the sign-in was cancelled"),
            Kind::Authorization { error, description } => match description {
                Some(description) => write!(f, "sign-in failed: {description} ({error})"),
                None => write!(f, "sign-in failed: {error}"),
            },
            Kind::IdToken { reason } => {
                write!(
                    f,
                    "the identity OpenAI returned could not be trusted: {reason}"
                )
            }
            Kind::AccountMismatch => write!(
                f,
                "a different ChatGPT account signed in than the saved one; the saved sign-in \
                 was left as it was"
            ),
            Kind::TokenEndpoint {
                status,
                code,
                message,
            } => match code {
                Some(code) => write!(
                    f,
                    "OpenAI refused the sign-in (HTTP {status}, {code}): {message}"
                ),
                None => write!(f, "OpenAI refused the sign-in (HTTP {status}): {message}"),
            },
            Kind::SessionEnded { code } => {
                write!(f, "the ChatGPT sign-in has ended ({code}); sign in again")
            }
            Kind::Network { message } => write!(f, "could not reach OpenAI: {message}"),
            Kind::Store { path, message } => {
                write!(f, "credential file {}: {message}", path.display())
            }
            Kind::Listener { message } => write!(
                f,
                "could not open the local address the browser returns to: {message}"
            ),
            Kind::Crypto => write!(f, "the system's secure random source is not available"),
            Kind::Endpoint { url, reason } => write!(f, "refusing to use {url}: {reason}"),
            Kind::ShuttingDown => write!(f, "the runtime is shutting down"),
        }
    }
}

impl std::error::Error for ChatGptError {}
