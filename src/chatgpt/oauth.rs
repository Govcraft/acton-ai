//! The parts of the sign-in that are pure: what to ask OpenAI for, and
//! whether to believe what comes back.
//!
//! Everything here follows OpenAI's documented flow for open-source apps,
//! <https://developers.openai.com/siwc/token-sharing-open-source/sign-in>.
//! Nothing in this module touches the network, a file or a clock.

use super::crypto;
use super::error::{ChatGptError, ChatGptErrorKind};
use super::secret::Secret;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use serde::Deserialize;
use std::collections::HashMap;
use url::Url;

/// The client ID that starts a first registration. Never saved and never
/// used at the token endpoint: the callback returns the ID to keep.
pub(crate) const REGISTRATION_CLIENT_ID: &str = "dynamic_agent_client";

/// Identity scopes, and the scopes ChatGPT plan usage needs.
pub(crate) const SCOPES: &str =
    "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";

/// The scope without which no request may use the person's plan.
pub(crate) const PLAN_SCOPE: &str = "chatgpt.tokens.use.direct";

/// The path the browser returns to. Only the port may vary between
/// sign-ins.
pub(crate) const CALLBACK_PATH: &str = "/auth/callback";

/// Where OpenAI's sign-in and API live.
///
/// [`Endpoints::openai`] is the only value an application should use.
/// Another set exists so that the flow can be tested against a local
/// stand-in; access and refresh tokens go wherever these addresses say, so
/// they are checked by [`validate`](Self::validate) before any use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoints {
    /// The issuer an ID token must name.
    pub issuer: String,
    /// The page the browser opens.
    pub authorize: String,
    /// Where a code or a refresh token is exchanged.
    pub token: String,
    /// The keys ID tokens are signed with.
    pub jwks: String,
    /// The discovery document, read for the revocation endpoint.
    pub discovery: String,
    /// The resource the tokens are for, and the API's base URL.
    pub api: String,
}

impl Endpoints {
    /// OpenAI's production endpoints, as its documentation gives them.
    #[must_use]
    pub fn openai() -> Self {
        Self {
            issuer: "https://auth.openai.com".into(),
            authorize: "https://auth.openai.com/api/accounts/authorize".into(),
            token: "https://auth.openai.com/api/accounts/oauth/token".into(),
            jwks: "https://auth.openai.com/.well-known/jwks.json".into(),
            discovery: "https://auth.openai.com/.well-known/openid-configuration".into(),
            api: "https://api.openai.com/v1".into(),
        }
    }

    /// Endpoints of a stand-in at `base`, such as `http://127.0.0.1:4000`,
    /// for tests.
    #[must_use]
    pub fn stand_in(base: &str) -> Self {
        let base = base.trim_end_matches('/');
        Self {
            issuer: base.into(),
            authorize: format!("{base}/api/accounts/authorize"),
            token: format!("{base}/api/accounts/oauth/token"),
            jwks: format!("{base}/.well-known/jwks.json"),
            discovery: format!("{base}/.well-known/openid-configuration"),
            api: format!("{base}/v1"),
        }
    }

    /// Checks that every address is OpenAI's own over https, or a loopback
    /// address.
    ///
    /// # Errors
    ///
    /// [`ChatGptErrorKind::Endpoint`] naming the first address that is
    /// neither.
    pub fn validate(&self) -> Result<(), ChatGptError> {
        [
            &self.issuer,
            &self.authorize,
            &self.token,
            &self.jwks,
            &self.discovery,
            &self.api,
        ]
        .into_iter()
        .try_for_each(|url| token_may_go_to(url))
    }
}

impl Default for Endpoints {
    fn default() -> Self {
        Self::openai()
    }
}

/// Whether a person's ChatGPT token may be sent to `url`.
///
/// It may go to OpenAI's own hosts over https, and to this machine, which
/// is where a test's stand-in runs. Anywhere else would hand the person's
/// plan to whoever runs that server, and a configuration file is not
/// always written by the person who runs the program: a cloned repository
/// can carry one.
///
/// # Errors
///
/// [`ChatGptErrorKind::Endpoint`] with the reason.
pub(crate) fn token_may_go_to(url: &str) -> Result<(), ChatGptError> {
    let refuse = |reason: &str| {
        Err(ChatGptError::new(ChatGptErrorKind::Endpoint {
            url: url.to_string(),
            reason: reason.to_string(),
        }))
    };
    let Ok(parsed) = Url::parse(url) else {
        return refuse("it is not a URL");
    };
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return refuse("an address with a user name in it is not OpenAI's");
    }
    let loopback = match parsed.host() {
        Some(url::Host::Ipv4(address)) => address.is_loopback(),
        Some(url::Host::Ipv6(address)) => address.is_loopback(),
        Some(url::Host::Domain(name)) => name == "localhost",
        None => false,
    };
    if loopback {
        return Ok(());
    }
    let openai = matches!(
        parsed.host_str(),
        Some("api.openai.com" | "auth.openai.com")
    );
    match (openai, parsed.scheme()) {
        (true, "https") => Ok(()),
        (true, _) => refuse("OpenAI is only reached over https"),
        (false, _) => refuse(
            "a ChatGPT sign-in is only ever sent to OpenAI (api.openai.com and \
             auth.openai.com); another address would receive the person's token",
        ),
    }
}

/// Base64 for URLs, without padding.
pub(crate) fn b64url(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

fn b64url_decode(text: &str) -> Option<Vec<u8>> {
    URL_SAFE_NO_PAD.decode(text.trim_end_matches('=')).ok()
}

/// The values made fresh for one sign-in attempt and kept until its
/// callback has been handled.
#[derive(Debug, Clone)]
pub(crate) struct Attempt {
    pub(crate) state: String,
    pub(crate) nonce: String,
    pub(crate) verifier: Secret,
    /// The exact callback address, port included, sent again unchanged in
    /// the code exchange.
    pub(crate) redirect_uri: String,
}

impl Attempt {
    /// Fresh random values for a callback on `port`.
    pub(crate) fn new(port: u16) -> Result<Self, ChatGptError> {
        let random = || {
            crypto::random_bytes::<32>()
                .map(|bytes| b64url(&bytes))
                .ok_or(ChatGptError::new(ChatGptErrorKind::Crypto))
        };
        Ok(Self {
            state: random()?,
            nonce: random()?,
            // 64 random bytes are 86 characters, within PKCE's 43 to 128.
            verifier: Secret::new(
                crypto::random_bytes::<64>()
                    .map(|bytes| b64url(&bytes))
                    .ok_or(ChatGptError::new(ChatGptErrorKind::Crypto))?,
            ),
            // The documentation asks for 127.0.0.1, not `localhost`.
            redirect_uri: format!("http://127.0.0.1:{port}{CALLBACK_PATH}"),
        })
    }

    /// The PKCE challenge: the SHA-256 of the verifier.
    fn challenge(&self) -> Result<String, ChatGptError> {
        crypto::sha256(self.verifier.expose().as_bytes())
            .map(|digest| b64url(&digest))
            .ok_or(ChatGptError::new(ChatGptErrorKind::Crypto))
    }
}

/// Who is signing in.
#[derive(Debug, Clone)]
pub(crate) enum Registration {
    /// An account this app has no registration for. `app_name` is shown to
    /// the person, who may edit it before approving.
    New { app_name: String },
    /// A saved registration signing in again.
    Returning {
        client_id: String,
        /// The ID token kept from its last sign-in, which skips the account
        /// chooser. Sent only to the authorization endpoint.
        id_token_hint: Option<Secret>,
        login_hint: Option<String>,
        /// Ask for consent again: the last sign-in did not include
        /// permission to use the plan, and the person is signing in to
        /// allow it.
        ask_consent: bool,
    },
}

impl Registration {
    /// The client ID a callback for this registration must carry, when it
    /// is already known.
    pub(crate) fn known_client_id(&self) -> Option<&str> {
        match self {
            Self::New { .. } => None,
            Self::Returning { client_id, .. } => Some(client_id),
        }
    }
}

/// The address to open in the browser.
///
/// It can carry an ID token as a hint, so it is never logged.
pub(crate) fn authorize_url(
    endpoints: &Endpoints,
    registration: &Registration,
    host_id: &str,
    attempt: &Attempt,
) -> Result<Url, ChatGptError> {
    let mut url = Url::parse(&endpoints.authorize).map_err(|e| {
        ChatGptError::new(ChatGptErrorKind::Endpoint {
            url: endpoints.authorize.clone(),
            reason: e.to_string(),
        })
    })?;
    let challenge = attempt.challenge()?;
    {
        let mut query = url.query_pairs_mut();
        match registration {
            Registration::New { app_name } => {
                query
                    .append_pair("client_id", REGISTRATION_CLIENT_ID)
                    .append_pair("agent_name_hint", app_name);
            }
            Registration::Returning {
                client_id,
                id_token_hint,
                login_hint,
                ask_consent,
            } => {
                query.append_pair("client_id", client_id);
                if *ask_consent {
                    query.append_pair("prompt", "consent");
                }
                if let Some(hint) = id_token_hint {
                    query.append_pair("id_token_hint", hint.expose());
                }
                if let Some(email) = login_hint {
                    query.append_pair("login_hint", email);
                }
            }
        }
        query
            .append_pair("ext_agent_host_id", host_id)
            .append_pair("response_type", "code")
            .append_pair("redirect_uri", &attempt.redirect_uri)
            .append_pair("scope", SCOPES)
            .append_pair("resource", &endpoints.api)
            .append_pair("state", &attempt.state)
            .append_pair("nonce", &attempt.nonce)
            .append_pair("code_challenge_method", "S256")
            .append_pair("code_challenge", &challenge);
    }
    Ok(url)
}

/// What a callback that belongs to this attempt asks for next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Granted {
    pub(crate) code: String,
    /// The client ID to exchange the code with, and to save.
    pub(crate) client_id: String,
}

/// Reads the query of a callback.
///
/// `state` is checked before anything else is believed, an error from the
/// sign-in page ends the attempt without an exchange, and a client ID that
/// differs from the registration being signed in again is refused.
pub(crate) fn read_callback(
    query: &str,
    attempt: &Attempt,
    registration: &Registration,
) -> Result<Granted, ChatGptError> {
    let params: HashMap<String, String> = url::form_urlencoded::parse(query.as_bytes())
        .into_owned()
        .collect();
    let param = |name: &str| params.get(name).filter(|value| !value.is_empty());

    if param("state") != Some(&attempt.state) {
        return Err(ChatGptErrorKind::StateMismatch.into());
    }
    if let Some(error) = param("error") {
        return Err(if error == "access_denied" {
            ChatGptErrorKind::Declined.into()
        } else {
            ChatGptErrorKind::Authorization {
                error: error.clone(),
                description: param("error_description").cloned(),
            }
            .into()
        });
    }
    let Some(code) = param("code") else {
        return Err(ChatGptErrorKind::Authorization {
            error: "no_code".into(),
            description: Some("the browser returned without an authorization code".into()),
        }
        .into());
    };
    let client_id = match (registration.known_client_id(), param("client_id")) {
        // Signing in again: the callback may leave the ID out, and may not
        // name another.
        (Some(saved), None) => saved.to_string(),
        (Some(saved), Some(returned)) if returned == saved => saved.to_string(),
        (Some(_), Some(_)) => {
            return Err(ChatGptErrorKind::Authorization {
                error: "client_id_changed".into(),
                description: Some(
                    "the sign-in returned a different client ID than this registration's".into(),
                ),
            }
            .into())
        }
        (None, Some(issued)) if issued != REGISTRATION_CLIENT_ID => issued.clone(),
        (None, _) => {
            return Err(ChatGptErrorKind::Authorization {
                error: "registration_incomplete".into(),
                description: Some("no client ID was issued for this app".into()),
            }
            .into())
        }
    };
    Ok(Granted {
        code: code.clone(),
        client_id,
    })
}

/// What the token endpoint answers a code exchange or a refresh with.
#[derive(Clone, Deserialize)]
pub(crate) struct TokenResponse {
    pub(crate) access_token: Secret,
    #[serde(default)]
    pub(crate) refresh_token: Option<Secret>,
    #[serde(default)]
    pub(crate) id_token: Option<Secret>,
    #[serde(default, deserialize_with = "lenient_seconds")]
    pub(crate) expires_in: Option<u64>,
    #[serde(default)]
    pub(crate) scope: Option<String>,
    /// Seconds since the epoch before which a refresh is refused.
    #[serde(default, deserialize_with = "lenient_seconds")]
    pub(crate) earliest_refresh_at: Option<u64>,
}

/// Reads a count of seconds however it is written: a number, a number in
/// a string, or a date and time.
///
/// OpenAI's documentation names `earliest_refresh_at` without saying what
/// type it has. By the time this is read the code has been spent, or the
/// refresh token has been replaced, so a value that cannot be read is
/// left out and never fails the response it came in.
fn lenient_seconds<'de, D: serde::Deserializer<'de>>(from: D) -> Result<Option<u64>, D::Error> {
    let value = serde_json::Value::deserialize(from).unwrap_or(serde_json::Value::Null);
    Ok(seconds_in(&value))
}

fn seconds_in(value: &serde_json::Value) -> Option<u64> {
    // Refuses a negative number and one that is not a number at all.
    let whole = |seconds: f64| {
        std::time::Duration::try_from_secs_f64(seconds)
            .ok()
            .map(|time| time.as_secs())
    };
    match value {
        serde_json::Value::Number(number) => {
            number.as_u64().or_else(|| number.as_f64().and_then(whole))
        }
        serde_json::Value::String(text) => {
            let text = text.trim();
            text.parse::<u64>()
                .ok()
                .or_else(|| text.parse::<f64>().ok().and_then(whole))
                .or_else(|| {
                    chrono::DateTime::parse_from_rfc3339(text)
                        .ok()
                        .and_then(|at| u64::try_from(at.timestamp()).ok())
                })
        }
        _ => None,
    }
}

impl TokenResponse {
    /// The granted scopes, sorted.
    pub(crate) fn scopes(&self) -> Vec<String> {
        let mut scopes: Vec<String> = self
            .scope
            .as_deref()
            .unwrap_or_default()
            .split_whitespace()
            .map(str::to_owned)
            .collect();
        scopes.sort();
        scopes
    }
}

/// One of the keys OpenAI signs ID tokens with.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Jwk {
    #[serde(default)]
    kid: Option<String>,
    kty: String,
    #[serde(default)]
    n: Option<String>,
    #[serde(default)]
    e: Option<String>,
}

/// The published key set.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Jwks {
    keys: Vec<Jwk>,
}

/// Who an ID token says signed in, once every check has passed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Identity {
    /// The account's stable identifier.
    pub(crate) subject: String,
    pub(crate) email: Option<String>,
}

/// What an ID token must match.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Expected<'a> {
    pub(crate) issuer: &'a str,
    /// The issued client ID.
    pub(crate) audience: &'a str,
    pub(crate) nonce: &'a str,
    /// Seconds since the epoch.
    pub(crate) now: u64,
}

/// A clock on another machine may be a little ahead of or behind this one.
const CLOCK_LEEWAY_SECS: u64 = 60;

#[derive(Deserialize)]
struct Header {
    alg: String,
    #[serde(default)]
    kid: Option<String>,
}

#[derive(Deserialize)]
struct Claims {
    iss: String,
    aud: Audience,
    exp: u64,
    sub: String,
    #[serde(default)]
    nonce: Option<String>,
    #[serde(default)]
    email: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Audience {
    One(String),
    Many(Vec<String>),
}

/// Checks an ID token as OpenAI's documentation requires: its signature
/// against the published keys, then issuer, audience, expiry and nonce.
///
/// The claims are not read until the signature has been checked.
pub(crate) fn validate_id_token(
    token: &str,
    keys: &Jwks,
    expected: Expected<'_>,
) -> Result<Identity, ChatGptError> {
    let mut parts = token.split('.');
    let (Some(header), Some(payload), Some(signature), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(ChatGptError::id_token("it is not a signed token"));
    };
    let decode = |part: &str, what: &str| {
        b64url_decode(part)
            .ok_or_else(|| ChatGptError::id_token(format!("its {what} is not readable")))
    };
    let header: Header = serde_json::from_slice(&decode(header, "header")?)
        .map_err(|_| ChatGptError::id_token("its header is not readable"))?;
    // One algorithm, named here. A token may not choose a weaker one, and
    // "none" is not a signature.
    if header.alg != "RS256" {
        return Err(ChatGptError::id_token(format!(
            "it is signed with {}, and only RS256 is accepted",
            header.alg
        )));
    }
    let signature = decode(signature, "signature")?;
    let signed = &token[..token.rfind('.').unwrap_or(0)];
    let candidates = keys
        .keys
        .iter()
        .filter(|key| key.kty == "RSA" && (header.kid.is_none() || key.kid == header.kid));
    let verified = candidates.into_iter().any(|key| {
        let (Some(n), Some(e)) = (
            key.n.as_deref().and_then(b64url_decode),
            key.e.as_deref().and_then(b64url_decode),
        ) else {
            return false;
        };
        crypto::rs256_is_valid(&n, &e, signed.as_bytes(), &signature)
    });
    if !verified {
        return Err(ChatGptError::id_token(
            "its signature does not match any of OpenAI's published keys",
        ));
    }

    let claims: Claims = serde_json::from_slice(&decode(payload, "payload")?)
        .map_err(|_| ChatGptError::id_token("its claims are not readable"))?;
    if claims.iss != expected.issuer {
        return Err(ChatGptError::id_token("it was issued by someone else"));
    }
    let for_us = match &claims.aud {
        Audience::One(audience) => audience == expected.audience,
        Audience::Many(audiences) => audiences.iter().any(|a| a == expected.audience),
    };
    if !for_us {
        return Err(ChatGptError::id_token("it was issued for another app"));
    }
    if claims.exp.saturating_add(CLOCK_LEEWAY_SECS) <= expected.now {
        return Err(ChatGptError::id_token("it has expired"));
    }
    if claims.nonce.as_deref() != Some(expected.nonce) {
        return Err(ChatGptError::id_token(
            "it does not answer this sign-in attempt",
        ));
    }
    if claims.sub.trim().is_empty() {
        return Err(ChatGptError::id_token("it names no account"));
    }
    Ok(Identity {
        subject: claims.sub,
        email: claims.email.filter(|email| !email.trim().is_empty()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_time_is_read_however_the_service_writes_it() {
        let read = |json: &str| {
            let body = format!(r#"{{"access_token":"a","earliest_refresh_at":{json}}}"#);
            serde_json::from_str::<TokenResponse>(&body)
                .map(|tokens| tokens.earliest_refresh_at)
                .map_err(|_| "the whole response was refused")
        };
        assert_eq!(read("1790000000"), Ok(Some(1_790_000_000)));
        assert_eq!(read("1790000000.75"), Ok(Some(1_790_000_000)));
        assert_eq!(read(r#""1790000000""#), Ok(Some(1_790_000_000)));
        assert_eq!(read(r#""2026-09-21T14:13:20Z""#), Ok(Some(1_790_000_000)));
        // What cannot be read is left out. The tokens beside it are kept.
        for unreadable in ["null", "-5", "true", r#""soon""#, r#"{"at":1}"#, "[1]"] {
            assert_eq!(read(unreadable), Ok(None), "{unreadable}");
        }
        let absent: TokenResponse = serde_json::from_str(r#"{"access_token":"a"}"#).unwrap();
        assert_eq!(
            (absent.earliest_refresh_at, absent.expires_in),
            (None, None)
        );
        let text: TokenResponse =
            serde_json::from_str(r#"{"access_token":"a","expires_in":"3600"}"#).unwrap();
        assert_eq!(text.expires_in, Some(3600));
    }

    #[test]
    fn consent_is_asked_for_again_only_when_the_plan_was_not_allowed() {
        let attempt = Attempt::new(1455).expect("random values");
        let url = |ask_consent| {
            let registration = Registration::Returning {
                client_id: "oaiapp_test".into(),
                id_token_hint: None,
                login_hint: None,
                ask_consent,
            };
            authorize_url(&Endpoints::openai(), &registration, "urn:uuid:1", &attempt)
                .unwrap()
                .to_string()
        };
        assert!(url(true).contains("prompt=consent"));
        assert!(!url(false).contains("prompt="));
    }

    /// The public half of a key made for these tests. The private half
    /// signs for the stand-in server, in `tests/fixtures`.
    const KEYS: &str = include_str!("../../tests/fixtures/chatgpt_stand_in_jwks.json");
    /// Signed with that key: issuer auth.openai.com, audience `oaiapp_test`,
    /// subject `user-abc`, nonce `nonce-1`, expiring in 2100.
    const GOOD: &str = "eyJhbGciOiJSUzI1NiIsImtpZCI6ImtleS0xIiwidHlwIjoiSldUIn0.eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSIsImF1ZCI6Im9haWFwcF90ZXN0IiwiZXhwIjo0MTAyNDQ0ODAwLCJpYXQiOjE3OTAwMDAwMDAsInN1YiI6InVzZXItYWJjIiwibm9uY2UiOiJub25jZS0xIiwiZW1haWwiOiJwZXJzb25AZXhhbXBsZS5jb20ifQ.B9Hv4xNwSlo6BHtCfKzv09NeimMlgaB-OjGHGpANKRmlrhZ7k6USK6PMlXtHxAiUMlykhOV9PFHcesnjZPaXj54RxHJCR7-uofxq1utN6YAFWpqHauqP6Ycw9IHM6e6zCFcT42Bp11OKwMu3IlX4ijC5Lz2chMXHk1a9KqctCFbcgKVUHrMPRQFRle3S67C4a0rQb6P3BHElVAdykuG4MiMln6een8v-bu6u6RjelzHxaXDQg_8K2Vvzidm1xi63SuWVM8aJhcHjBrou6BJM_wDFdXUxoptycaqTOoiDuPZVRuG5ai3nyTdcaihPf6NGwT7AVjk9euVVogbXLOTadw";
    /// The same, expired in 1970.
    const EXPIRED: &str = "eyJhbGciOiJSUzI1NiIsImtpZCI6ImtleS0xIiwidHlwIjoiSldUIn0.eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSIsImF1ZCI6Im9haWFwcF90ZXN0IiwiZXhwIjoxMDAwLCJpYXQiOjE3OTAwMDAwMDAsInN1YiI6InVzZXItYWJjIiwibm9uY2UiOiJub25jZS0xIiwiZW1haWwiOiJwZXJzb25AZXhhbXBsZS5jb20ifQ.r3UUWYrW-dCQqpNKqH7UxwVyUfB72sNA0nZc2RLcGmXj5nCnSuAxz9PfOgrF_oZ4Bm-ztjiSS2di5nuQc3WtQeOXZONumQcVYIpnx-rcuRhKNh0v10NflmxYfuUkjJmseJdfQKSwFweFzeQvzG85ppmGC8Et6IQD2PUDQaaOgG6gLM9y2GUixrDS-2Y8zqSFjBltS0NHuioLZQhKvNVNYBnHdKptN2N7yZ5TCJ309LymFZRV-ElS2AOHgH1OEhR8SOpYOVbRQMBbXsVizZOfR6R99UQH49hvRVC25z9yMfD2ZCcXME6TDKqoohRi8O9sIOSeJT4kQWL8AV6__3xm6w";
    /// The same claims with `alg: none` and no signature.
    const UNSIGNED: &str = "eyJhbGciOiJub25lIiwia2lkIjoia2V5LTEifQ.eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSIsImF1ZCI6Im9haWFwcF90ZXN0IiwiZXhwIjo0MTAyNDQ0ODAwLCJpYXQiOjE3OTAwMDAwMDAsInN1YiI6InVzZXItYWJjIiwibm9uY2UiOiJub25jZS0xIiwiZW1haWwiOiJwZXJzb25AZXhhbXBsZS5jb20ifQ.";
    /// The same with a list of audiences that includes ours.
    const LIST_AUDIENCE: &str = "eyJhbGciOiJSUzI1NiIsImtpZCI6ImtleS0xIiwidHlwIjoiSldUIn0.eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSIsImF1ZCI6WyJvdGhlciIsIm9haWFwcF90ZXN0Il0sImV4cCI6NDEwMjQ0NDgwMCwiaWF0IjoxNzkwMDAwMDAwLCJzdWIiOiJ1c2VyLWFiYyIsIm5vbmNlIjoibm9uY2UtMSIsImVtYWlsIjoicGVyc29uQGV4YW1wbGUuY29tIn0.gNbV01Y4kHr4zHhS_jRSZDNnHkAO3UzioehmRoes5Fg9gbvHuB2BY6TooLWDEt_hmaP3pQ3uMF4RTwjEV2Q-KxSOuGF1ncWDEYA2XmBXV6FBifgUZsyWWmKvtmR_KIy3rlP88ZXM4vt1OEbiFHqUZrNkZZJ22tF97xJu-DbanKoFYF3F6GzWljxHuB5npNeOw6BDQAZjLwIwxq62sLaZXpW9vu-AaTr8o-HyY1aKIYawUoe0tV7fiAaFeA7EmatZhBRM1ZH_RB2MLwGKU5x74nCYr1M8RTfmGcNvD4hILabntxUznxg0AXi_0wYaaJgENRhHI_orMWP9LVhPUtQY6w";

    fn keys() -> Jwks {
        serde_json::from_str(KEYS).expect("a key set")
    }

    fn expected() -> Expected<'static> {
        Expected {
            issuer: "https://auth.openai.com",
            audience: "oaiapp_test",
            nonce: "nonce-1",
            now: 1_800_000_000,
        }
    }

    fn refusal(token: &str, expected: Expected<'_>) -> String {
        validate_id_token(token, &keys(), expected)
            .expect_err("the token must be refused")
            .to_string()
    }

    #[test]
    fn a_token_that_passes_every_check_names_the_account() {
        let identity = validate_id_token(GOOD, &keys(), expected()).expect("a valid token");
        assert_eq!(identity.subject, "user-abc");
        assert_eq!(identity.email.as_deref(), Some("person@example.com"));
        validate_id_token(LIST_AUDIENCE, &keys(), expected()).expect("our audience is listed");
    }

    #[test]
    fn each_check_refuses_on_its_own() {
        let other = |change: fn(&mut Expected<'static>)| {
            let mut expected = expected();
            change(&mut expected);
            refusal(GOOD, expected)
        };
        assert!(other(|e| e.issuer = "https://evil.example").contains("someone else"));
        assert!(other(|e| e.audience = "oaiapp_other").contains("another app"));
        assert!(other(|e| e.nonce = "nonce-2").contains("this sign-in attempt"));
        assert!(refusal(EXPIRED, expected()).contains("expired"));
        assert!(refusal(UNSIGNED, expected()).contains("only RS256"));
        assert!(refusal("not-a-token", expected()).contains("not a signed token"));
    }

    #[test]
    fn a_changed_claim_breaks_the_signature() {
        // The payload of the expired token under the good token's signature.
        let good: Vec<&str> = GOOD.split('.').collect();
        let expired: Vec<&str> = EXPIRED.split('.').collect();
        let forged = format!("{}.{}.{}", good[0], expired[1], good[2]);
        assert!(refusal(&forged, expected()).contains("signature"));
    }

    #[test]
    fn a_key_set_without_the_key_refuses() {
        let keys: Jwks = serde_json::from_str(r#"{"keys":[{"kty":"EC","kid":"key-1"}]}"#).unwrap();
        let error = validate_id_token(GOOD, &keys, expected()).expect_err("no RSA key");
        assert!(error.to_string().contains("signature"));
    }

    fn attempt() -> Attempt {
        Attempt::new(1455).expect("random values")
    }

    fn query(url: &Url) -> HashMap<String, String> {
        url.query_pairs().into_owned().collect()
    }

    #[test]
    fn a_first_sign_in_asks_to_register_this_app() {
        let attempt = attempt();
        let registration = Registration::New {
            app_name: "acton-ai".into(),
        };
        let url =
            authorize_url(&Endpoints::openai(), &registration, "urn:uuid:1", &attempt).unwrap();
        let query = query(&url);

        assert!(url
            .as_str()
            .starts_with("https://auth.openai.com/api/accounts/authorize?"));
        assert_eq!(query["client_id"], "dynamic_agent_client");
        assert_eq!(query["agent_name_hint"], "acton-ai");
        assert_eq!(query["ext_agent_host_id"], "urn:uuid:1");
        assert_eq!(query["redirect_uri"], "http://127.0.0.1:1455/auth/callback");
        assert_eq!(query["resource"], "https://api.openai.com/v1");
        assert_eq!(query["response_type"], "code");
        assert_eq!(query["code_challenge_method"], "S256");
        assert!(query["scope"].contains("chatgpt.tokens.use.direct"));
        assert!(query["scope"].contains("offline_access"));
        assert_eq!(query["state"], attempt.state);
        assert_eq!(query["nonce"], attempt.nonce);
        let digest = crypto::sha256(attempt.verifier.expose().as_bytes()).unwrap();
        assert_eq!(query["code_challenge"], b64url(&digest));
        assert!(!url.as_str().contains(attempt.verifier.expose()));
    }

    #[test]
    fn a_returning_sign_in_uses_the_saved_client_and_no_name_hint() {
        let registration = Registration::Returning {
            client_id: "oaiapp_saved".into(),
            id_token_hint: Some(Secret::new("old.id.token")),
            login_hint: Some("person@example.com".into()),
            ask_consent: false,
        };
        let url = authorize_url(
            &Endpoints::openai(),
            &registration,
            "urn:uuid:1",
            &attempt(),
        )
        .unwrap();
        let query = query(&url);

        assert_eq!(query["client_id"], "oaiapp_saved");
        assert_eq!(query["id_token_hint"], "old.id.token");
        assert_eq!(query["login_hint"], "person@example.com");
        assert!(!query.contains_key("agent_name_hint"));
    }

    #[test]
    fn each_attempt_has_its_own_values() {
        let (one, two) = (attempt(), attempt());
        assert_ne!(one.state, two.state);
        assert_ne!(one.nonce, two.nonce);
        assert_ne!(one.verifier.expose(), two.verifier.expose());
        assert!((43..=128).contains(&one.verifier.expose().len()));
    }

    fn new_app() -> Registration {
        Registration::New {
            app_name: "acton-ai".into(),
        }
    }

    fn saved() -> Registration {
        Registration::Returning {
            client_id: "oaiapp_saved".into(),
            id_token_hint: None,
            login_hint: None,
            ask_consent: false,
        }
    }

    #[test]
    fn a_new_registration_keeps_the_issued_client_id() {
        let attempt = attempt();
        let query = format!(
            "code=abc&state={}&client_id=oaiapp_new&scope=openid",
            attempt.state
        );
        let granted = read_callback(&query, &attempt, &new_app()).unwrap();
        assert_eq!(
            granted,
            Granted {
                code: "abc".into(),
                client_id: "oaiapp_new".into()
            }
        );
    }

    #[test]
    fn a_callback_is_refused_before_any_exchange() {
        let attempt = attempt();
        let kind = |query: String, registration: &Registration| {
            read_callback(&query, &attempt, registration)
                .expect_err("refused")
                .kind
        };
        let state = &attempt.state;

        // Someone else's state, even with an error or a code beside it.
        assert_eq!(
            kind(
                "code=abc&state=other&client_id=oaiapp_new".into(),
                &new_app()
            ),
            ChatGptErrorKind::StateMismatch
        );
        assert_eq!(
            kind("error=access_denied".into(), &new_app()),
            ChatGptErrorKind::StateMismatch
        );
        assert_eq!(
            kind(format!("error=access_denied&state={state}"), &new_app()),
            ChatGptErrorKind::Declined
        );
        // The registration entry point is not an issued ID.
        for query in [
            format!("code=abc&state={state}"),
            format!("code=abc&state={state}&client_id=dynamic_agent_client"),
        ] {
            assert!(
                matches!(kind(query, &new_app()), ChatGptErrorKind::Authorization { error, .. } if error == "registration_incomplete")
            );
        }
        // A saved registration is never replaced by the callback.
        assert!(matches!(
            kind(format!("code=abc&state={state}&client_id=oaiapp_other"), &saved()),
            ChatGptErrorKind::Authorization { error, .. } if error == "client_id_changed"
        ));
    }

    #[test]
    fn a_returning_callback_may_leave_the_client_id_out() {
        let attempt = attempt();
        let granted = read_callback(
            &format!("code=abc&state={}", attempt.state),
            &attempt,
            &saved(),
        )
        .unwrap();
        assert_eq!(granted.client_id, "oaiapp_saved");
    }

    #[test]
    fn a_token_only_goes_to_openai_or_this_machine() {
        for allowed in [
            "https://api.openai.com/v1",
            "https://auth.openai.com/x",
            "http://127.0.0.1:4000/v1",
            "http://localhost:4000",
            "http://[::1]:9/v1",
        ] {
            token_may_go_to(allowed).unwrap_or_else(|e| panic!("{allowed}: {e}"));
        }
        for refused in [
            "http://api.openai.com/v1",
            "https://api.openai.com.evil.example/v1",
            "https://evil.example/v1",
            "https://api.openai.com@evil.example/v1",
            "https://user@api.openai.com/v1",
            "http://192.168.1.5:8080/v1",
            "not a url",
        ] {
            assert!(
                token_may_go_to(refused).is_err(),
                "{refused} must be refused"
            );
        }
        Endpoints::openai()
            .validate()
            .expect("OpenAI's own endpoints");
        Endpoints::stand_in("http://127.0.0.1:4000/")
            .validate()
            .expect("a local stand-in");
    }
}
