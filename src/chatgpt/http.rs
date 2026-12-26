//! The four requests sign-in makes to OpenAI's sign-in service.

use super::error::{ChatGptError, ChatGptErrorKind};
use super::oauth::{self, Attempt, Endpoints, Granted, Jwks, TokenResponse};
use super::secret::Secret;
use serde::Deserialize;
use serde_json::Value;
use std::time::Duration;

/// How long any one of these requests may take.
const TIMEOUT: Duration = Duration::from_secs(30);

/// How many times a sign-out tries to tell OpenAI, and the first wait
/// between tries, which doubles.
const REVOKE_ATTEMPTS: u32 = 3;
const REVOKE_BACKOFF: Duration = Duration::from_millis(500);

/// The refresh errors that mean the sign-in is over and only the person
/// can start another. Anything else leaves the credentials as they are.
const SESSION_ENDED: &[&str] = &[
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
];

/// A client for the sign-in service at a set of checked endpoints.
#[derive(Debug, Clone)]
pub(crate) struct Http {
    client: reqwest::Client,
    endpoints: Endpoints,
}

impl Http {
    /// # Errors
    ///
    /// When an endpoint is neither OpenAI's nor on this machine.
    pub(crate) fn new(endpoints: Endpoints) -> Result<Self, ChatGptError> {
        endpoints.validate()?;
        let client = reqwest::Client::builder()
            .timeout(TIMEOUT)
            // A redirect could carry a code or a refresh token to another
            // host. None is expected, so none is followed.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(ChatGptError::network)?;
        Ok(Self { client, endpoints })
    }

    pub(crate) fn endpoints(&self) -> &Endpoints {
        &self.endpoints
    }

    /// Exchanges the code of a callback for tokens. No client secret: this
    /// is a public client, and the PKCE verifier proves it started the
    /// attempt.
    pub(crate) async fn exchange(
        &self,
        granted: &Granted,
        attempt: &Attempt,
    ) -> Result<TokenResponse, ChatGptError> {
        self.token_request(&[
            ("grant_type", "authorization_code"),
            ("client_id", &granted.client_id),
            ("code", &granted.code),
            ("code_verifier", attempt.verifier.expose()),
            ("redirect_uri", &attempt.redirect_uri),
            ("resource", &self.endpoints.api),
        ])
        .await
    }

    /// Trades a refresh token for a new access token and a replacement
    /// refresh token. The scope is left out, which keeps the grant.
    ///
    /// # Errors
    ///
    /// [`ChatGptErrorKind::SessionEnded`] when the refresh token can no
    /// longer be used at all.
    pub(crate) async fn refresh(
        &self,
        client_id: &str,
        refresh_token: &Secret,
    ) -> Result<TokenResponse, ChatGptError> {
        let result = self
            .token_request(&[
                ("grant_type", "refresh_token"),
                ("client_id", client_id),
                ("refresh_token", refresh_token.expose()),
                ("resource", &self.endpoints.api),
            ])
            .await;
        result.map_err(|error| match error.kind {
            ChatGptErrorKind::TokenEndpoint {
                code: Some(code), ..
            } if SESSION_ENDED.contains(&code.as_str()) => {
                ChatGptErrorKind::SessionEnded { code }.into()
            }
            _ => error,
        })
    }

    async fn token_request(&self, form: &[(&str, &str)]) -> Result<TokenResponse, ChatGptError> {
        let response = self
            .client
            .post(&self.endpoints.token)
            .form(form)
            .send()
            .await
            .map_err(|e| ChatGptError::network(e.without_url()))?;
        let status = response.status();
        let body = response
            .bytes()
            .await
            .map_err(|e| ChatGptError::network(e.without_url()))?;
        if !status.is_success() {
            let (code, message) = oauth_error(&body);
            return Err(ChatGptErrorKind::TokenEndpoint {
                status: status.as_u16(),
                code,
                message,
            }
            .into());
        }
        // The body holds tokens, so a parse failure does not quote it.
        serde_json::from_slice(&body).map_err(|_| {
            ChatGptErrorKind::TokenEndpoint {
                status: status.as_u16(),
                code: None,
                message: "the token response was not readable".into(),
            }
            .into()
        })
    }

    /// The keys ID tokens are signed with, fetched for each sign-in.
    pub(crate) async fn jwks(&self) -> Result<Jwks, ChatGptError> {
        self.client
            .get(&self.endpoints.jwks)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|e| ChatGptError::network(e.without_url()))?
            .json()
            .await
            .map_err(|e| ChatGptError::network(e.without_url()))
    }

    /// Ends the renewable session at OpenAI, so that the refresh token
    /// stops working there and not only here.
    ///
    /// An empty success is the answer for a token that was already invalid
    /// too. A network failure or a server error is tried again a few times.
    ///
    /// # Errors
    ///
    /// When OpenAI did not confirm. The caller still clears the tokens
    /// locally and tells the person the remote end was not confirmed.
    pub(crate) async fn revoke(
        &self,
        client_id: &str,
        refresh_token: &Secret,
    ) -> Result<(), ChatGptError> {
        let mut wait = REVOKE_BACKOFF;
        let mut attempt = 1;
        loop {
            match self.revoke_once(client_id, refresh_token).await {
                Ok(()) => return Ok(()),
                Err((error, again)) if !again || attempt == REVOKE_ATTEMPTS => return Err(error),
                Err(_) => {
                    // A pause between tries, in the task that signs out.
                    // Nothing waits on it but the person's sign-out.
                    tokio::time::sleep(wait).await;
                    wait *= 2;
                    attempt += 1;
                }
            }
        }
    }

    /// One try. The flag says whether another try could help.
    async fn revoke_once(
        &self,
        client_id: &str,
        refresh_token: &Secret,
    ) -> Result<(), (ChatGptError, bool)> {
        #[derive(Deserialize)]
        struct Discovery {
            issuer: String,
            revocation_endpoint: String,
        }
        let transport = |e: reqwest::Error| (ChatGptError::network(e.without_url()), true);

        let discovery: Discovery = self
            .client
            .get(&self.endpoints.discovery)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(transport)?
            .json()
            .await
            .map_err(transport)?;
        // The refresh token is about to be sent to an address read from a
        // document. It is held to the same rule as every other address.
        if discovery.issuer != self.endpoints.issuer {
            let error = ChatGptErrorKind::Endpoint {
                url: discovery.issuer,
                reason: "the discovery document names another issuer".into(),
            };
            return Err((error.into(), false));
        }
        oauth::token_may_go_to(&discovery.revocation_endpoint).map_err(|e| (e, false))?;

        let response = self
            .client
            .post(&discovery.revocation_endpoint)
            .form(&[
                ("token", refresh_token.expose()),
                ("token_type_hint", "refresh_token"),
                ("client_id", client_id),
            ])
            .send()
            .await
            .map_err(transport)?;
        let status = response.status();
        if status.is_success() {
            return Ok(());
        }
        let body = response.bytes().await.unwrap_or_default();
        let (code, message) = oauth_error(&body);
        let error = ChatGptErrorKind::TokenEndpoint {
            status: status.as_u16(),
            code,
            message,
        };
        Err((error.into(), status.is_server_error()))
    }
}

/// The code and message of an error body, which is either OAuth's
/// `{"error": "code", "error_description": "..."}` or the API's
/// `{"error": {"code": "...", "message": "..."}}`.
fn oauth_error(body: &[u8]) -> (Option<String>, String) {
    let parsed: Option<Value> = serde_json::from_slice(body).ok();
    let text = |value: Option<&Value>| value.and_then(Value::as_str).map(str::to_owned);
    let error = parsed.as_ref().and_then(|value| value.get("error"));
    let (code, message) = match error {
        Some(Value::String(code)) => (
            Some(code.clone()),
            text(parsed.as_ref().and_then(|v| v.get("error_description"))),
        ),
        Some(object @ Value::Object(_)) => (text(object.get("code")), text(object.get("message"))),
        _ => (None, None),
    };
    let message = message.unwrap_or_else(|| "no explanation was given".into());
    (code, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_error_shapes_are_read() {
        let oauth = br#"{"error":"invalid_grant","error_description":"Token expired."}"#;
        assert_eq!(
            oauth_error(oauth),
            (Some("invalid_grant".into()), "Token expired.".into())
        );
        let api = br#"{"error":{"code":"refresh_token_reused","message":"Reused."}}"#;
        assert_eq!(
            oauth_error(api),
            (Some("refresh_token_reused".into()), "Reused.".into())
        );
        assert_eq!(
            oauth_error(b"<html>"),
            (None, "no explanation was given".into())
        );
    }

    #[test]
    fn a_client_is_not_built_for_someone_elses_server() {
        let mut endpoints = Endpoints::openai();
        endpoints.token = "https://tokens.example/oauth/token".into();
        let error = Http::new(endpoints).expect_err("not OpenAI's token endpoint");
        assert!(
            matches!(error.kind, ChatGptErrorKind::Endpoint { .. }),
            "{error}"
        );
    }
}
