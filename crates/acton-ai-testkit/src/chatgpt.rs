//! A stand-in for OpenAI's sign-in service and its API, on this machine.
//!
//! It enforces what OpenAI's documentation says the real service enforces:
//! the registration client ID on a first sign-in, the PKCE proof at the
//! token endpoint, a refresh token that works once, and a signed ID token.
//!
//! It holds no real credential and reaches nothing outside this machine.
//! Point an app at it with `ChatGptApp::with_endpoints` in acton-ai, or
//! with `ACTON_AI_CHATGPT_STAND_IN` for the `acton-ai` binary.
//!
//! Needs the `chatgpt` feature.

use axum::extract::{Form, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine;
use chrono::{Duration as ChronoDuration, Utc};
use ring::signature::{RsaKeyPair, RSA_PKCS1_SHA256};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The client ID the stand-in issues at a first sign-in.
pub const ISSUED_CLIENT: &str = "oaiapp_standin1";
const KEY: &str = include_str!("../fixtures/chatgpt_stand_in_key.pk8.b64");
/// The public half of the key the stand-in signs ID tokens with, as a
/// key set. The key exists only for tests.
pub const JWKS: &str = include_str!("../fixtures/chatgpt_stand_in_jwks.json");
const ALL_SCOPES: &str =
    "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";

/// The scopes as OpenAI's service lists them once granted: the same ones,
/// in an order of its own.
const GRANTED: &str =
    "chatgpt.tokens.use.direct email offline_access openid profile resource.invoke";

/// What the person does on the sign-in page.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Person {
    /// Signs in and agrees.
    Approves,
    /// Says no. The app gets `access_denied`.
    Declines,
    /// Signs in with an account whose plan does not include plan usage:
    /// the grant comes back without the scope that allows it.
    ApprovesWithoutPlan,
}

/// How the token endpoint answers a refresh.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Refresh {
    /// A new pair of tokens. The old refresh token stops working.
    Works,
    /// `invalid_grant`: the session is over and the person must sign in again.
    SessionOver,
    /// A 503, as when the service is down.
    Unavailable,
}

struct Pending {
    nonce: String,
    challenge: String,
    redirect_uri: String,
    scope: &'static str,
}

/// Holds the exchange of a code for tokens until a test lets it go, so the
/// test can act while the app is in the middle of that exchange.
#[derive(Clone, Default)]
pub struct Hold {
    reached: Arc<tokio::sync::Notify>,
    released: Arc<tokio::sync::Notify>,
}

impl Hold {
    /// A hold nothing has reached yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Waits until an exchange has arrived and is being held.
    pub async fn reached(&self) {
        self.reached.notified().await;
    }

    /// Lets the held exchange go on.
    pub fn release(&self) {
        self.released.notify_one();
    }
}

/// What the stand-in does and what it has seen. Change and read it with
/// [`StandIn::with`].
pub struct Service {
    /// How long a refresh takes to answer.
    pub refresh_delay: std::time::Duration,
    /// Holds each exchange of a code until released.
    pub exchange_hold: Option<Hold>,
    /// Holds each refresh until released, so that a test can act while a
    /// renewal is at the service.
    pub refresh_hold: Option<Hold>,
    /// The name a first sign-in must register under.
    pub app_name: String,
    /// The stand-in's own address, which is also its issuer.
    pub base: String,
    /// What the person does on the sign-in page.
    pub person: Person,
    /// How a refresh is answered.
    pub refresh: Refresh,
    /// The account that signs in, as the ID token's subject.
    pub subject: String,
    /// Sign the ID token for a nonce the app did not send.
    pub wrong_nonce: bool,
    codes: HashMap<String, Pending>,
    /// How many codes and pairs of tokens were issued, together.
    pub issued: u32,
    /// The access token that works now.
    pub access_token: Option<String>,
    /// The refresh token that works now.
    pub refresh_token: Option<String>,
    /// The query of each visit to the sign-in page, oldest first.
    pub authorize_queries: Vec<HashMap<String, String>>,
    /// How many refreshes were asked for.
    pub refreshes: u32,
    /// The tokens the app revoked.
    pub revoked: Vec<String>,
    /// The bearer token of each API request, oldest first.
    pub bearers: Vec<String>,
}

/// The stand-in's state, shared with its routes.
pub type Shared = Arc<Mutex<Service>>;

fn b64url(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

fn id_token(issuer: &str, subject: &str, nonce: &str) -> String {
    let key =
        RsaKeyPair::from_pkcs8(&STANDARD.decode(KEY.trim()).expect("a key")).expect("an RSA key");
    let header = b64url(br#"{"alg":"RS256","kid":"key-1","typ":"JWT"}"#);
    let claims = json!({
        "iss": issuer,
        "aud": ISSUED_CLIENT,
        "exp": (Utc::now() + ChronoDuration::hours(1)).timestamp(),
        "iat": Utc::now().timestamp(),
        "sub": subject,
        "nonce": nonce,
        "email": format!("{subject}@example.com"),
    });
    let signed = format!("{header}.{}", b64url(claims.to_string().as_bytes()));
    let mut signature = vec![0; key.public().modulus_len()];
    key.sign(
        &RSA_PKCS1_SHA256,
        &ring::rand::SystemRandom::new(),
        signed.as_bytes(),
        &mut signature,
    )
    .expect("a signature");
    format!("{signed}.{}", b64url(&signature))
}

fn oauth_refusal(status: StatusCode, code: &str) -> Response {
    let body = json!({"error": code, "error_description": format!("refused: {code}")});
    (status, Json(body)).into_response()
}

async fn authorize(
    State(service): State<Shared>,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    let mut service = service.lock().unwrap();
    let get = |name: &str| query.get(name).cloned().unwrap_or_default();
    let redirect_uri = get("redirect_uri");
    let registering = get("client_id") == "dynamic_agent_client";
    let acceptable = get("response_type") == "code"
        && get("code_challenge_method") == "S256"
        && !get("code_challenge").is_empty()
        && !get("state").is_empty()
        && !get("nonce").is_empty()
        && get("scope") == ALL_SCOPES
        && get("resource") == format!("{}/v1", service.base)
        && get("ext_agent_host_id").starts_with("urn:uuid:")
        && redirect_uri.starts_with("http://127.0.0.1:")
        && redirect_uri.ends_with("/auth/callback")
        && if registering {
            get("agent_name_hint") == service.app_name
        } else {
            get("client_id") == ISSUED_CLIENT
        };
    service.authorize_queries.push(query.clone());
    if !acceptable {
        return (
            StatusCode::BAD_REQUEST,
            "the authorize request is malformed",
        )
            .into_response();
    }
    let state = get("state");
    let mut back = url::Url::parse(&redirect_uri).expect("a redirect address");
    if service.person == Person::Declines {
        back.query_pairs_mut()
            .append_pair("error", "access_denied")
            .append_pair("state", &state);
    } else {
        service.issued += 1;
        let code = format!("code-{}", service.issued);
        let scope = if service.person == Person::ApprovesWithoutPlan {
            "openid profile email offline_access"
        } else {
            GRANTED
        };
        let nonce = if service.wrong_nonce {
            "someone-elses-nonce".to_owned()
        } else {
            get("nonce")
        };
        service.codes.insert(
            code.clone(),
            Pending {
                nonce,
                challenge: get("code_challenge"),
                redirect_uri,
                scope,
            },
        );
        back.query_pairs_mut()
            .append_pair("code", &code)
            .append_pair("state", &state)
            .append_pair("client_id", ISSUED_CLIENT)
            // As OpenAI's own redirect does.
            .append_pair("iss", &service.base)
            .append_pair("scope", GRANTED);
    }
    (StatusCode::FOUND, [(header::LOCATION, back.to_string())]).into_response()
}

async fn token(
    State(service): State<Shared>,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    let delay = service.lock().unwrap().refresh_delay;
    if form.get("grant_type").map(String::as_str) == Some("refresh_token") && !delay.is_zero() {
        tokio::time::sleep(delay).await;
    }
    let held = {
        let service = service.lock().unwrap();
        match form.get("grant_type").map(String::as_str) {
            Some("authorization_code") => service.exchange_hold.clone(),
            Some("refresh_token") => service.refresh_hold.clone(),
            _ => None,
        }
    };
    if let Some(hold) = held {
        hold.reached.notify_one();
        hold.released.notified().await;
    }
    let mut service = service.lock().unwrap();
    let get = |name: &str| form.get(name).cloned().unwrap_or_default();
    if get("client_id") != ISSUED_CLIENT || form.contains_key("client_secret") {
        return oauth_refusal(StatusCode::UNAUTHORIZED, "invalid_client");
    }
    let (scope, id_token) = match get("grant_type").as_str() {
        "authorization_code" => {
            // A code works once.
            let Some(pending) = service.codes.remove(&get("code")) else {
                return oauth_refusal(StatusCode::BAD_REQUEST, "invalid_grant");
            };
            let proof =
                ring::digest::digest(&ring::digest::SHA256, get("code_verifier").as_bytes());
            if b64url(proof.as_ref()) != pending.challenge
                || get("redirect_uri") != pending.redirect_uri
            {
                return oauth_refusal(StatusCode::BAD_REQUEST, "invalid_grant");
            }
            let token = id_token(&service.base, &service.subject, &pending.nonce);
            (pending.scope, Some(token))
        }
        "refresh_token" => {
            service.refreshes += 1;
            match service.refresh {
                Refresh::Works => {}
                Refresh::SessionOver => {
                    return oauth_refusal(StatusCode::BAD_REQUEST, "refresh_token_invalidated")
                }
                Refresh::Unavailable => {
                    return oauth_refusal(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "temporarily_unavailable",
                    )
                }
            }
            // A refresh token works once: the previous one is refused.
            if service.refresh_token.as_deref() != Some(get("refresh_token").as_str()) {
                return oauth_refusal(StatusCode::BAD_REQUEST, "refresh_token_reused");
            }
            (GRANTED, None)
        }
        _ => return oauth_refusal(StatusCode::BAD_REQUEST, "unsupported_grant_type"),
    };
    service.issued += 1;
    let access = format!("access-{}", service.issued);
    let refresh = format!("refresh-{}", service.issued);
    service.access_token = Some(access.clone());
    service.refresh_token = Some(refresh.clone());
    let mut body = json!({
        "access_token": access,
        "refresh_token": refresh,
        "token_type": "Bearer",
        "expires_in": 3600,
        "scope": scope,
    });
    if let Some(id_token) = id_token {
        body["id_token"] = json!(id_token);
    }
    Json(body).into_response()
}

async fn discovery(State(service): State<Shared>) -> Json<Value> {
    let base = service.lock().unwrap().base.clone();
    Json(json!({
        "issuer": base,
        "revocation_endpoint": format!("{base}/api/accounts/oauth/revoke"),
    }))
}

async fn revoke(
    State(service): State<Shared>,
    Form(form): Form<HashMap<String, String>>,
) -> StatusCode {
    let mut service = service.lock().unwrap();
    let token = form.get("token").cloned().unwrap_or_default();
    if form.get("client_id").map(String::as_str) != Some(ISSUED_CLIENT)
        || form.get("token_type_hint").map(String::as_str) != Some("refresh_token")
    {
        return StatusCode::BAD_REQUEST;
    }
    if service.refresh_token.as_deref() == Some(token.as_str()) {
        service.refresh_token = None;
        service.access_token = None;
    }
    service.revoked.push(token);
    StatusCode::OK
}

async fn responses(State(service): State<Shared>, headers: HeaderMap) -> Response {
    let mut service = service.lock().unwrap();
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .unwrap_or_default()
        .to_owned();
    service.bearers.push(bearer.clone());
    if service.access_token.as_deref() != Some(bearer.as_str()) {
        let error = json!({"error": {"code": "invalid_token", "message": "token refused"}});
        return (StatusCode::UNAUTHORIZED, Json(error)).into_response();
    }
    [
        json!({"type": "response.created", "response": {"id": "resp_1"}}),
        json!({"type": "response.output_text.delta", "delta": "Hello from the plan."}),
        json!({"type": "response.completed", "response": {"id": "resp_1", "usage": {
            "input_tokens": 3, "output_tokens": 4}}}),
    ]
    .iter()
    .map(|event| {
        format!(
            "event: {}\ndata: {event}\n\n",
            event["type"].as_str().unwrap()
        )
    })
    .collect::<String>()
    .into_response()
}

async fn models(State(service): State<Shared>, headers: HeaderMap) -> Response {
    let service = service.lock().unwrap();
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    if service.access_token.as_deref() != bearer {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    Json(json!({"models": [
        {"slug": "gpt-stand-in", "display_name": "Stand-in", "visibility": "list"},
        {"slug": "gpt-hidden", "display_name": "Hidden", "visibility": "hide"},
    ]}))
    .into_response()
}

/// A running stand-in.
pub struct StandIn {
    /// Its state. [`StandIn::with`] is the short way in.
    pub service: Shared,
    /// Its address, such as `http://127.0.0.1:4000`.
    pub base: String,
    server: tokio::task::JoinHandle<()>,
}

impl StandIn {
    /// Starts a stand-in on a free port of this machine. A first sign-in
    /// must register as `app_name`. It stops when dropped.
    ///
    /// # Panics
    ///
    /// Panics if no port can be opened.
    pub async fn start(app_name: &str) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let service = Arc::new(Mutex::new(Service {
            refresh_delay: std::time::Duration::ZERO,
            exchange_hold: None,
            refresh_hold: None,
            app_name: app_name.to_owned(),
            base: base.clone(),
            person: Person::Approves,
            refresh: Refresh::Works,
            subject: "user-1".into(),
            wrong_nonce: false,
            codes: HashMap::new(),
            issued: 0,
            access_token: None,
            refresh_token: None,
            authorize_queries: Vec::new(),
            refreshes: 0,
            revoked: Vec::new(),
            bearers: Vec::new(),
        }));
        let app = Router::new()
            .route("/api/accounts/authorize", get(authorize))
            .route("/api/accounts/oauth/token", post(token))
            .route("/api/accounts/oauth/revoke", post(revoke))
            .route("/.well-known/jwks.json", get(|| async { JWKS }))
            .route("/.well-known/openid-configuration", get(discovery))
            .route("/v1/responses", post(responses))
            .route("/v1/models", get(models))
            .with_state(Arc::clone(&service));
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self {
            service,
            base,
            server,
        }
    }

    /// Changes or reads what the stand-in does and has seen.
    ///
    /// # Panics
    ///
    /// Panics if a route panicked while it held the state.
    pub fn with<T>(&self, change: impl FnOnce(&mut Service) -> T) -> T {
        change(&mut self.service.lock().unwrap())
    }
}

impl Drop for StandIn {
    fn drop(&mut self) {
        self.server.abort();
    }
}

/// Opens `url` as a browser would and follows it back to the app. Returns
/// the page the person ends up on.
///
/// # Panics
///
/// Panics if nothing answers at `url`.
pub async fn browse(url: &str) -> String {
    let response = reqwest::get(url).await.expect("the browser gets an answer");
    response.text().await.unwrap_or_default()
}
