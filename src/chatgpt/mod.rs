//! Sign in with ChatGPT, so that a person can use their ChatGPT plan here.
//!
//! This is OpenAI's documented route for **open-source apps that run on the
//! person's own machine**:
//! <https://developers.openai.com/siwc/token-sharing-open-source>. The
//! person signs in through their browser, the app registers itself with
//! their account, and requests then go to OpenAI's Responses API with the
//! access token of that sign-in. There is no API key and no client secret.
//!
//! # Who may use it
//!
//! OpenAI offers the route to open-source apps that are hosted locally,
//! and names ChatGPT Plus and Pro as the plans that qualify. **A paid
//! product, or one that runs on a server for its users, is not covered**,
//! also when it is built on this crate: it needs its own agreement with
//! OpenAI, which starts at their
//! [interest form](https://openai.com/form/sign-in-with-chatgpt-interest/).
//!
//! That is why [`ChatGptApp::new`] has no default for either of its inputs.
//! An app signs in as itself, under its own name, which the person sees
//! and approves, and keeps its credentials in its own folder. One app never
//! reads or renews another's sign-in.
//!
//! # Use
//!
//! ```no_run
//! use acton_ai::chatgpt::{ChatGpt, ChatGptApp};
//! use acton_ai::prelude::ActorHost;
//!
//! # async fn example(credential_dir: std::path::PathBuf) -> Result<(), Box<dyn std::error::Error>> {
//! // The actors reach the network, so they run on a host that knows the
//! // Tokio runtime. A bare `ActonApp::launch_async()` does not.
//! let (_host, mut runtime) = ActorHost::launch().await?;
//! let chatgpt = ChatGpt::start(&mut runtime, ChatGptApp::new("my-app", credential_dir)).await?;
//!
//! if !chatgpt.status().await?.can_use_plan() {
//!     let sign_in = chatgpt.begin_sign_in().await?;
//!     // Open this in the person's browser. A terminal can print it; a
//!     // desktop app can hand it to the system. Never log it.
//!     println!("Continue with ChatGPT: {}", sign_in.url());
//!     let account = sign_in.finished().await?;
//!     println!("Signed in as {}", account.email.unwrap_or_default());
//! }
//! # Ok(())
//! # }
//! ```
//!
//! An application that uses [`ActonAI`](crate::facade::ActonAI) does not start the
//! service itself: it registers the app with
//! [`ActonAIBuilder::chatgpt`](crate::facade::ActonAIBuilder::chatgpt) and
//! reads the service from [`ActonAI::chatgpt`](crate::facade::ActonAI::chatgpt).
//!
//! # A provider in a configuration
//!
//! An application that keeps its providers in a configuration also needs
//! one there that uses the plan. [`PlanProvider`] says what a
//! configuration needs for that and gives the changes, for the application
//! to save where it keeps its settings.
//!
//! # Where credentials are kept
//!
//! In the folder the app names, readable by its owner only: a host ID for
//! this machine, and one file per registered account. Tokens are written
//! nowhere else. They are not in a configuration file, a log, a turn
//! record or a receipt, and the types that hold them do not print them.
//!
//! # What owns what
//!
//! One actor owns the active account's tokens and renews them; a model
//! client asks it for the token of each request. Each sign-in attempt is
//! its own short-lived actor, which owns the attempt's secrets and the
//! local address the browser returns to.

mod crypto;
mod error;
mod http;
mod oauth;
mod provider;
mod secret;
mod session;
mod sign_in;
mod store;

pub use error::{ChatGptError, ChatGptErrorKind};
pub use oauth::Endpoints;
pub use provider::{
    needs_token_cap, PlanProvider, PlanProviderChange, PlanProviderChoice, PlanProviderError,
    PlanProviderErrorKind,
};
pub use session::{AccountStatus, PlanUnavailable, SessionEnded, SessionStatus, SignedOut};

use crate::clock::TimeSource;
use acton_llm::{LLMError, ProviderConfig};
use acton_reactive::prelude::*;
use oauth::Registration;
use secret::Secret;
use session::{ChatGptSession, Context, GetAccessToken, GetStatus, SignOut};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use store::Store;

pub use acton_llm::{AccessToken, AccessTokens, PlanModel, ResponsesClient, CHATGPT_USAGE_URL};

/// How long a caller waits for a token. A renewal waits for another
/// process's renewal, then makes a request of its own.
const TOKEN_WAIT: Duration = Duration::from_secs(90);

/// How long a caller waits for a sign-out, which asks OpenAI a few times
/// for every account before it gives up on a confirmation.
const SIGN_OUT_WAIT: Duration = Duration::from_secs(300);

/// What a question to an actor that got no answer means to the caller.
fn asked(error: AskError) -> ChatGptError {
    match error {
        AskError::TimedOut { .. } => ChatGptErrorKind::TimedOut.into(),
        _ => ChatGptErrorKind::ShuttingDown.into(),
    }
}

/// The app that signs in: its name, and where its credentials live.
///
/// Both are required and neither has a default. See the
/// [module documentation](self) for why.
#[derive(Debug, Clone)]
pub struct ChatGptApp {
    name: String,
    credential_dir: PathBuf,
    endpoints: Endpoints,
    time: TimeSource,
    patience: Duration,
}

impl ChatGptApp {
    /// An app called `name`, keeping its ChatGPT credentials in
    /// `credential_dir`.
    ///
    /// `name` is the app's real name, the same on every installation. The
    /// person sees it when they approve the sign-in. `credential_dir` is a
    /// folder of this app's own: do not point two apps at one folder.
    #[must_use]
    pub fn new(name: impl Into<String>, credential_dir: impl Into<PathBuf>) -> Self {
        Self {
            name: name.into(),
            credential_dir: credential_dir.into(),
            endpoints: Endpoints::openai(),
            time: TimeSource::system(),
            patience: sign_in::PATIENCE,
        }
    }

    /// The folder this app keeps its sign-in in.
    #[must_use]
    pub fn credential_dir(&self) -> &std::path::Path {
        &self.credential_dir
    }

    /// Uses other endpoints than OpenAI's, for a test against a stand-in
    /// on this machine. [`ChatGpt::start`] refuses any that are neither
    /// OpenAI's nor local.
    #[must_use]
    pub fn with_endpoints(mut self, endpoints: Endpoints) -> Self {
        self.endpoints = endpoints;
        self
    }

    /// How long a sign-in waits for the person to finish in the browser
    /// before it gives up. Five minutes unless set.
    #[must_use]
    pub const fn with_sign_in_patience(mut self, patience: Duration) -> Self {
        self.patience = patience;
        self
    }

    /// Reads the time from `time`, as the rest of the runtime does.
    #[must_use]
    pub fn with_time_source(mut self, time: TimeSource) -> Self {
        self.time = time;
        self
    }
}

/// A running ChatGPT sign-in service for one app.
///
/// Cheap to clone: every clone talks to the same session.
#[derive(Debug, Clone)]
pub struct ChatGpt {
    runtime: ActorRuntime,
    session: ActorHandle,
    context: Arc<Context>,
    app_name: String,
    host_id: String,
    credential_dir: Arc<std::path::Path>,
}

impl ChatGpt {
    /// Reads the app's saved sign-in, if it has one, and starts the actor
    /// that owns it.
    ///
    /// `runtime` comes from [`ActorHost::launch`](crate::actor_host::ActorHost::launch),
    /// so that the actors can reach the network.
    ///
    /// Nobody needs to be signed in: [`status`](Self::status) then reports
    /// no account, which a front end shows as "not signed in".
    ///
    /// # Errors
    ///
    /// When an endpoint is not OpenAI's or local, or the credential folder
    /// cannot be read or created.
    pub async fn start(runtime: &mut ActorRuntime, app: ChatGptApp) -> Result<Self, ChatGptError> {
        let http = http::Http::new(app.endpoints.clone())?;
        let credential_dir: Arc<std::path::Path> = Arc::from(app.credential_dir.as_path());
        let store = Store::new(app.credential_dir, app.endpoints.issuer.clone());
        let loading = store.clone();
        let (host, account) =
            session::blocking(move || Ok((loading.host()?, loading.active()?))).await?;
        let context = Arc::new(Context {
            store,
            http,
            time: app.time,
            patience: app.patience,
        });
        let session = ChatGptSession::spawn(runtime, Arc::clone(&context), account).await;
        Ok(Self {
            runtime: runtime.clone(),
            session,
            context,
            app_name: app.name,
            host_id: host.ext_agent_host_id,
            credential_dir,
        })
    }

    /// The folder the sign-in is kept in. An agent's tools must not be able
    /// to read it: [`ActonAIBuilder::chatgpt_service`](crate::facade::ActonAIBuilder::chatgpt_service)
    /// and [`ActonAIBuilder::chatgpt`](crate::facade::ActonAIBuilder::chatgpt)
    /// refuse a workspace that contains it.
    #[must_use]
    pub fn credential_dir(&self) -> &std::path::Path {
        &self.credential_dir
    }

    /// Who is signed in.
    ///
    /// # Errors
    ///
    /// [`ChatGptErrorKind::ShuttingDown`] when the runtime has stopped.
    pub async fn status(&self) -> Result<SessionStatus, ChatGptError> {
        self.session
            .ask(GetStatus)
            .await
            .map_err(|_| ChatGptErrorKind::ShuttingDown.into())
    }

    /// Records that the person has been told that this app uses their
    /// ChatGPT plan, so that [`AccountStatus::first_time`] is `false` from
    /// now on. OpenAI's guidelines ask for that notice once, before the
    /// first request.
    pub async fn mark_welcomed(&self) {
        self.session.send(session::Welcomed).await;
    }

    /// The models this account can use on its plan.
    ///
    /// # Errors
    ///
    /// [`LLMErrorKind::SignInRequired`](acton_llm::LLMErrorKind::SignInRequired)
    /// when nobody is signed in, and whatever the request fails with.
    pub async fn models(&self) -> Result<Vec<PlanModel>, LLMError> {
        self.client(&ProviderConfig::chatgpt_plan(""))?
            .list_models()
            .await
    }

    /// Every token this app has on disk right now, for removing them from
    /// what a run writes down: a record, a transcript, a log. The `acton-ai`
    /// binary scrubs its run records with it. Read it when you write, not
    /// once at the start, because tokens are replaced as they are renewed.
    ///
    /// These are the person's credentials. Compare against them and drop
    /// the list; never show, log or store it.
    #[must_use]
    pub async fn tokens_to_scrub(&self) -> Vec<String> {
        let store = self.context.store.clone();
        let records = session::blocking(move || store.accounts())
            .await
            .unwrap_or_default();
        records
            .into_iter()
            .flat_map(|record| [record.access_token, record.refresh_token, record.id_token])
            .flatten()
            .map(|token| token.expose().to_owned())
            .collect()
    }

    /// Starts a sign-in and returns the address to open in the browser.
    ///
    /// A saved account signs in again with its own registration. With no
    /// saved account the app registers itself under its name.
    ///
    /// # Errors
    ///
    /// When the local address the browser returns to cannot be opened.
    pub async fn begin_sign_in(&self) -> Result<SignIn, ChatGptError> {
        let store = self.context.store.clone();
        let saved = session::blocking(move || store.active()).await?;
        self.begin(saved).await
    }

    /// Starts a sign-in for an account this app has no registration for,
    /// leaving the saved account as it is until the new one has signed in.
    ///
    /// # Errors
    ///
    /// As [`begin_sign_in`](Self::begin_sign_in).
    pub async fn begin_sign_in_as_another_account(&self) -> Result<SignIn, ChatGptError> {
        self.begin(None).await
    }

    async fn begin(&self, saved: Option<store::AccountRecord>) -> Result<SignIn, ChatGptError> {
        let registration = match &saved {
            Some(saved) => Registration::Returning {
                client_id: saved.client_id.clone(),
                login_hint: saved.email.clone(),
                // Signing in again without plan permission is the person
                // choosing to allow it, so they are asked.
                ask_consent: !saved.plan_enabled(),
            },
            None => Registration::New {
                app_name: self.app_name.clone(),
            },
        };
        let plan = sign_in::Plan {
            context: Arc::clone(&self.context),
            session: self.session.clone(),
            registration,
            returning: saved,
            host_id: self.host_id.clone(),
            app_name: self.app_name.clone(),
        };
        let mut runtime = self.runtime.clone();
        let started = sign_in::start(&mut runtime, plan).await?;
        Ok(SignIn {
            url: started.url,
            attempt: started.attempt,
            patience: self.context.patience,
        })
    }

    /// Signs out: clears the tokens of every account this app has signed
    /// in with from this machine, and tells OpenAI each session is over.
    /// The registrations are kept for the next sign-in.
    ///
    /// # Errors
    ///
    /// [`ChatGptErrorKind::Store`] when the sign-in could not be cleared
    /// from this machine, [`ChatGptErrorKind::TimedOut`] when it took too
    /// long, and [`ChatGptErrorKind::ShuttingDown`] when the runtime has
    /// stopped.
    pub async fn sign_out(&self) -> Result<SignedOut, ChatGptError> {
        self.session
            .ask_with_timeout(SignOut, SIGN_OUT_WAIT)
            .await
            .map_err(asked)?
            .0
    }

    /// The source a model client takes its access tokens from.
    #[must_use]
    pub fn access_tokens(&self) -> Arc<dyn AccessTokens> {
        Arc::new(SessionTokens {
            session: self.session.clone(),
        })
    }

    /// A model client for `config` that sends this sign-in's token.
    ///
    /// The token is sent to the API it was issued for and nowhere else. A
    /// `config` that leaves the base URL at OpenAI's is sent there; one
    /// that names any other address is refused.
    ///
    /// # Errors
    ///
    /// When `config`'s base URL is not the API this sign-in is for, because
    /// the person's token would be sent there, and as
    /// [`ResponsesClient::new`].
    pub fn client(&self, config: &ProviderConfig) -> Result<ResponsesClient, LLMError> {
        let same = |a: &str, b: &str| a.trim_end_matches('/') == b.trim_end_matches('/');
        let api = &self.context.http.endpoints().api;
        let mut config = config.clone();
        if same(&config.base_url, &ProviderConfig::chatgpt_plan("").base_url) {
            config.base_url.clone_from(api);
        } else if !same(&config.base_url, api) {
            return Err(LLMError::invalid_config(
                "base_url",
                format!(
                    "`{}` is not where a ChatGPT sign-in may be used: its token is sent to \
                     {api} and nowhere else, since whoever runs another address would get the \
                     use of the person's plan; remove `base_url` from this provider",
                    config.base_url
                ),
            ));
        }
        ResponsesClient::new(&config, self.access_tokens())
    }
}

/// A sign-in that is waiting for the person to finish in their browser.
#[derive(Debug)]
pub struct SignIn {
    url: String,
    attempt: ActorHandle,
    patience: Duration,
}

impl SignIn {
    /// The address to open in the person's browser.
    ///
    /// It names the account by its email. Show it or open it, and do not log
    /// it.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Waits until the person has finished, declined or taken too long.
    ///
    /// An account that signed in without allowing plan usage is still
    /// signed in: check [`AccountStatus::plan_enabled`].
    ///
    /// # Errors
    ///
    /// Why nobody was signed in.
    pub async fn finished(self) -> Result<AccountStatus, ChatGptError> {
        // The attempt gives up by itself when the person's time is over.
        // This waits a little longer than that, for an exchange that began
        // at the last moment.
        let wait = self.patience + sign_in::EXCHANGE_ROOM;
        let outcome = self
            .attempt
            .ask_with_timeout(sign_in::AwaitOutcome, wait)
            .await;
        let _ = self.attempt.stop().await;
        outcome.map_err(asked)?.0
    }

    /// Gives the attempt up and closes the local address.
    pub async fn cancel(self) {
        self.attempt.send(sign_in::Cancel).await;
        let _ = self.attempt.stop().await;
    }

    /// A handle that gives this attempt up from somewhere else, such as a
    /// Cancel button shown while [`finished`](Self::finished) is waiting.
    /// `finished` then returns [`ChatGptErrorKind::Cancelled`].
    #[must_use]
    pub fn canceller(&self) -> SignInCanceller {
        SignInCanceller {
            attempt: self.attempt.clone(),
        }
    }
}

/// Gives a sign-in up while something else waits for it. Cheap to clone.
#[derive(Debug, Clone)]
pub struct SignInCanceller {
    attempt: ActorHandle,
}

impl SignInCanceller {
    /// Gives the attempt up and closes the local address. Does nothing
    /// when the attempt is already over.
    pub async fn cancel(&self) {
        self.attempt.send(sign_in::Cancel).await;
    }
}

/// Tokens from the session actor, for a model client.
///
/// A client calls this from the task its request runs on, which is not an
/// actor's handler, so waiting for the session's answer holds up nothing.
#[derive(Debug)]
struct SessionTokens {
    session: ActorHandle,
}

impl SessionTokens {
    async fn token(&self, refused: Option<&AccessToken>) -> Result<AccessToken, LLMError> {
        let refused = refused.map(|token| Secret::new(token.expose()));
        let answer = self
            .session
            .ask_with_timeout(GetAccessToken { refused }, TOKEN_WAIT)
            .await
            .map_err(|error| match error {
                AskError::TimedOut { .. } => {
                    LLMError::network("the ChatGPT sign-in did not answer in time")
                }
                _ => LLMError::shutting_down(),
            })?;
        answer
            .0
            .map(|token| AccessToken::new(token.expose()))
            .map_err(|error| match error.kind {
                ChatGptErrorKind::NotSignedIn
                | ChatGptErrorKind::SessionEnded { .. }
                | ChatGptErrorKind::PlanNotEnabled => LLMError::sign_in_required(error.to_string()),
                _ => LLMError::network(error.to_string()),
            })
    }
}

#[acton_llm::async_trait]
impl AccessTokens for SessionTokens {
    async fn current(&self) -> Result<AccessToken, LLMError> {
        self.token(None).await
    }

    async fn replace(&self, refused: &AccessToken) -> Result<AccessToken, LLMError> {
        self.token(Some(refused)).await
    }
}
