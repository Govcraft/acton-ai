//! One sign-in attempt, from the address to open to the saved account.
//!
//! Each attempt is its own short-lived actor. It owns what is fresh for
//! that attempt and must not outlive it: the `state`, the nonce, the PKCE
//! verifier, and the listener on this machine that the browser returns to.
//!
//! 1. The browser returns to the listener. The listener's task hands the
//!    query to the actor and shows the person the page the actor chose.
//! 2. The actor checks `state` before it believes anything else. An answer
//!    that is not this attempt's is dropped and the attempt goes on.
//! 3. For a real answer, a tracked task exchanges the code, checks the ID
//!    token, and saves the account. The outcome returns as a message.
//! 4. Whoever started the attempt is waiting on [`AwaitOutcome`] and is
//!    answered then, or when the attempt runs out of time.

use super::error::{ChatGptError, ChatGptErrorKind};
use super::oauth::{self, Attempt, Expected, Granted, Registration};
use super::session::{blocking, AccountStatus, Context, SignedIn};
use super::store::AccountRecord;
use acton_reactive::prelude::*;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;

/// The port OpenAI's documentation uses in its example. Another free port
/// is taken when this one is in use: only the port may vary.
const PREFERRED_PORT: u16 = 1455;

/// How long a person has to finish in the browser.
pub(crate) const PATIENCE: Duration = Duration::from_secs(300);

/// How much longer than that a caller waits for the outcome: the time the
/// code exchange and the key download may take once the person is back.
pub(crate) const EXCHANGE_ROOM: Duration = Duration::from_secs(90);

/// How long the browser has to send its request once it has connected.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// The most of a request that is read. A callback is a few hundred bytes.
const REQUEST_LIMIT: usize = 16 * 1024;

/// The browser came back with this query.
#[acton_message]
struct CallbackArrived {
    query: String,
}

impl Request for CallbackArrived {
    type Response = Page;
}

/// What to show the person in the browser.
#[acton_message]
#[derive(Copy, PartialEq, Eq)]
enum Page {
    /// The answer was this attempt's and is being finished.
    Continue,
    /// The person declined, or the sign-in page reported an error.
    NotSignedIn,
    /// The request was not an answer to this attempt.
    NotOurs,
}

/// The code exchange and the checks after it finished.
#[acton_message]
struct ExchangeSettled(Result<AccountRecord, ChatGptError>);

/// The person took too long.
#[acton_message]
struct OutOfTime;

/// Gives the attempt up.
#[acton_message]
pub(crate) struct Cancel;

/// Asks how the attempt ended, and waits until it has.
#[acton_message]
pub(crate) struct AwaitOutcome;

/// The answer to [`AwaitOutcome`].
#[acton_message]
pub(crate) struct Outcome(pub(crate) Result<AccountStatus, ChatGptError>);

impl Request for AwaitOutcome {
    type Response = Outcome;
}

/// What an attempt is started with.
#[derive(Debug, Clone)]
pub(crate) struct Plan {
    pub(crate) context: Arc<Context>,
    pub(crate) session: ActorHandle,
    pub(crate) registration: Registration,
    /// The saved account being signed in again, which the new sign-in must
    /// turn out to be.
    pub(crate) returning: Option<AccountRecord>,
    pub(crate) host_id: String,
    pub(crate) app_name: String,
}

/// A started attempt: the address to open, and the actor to ask.
#[derive(Debug, Clone)]
pub(crate) struct Started {
    pub(crate) url: String,
    pub(crate) attempt: ActorHandle,
}

#[acton_actor]
struct SignInAttempt {
    plan: Option<Plan>,
    attempt: Option<Attempt>,
    /// A code is being exchanged. Later callbacks are not this attempt's.
    exchanging: bool,
    outcome: Option<Result<AccountStatus, ChatGptError>>,
    waiting: Vec<OutboundEnvelope>,
    deadline: Option<ScheduledSend>,
    /// Tells the listener's task to close the port.
    listening: Option<watch::Sender<bool>>,
    /// The open address, until the actor hands it to its listener task.
    listener: Option<(TcpListener, watch::Receiver<bool>)>,
}

/// Opens the local address, builds the address to open in the browser and
/// starts the actor that sees the attempt through.
pub(crate) async fn start(runtime: &mut ActorRuntime, plan: Plan) -> Result<Started, ChatGptError> {
    let listener = bind().await?;
    let port = listener
        .local_addr()
        .map_err(|e| ChatGptErrorKind::Listener {
            message: e.to_string(),
        })?
        .port();
    let attempt = Attempt::new(port)?;
    let url = oauth::authorize_url(
        plan.context.http.endpoints(),
        &plan.registration,
        &plan.host_id,
        &attempt,
    )?;

    let (stop, stopped) = watch::channel(false);
    let mut builder = runtime.new_actor_with_name::<SignInAttempt>("chatgpt_sign_in".to_string());
    builder.model.plan = Some(plan);
    builder.model.attempt = Some(attempt);
    builder.model.listening = Some(stop);
    builder.model.listener = Some((listener, stopped));

    builder
        .mutate_on::<CallbackArrived>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let (page, answers) = on_callback(actor, &ctx.message().query);
            Reply::pending(async move {
                reply.send(page).await;
                if let Some(answers) = answers {
                    answers.send().await;
                }
            })
        })
        .mutate_on::<ExchangeSettled>(|actor, ctx| {
            let result = ctx.message().0.clone();
            let session = actor.model.plan.as_ref().map(|plan| plan.session.clone());
            let signed_in = result.as_ref().ok().cloned();
            let answers = finish(actor, result.map(|record| AccountStatus::of(&record)));
            Reply::pending(async move {
                // The session learns of the account before anyone is told
                // the sign-in is done, so a request made right after finds
                // it.
                if let (Some(session), Some(record)) = (session, signed_in) {
                    session.send(SignedIn(record)).await;
                }
                answers.send().await;
            })
        })
        .mutate_on::<OutOfTime>(|actor, _| {
            let answers = finish(actor, Err(ChatGptErrorKind::TimedOut.into()));
            Reply::pending(answers.send())
        })
        .mutate_on::<Cancel>(|actor, _| {
            let answers = finish(actor, Err(ChatGptErrorKind::Cancelled.into()));
            Reply::pending(answers.send())
        })
        .mutate_on::<AwaitOutcome>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            match actor.model.outcome.clone() {
                Some(outcome) => Reply::pending(async move { reply.send(Outcome(outcome)).await }),
                None => {
                    actor.model.waiting.push(reply);
                    Reply::ready()
                }
            }
        })
        .mutate_on::<Arm>(|actor, _| {
            let patience = actor
                .model
                .plan
                .as_ref()
                .map_or(PATIENCE, |plan| plan.context.patience);
            actor.model.deadline = Some(actor.handle().send_after(OutOfTime, patience));
            // The listener is I/O that runs beside the actor's messages. It
            // is tracked by the actor, decides nothing itself, and ends when
            // the actor says so or stops. It is started here, on the actor's
            // own worker, which is where the network can be reached from.
            if let Some((listener, stopped)) = actor.model.listener.take() {
                let app_name = actor
                    .model
                    .plan
                    .as_ref()
                    .map(|plan| plan.app_name.clone())
                    .unwrap_or_default();
                let attempt = actor.handle().clone();
                actor
                    .handle()
                    .tracker()
                    .spawn(listen(listener, attempt, app_name, stopped));
            }
            Reply::ready()
        });

    let handle = builder.start().await;
    handle.send(Arm).await;
    Ok(Started {
        url: url.into(),
        attempt: handle,
    })
}

/// Sets the attempt's deadline, as the actor's first message.
#[acton_message]
struct Arm;

/// The callers to answer once an attempt has ended.
struct Answers {
    waiting: Vec<OutboundEnvelope>,
    outcome: Result<AccountStatus, ChatGptError>,
}

impl Answers {
    async fn send(self) {
        for reply in self.waiting {
            reply.send(Outcome(self.outcome.clone())).await;
        }
    }
}

/// Ends the attempt with `outcome`, unless it has already ended: the first
/// ending stands.
fn finish(
    actor: &mut ManagedActor<acton_reactive::prelude::Started, SignInAttempt>,
    outcome: Result<AccountStatus, ChatGptError>,
) -> Answers {
    let model = &mut actor.model;
    if let Some(deadline) = model.deadline.take() {
        deadline.cancel();
    }
    if let Some(listening) = model.listening.take() {
        let _ = listening.send(true);
    }
    // The verifier and the state are of no further use to anyone.
    model.attempt = None;
    let outcome = model.outcome.get_or_insert(outcome).clone();
    Answers {
        waiting: std::mem::take(&mut model.waiting),
        outcome,
    }
}

/// Decides what a callback means and what the browser shows. An attempt
/// that ends here, declined or failed, also has callers to answer.
fn on_callback(
    actor: &mut ManagedActor<acton_reactive::prelude::Started, SignInAttempt>,
    query: &str,
) -> (Page, Option<Answers>) {
    let (Some(plan), Some(attempt)) = (actor.model.plan.clone(), actor.model.attempt.clone())
    else {
        return (Page::NotOurs, None);
    };
    if actor.model.exchanging || actor.model.outcome.is_some() {
        return (Page::NotOurs, None);
    }
    match oauth::read_callback(query, &attempt, &plan.registration) {
        Ok(granted) => {
            actor.model.exchanging = true;
            let this = actor.handle().clone();
            // The network is waited on in a task the actor tracks. The
            // outcome comes back as a message.
            actor.handle().tracker().spawn(async move {
                let result = complete(&plan, &attempt, &granted).await;
                this.send(ExchangeSettled(result)).await;
            });
            (Page::Continue, None)
        }
        // Not an answer to this attempt. Anything on this machine can call
        // the port, so the attempt goes on waiting for the real one.
        Err(error) if error.kind == ChatGptErrorKind::StateMismatch => (Page::NotOurs, None),
        // Declined, or an error from the sign-in page: no code is exchanged.
        Err(error) => (Page::NotSignedIn, Some(finish(actor, Err(error)))),
    }
}

/// Exchanges the code, checks who signed in, and saves the account.
async fn complete(
    plan: &Plan,
    attempt: &Attempt,
    granted: &Granted,
) -> Result<AccountRecord, ChatGptError> {
    let context = &plan.context;
    let endpoints = context.http.endpoints();
    let tokens = context.http.exchange(granted, attempt).await?;
    let Some(id_token) = tokens.id_token.clone() else {
        return Err(ChatGptError::id_token("the sign-in returned none"));
    };
    let keys = context.http.jwks().await?;
    let identity = oauth::validate_id_token(
        id_token.expose(),
        &keys,
        Expected {
            issuer: &endpoints.issuer,
            audience: &granted.client_id,
            nonce: &attempt.nonce,
            now: context.now(),
        },
    )?;
    if plan
        .returning
        .as_ref()
        .is_some_and(|saved| saved.subject != identity.subject)
    {
        return Err(ChatGptErrorKind::AccountMismatch.into());
    }

    let store = context.store.clone();
    let now = context.now();
    let issuer = endpoints.issuer.clone();
    let host_id = plan.host_id.clone();
    let client_id = granted.client_id.clone();
    let returning = plan.returning.clone();
    blocking(move || {
        let _lock = store.lock()?;
        // The same registration signing in again keeps its record. A
        // registration is a client ID together with the account it was
        // issued to.
        let existing = match returning {
            Some(saved) => Some(saved),
            None => store
                .accounts()?
                .into_iter()
                .find(|a| a.client_id == client_id && a.subject == identity.subject),
        };
        let record = AccountRecord {
            id: existing
                .as_ref()
                .map_or_else(AccountRecord::new_id, |saved| saved.id.clone()),
            welcomed: existing.is_some_and(|saved| saved.welcomed),
            email: identity.email,
            issuer,
            subject: identity.subject,
            client_id,
            ext_agent_host_id: host_id,
            scopes: tokens.scopes(),
            id_token: Some(id_token),
            access_token: Some(tokens.access_token),
            refresh_token: tokens.refresh_token,
            token_type: "Bearer".into(),
            expires_in: tokens.expires_in.unwrap_or(3600),
            saved_at: now,
            earliest_refresh_at: tokens.earliest_refresh_at,
        };
        store.save(&record)?;
        store.set_active(Some(&record.id))?;
        Ok(record)
    })
    .await
}

/// Opens the callback address on this machine only.
async fn bind() -> Result<TcpListener, ChatGptError> {
    for port in [PREFERRED_PORT, 0] {
        if let Ok(listener) = TcpListener::bind(("127.0.0.1", port)).await {
            return Ok(listener);
        }
    }
    Err(ChatGptErrorKind::Listener {
        message: "no port on 127.0.0.1 could be opened".into(),
    }
    .into())
}

/// Serves the callback address until the attempt says to stop.
async fn listen(
    listener: TcpListener,
    attempt: ActorHandle,
    app_name: String,
    mut stopped: watch::Receiver<bool>,
) {
    loop {
        let stream = tokio::select! {
            _ = stopped.changed() => return,
            accepted = listener.accept() => match accepted {
                Ok((stream, _)) => stream,
                Err(_) => continue,
            },
        };
        // One connection at a time, each with a deadline, so that a
        // connection that says nothing cannot hold the port.
        if matches!(
            serve(stream, &attempt, &app_name).await,
            Page::Continue | Page::NotSignedIn
        ) {
            return;
        }
    }
}

/// Answers one request, and says what it turned out to be.
async fn serve(mut stream: TcpStream, attempt: &ActorHandle, app_name: &str) -> Page {
    // The deadline is on reading the request, so that a connection that
    // says nothing cannot hold the port. The exchange has its own.
    let target = tokio::time::timeout(REQUEST_TIMEOUT, read_target(&mut stream)).await;
    let Some(target) = target.ok().flatten() else {
        respond(
            &mut stream,
            400,
            "Bad request",
            "This address only finishes a sign-in.",
        )
        .await;
        return Page::NotOurs;
    };
    let (path, query) = target.split_once('?').unwrap_or((&target, ""));
    if path != oauth::CALLBACK_PATH {
        respond(
            &mut stream,
            404,
            "Not found",
            "This address only finishes a sign-in.",
        )
        .await;
        return Page::NotOurs;
    }
    let page = attempt
        .ask(CallbackArrived {
            query: query.to_string(),
        })
        .await
        .unwrap_or(Page::NotOurs);
    let app = escape(app_name);
    match page {
        Page::Continue => {
            // The page says how it ended, so it waits for the exchange.
            let outcome = attempt.ask_with_timeout(AwaitOutcome, EXCHANGE_ROOM).await;
            match outcome.map(|outcome| outcome.0) {
                Ok(Ok(_)) => {
                    let body = format!("You can close this tab and return to {app}.");
                    respond(&mut stream, 200, "Signed in with ChatGPT", &body).await;
                }
                Ok(Err(_)) => {
                    let body = format!("The sign-in did not finish. Return to {app} to see why.");
                    respond(&mut stream, 200, "Not signed in", &body).await;
                }
                // The attempt has ended and nobody is left to ask.
                Err(_) => {
                    let body = format!("Return to {app} to see whether you are signed in.");
                    respond(&mut stream, 200, "Return to the app", &body).await;
                }
            }
        }
        Page::NotSignedIn => {
            let body = format!("Nothing was changed. Return to {app} to try again.");
            respond(&mut stream, 200, "Not signed in", &body).await;
        }
        Page::NotOurs => {
            let body = format!("This is not the sign-in {app} is waiting for.");
            respond(&mut stream, 400, "Not signed in", &body).await;
        }
    }
    page
}

/// The target of a `GET` request line, read from the start of a request.
async fn read_target(stream: &mut TcpStream) -> Option<String> {
    let mut request = Vec::new();
    let mut chunk = [0_u8; 1024];
    while !request.windows(2).any(|pair| pair == b"\r\n") {
        let read = stream.read(&mut chunk).await.ok()?;
        if read == 0 || request.len() + read > REQUEST_LIMIT {
            return None;
        }
        request.extend_from_slice(&chunk[..read]);
    }
    let line = request.split(|&byte| byte == b'\r').next()?;
    let line = std::str::from_utf8(line).ok()?;
    let mut words = line.split(' ');
    match (words.next()?, words.next()?) {
        ("GET", target) if target.starts_with('/') => Some(target.to_string()),
        _ => None,
    }
}

async fn respond(stream: &mut TcpStream, status: u16, title: &str, body: &str) {
    let html = format!(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>{title}</title>\
         <body style=\"font-family:system-ui,sans-serif;margin:4rem auto;max-width:32rem\">\
         <h1>{title}</h1><p>{body}</p></body></html>"
    );
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: text/html; charset=utf-8\r\n\
         Content-Length: {length}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{html}",
        reason = if status == 200 { "OK" } else { "Error" },
        length = html.len(),
    );
    let _ = stream.write_all(response.as_bytes()).await;
    let _ = stream.shutdown().await;
}

/// An app's name, safe to put in a page.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
