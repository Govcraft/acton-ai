//! The actor that owns a ChatGPT sign-in while the program runs.
//!
//! One [`ChatGptSession`] holds the active account's tokens. Nothing else
//! in the process does: a model client asks it for the access token of each
//! request, and it is the only one that renews.
//!
//! - A caller whose token is still good is answered at once.
//! - A caller whose token is about to expire, or was refused by the API, is
//!   parked. One renewal runs, in a task the actor tracks, and every parked
//!   caller is answered when it settles.
//! - A renewal is also scheduled shortly before each token expires, so that
//!   a request rarely has to wait for one.
//!
//! Refresh tokens rotate: using one makes it worthless. Two processes of
//! the same app share one credential folder, so the renewal task takes the
//! folder's lock, reads the record again, and adopts a token another
//! process has already renewed instead of spending the old refresh token a
//! second time.

use super::error::{ChatGptError, ChatGptErrorKind};
use super::http::Http;
use super::oauth::TokenResponse;
use super::secret::Secret;
use super::store::{AccountRecord, Store};
use crate::clock::TimeSource;
use acton_reactive::prelude::*;
use std::sync::Arc;
use std::time::Duration;

/// A token with less than this left is renewed before it is handed out.
const FRESH_FOR_SECS: u64 = 60;

/// How long before expiry the scheduled renewal runs.
const RENEW_AHEAD_SECS: u64 = 300;

/// What the session's tasks need: where the credentials are, how to reach
/// the sign-in service, and what time it is.
#[derive(Debug, Clone)]
pub(crate) struct Context {
    pub(crate) store: Store,
    pub(crate) http: Http,
    pub(crate) time: TimeSource,
    /// How long a sign-in waits for the person.
    pub(crate) patience: Duration,
}

impl Context {
    /// Seconds since the epoch.
    pub(crate) fn now(&self) -> u64 {
        u64::try_from(self.time.now().as_utc().timestamp()).unwrap_or(0)
    }
}

/// Asks for the access token to send with a request.
///
/// `refused` is a token the API has just turned down. The answer is then
/// never that token: it is renewed first.
#[acton_message]
pub(crate) struct GetAccessToken {
    pub(crate) refused: Option<Secret>,
}

/// The answer to [`GetAccessToken`].
#[acton_message]
pub(crate) struct AccessTokenAnswer(pub(crate) Result<Secret, ChatGptError>);

impl Request for GetAccessToken {
    type Response = AccessTokenAnswer;
}

/// Asks who is signed in.
#[acton_message]
pub(crate) struct GetStatus;

impl Request for GetStatus {
    type Response = SessionStatus;
}

/// Who is signed in, without any credential.
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub struct SessionStatus {
    /// The saved account requests are made as, if there is one. It may be
    /// signed out: see [`AccountStatus::signed_in`].
    pub account: Option<AccountStatus>,
}

impl SessionStatus {
    /// Whether requests can be made on a ChatGPT plan right now.
    #[must_use]
    pub fn can_use_plan(&self) -> bool {
        self.plan_unavailable().is_none()
    }

    /// Why no request can be made on a ChatGPT plan right now, or `None`
    /// when one can.
    #[must_use]
    pub fn plan_unavailable(&self) -> Option<PlanUnavailable> {
        match &self.account {
            None => Some(PlanUnavailable::NobodySignedIn),
            Some(account) if !account.signed_in => Some(PlanUnavailable::SignInEnded),
            Some(account) if !account.plan_enabled => Some(PlanUnavailable::NotIncluded),
            Some(_) => None,
        }
    }
}

/// Why no request can be made on a ChatGPT plan. Signing in again is what
/// helps in every case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PlanUnavailable {
    /// Nobody has signed in on this machine for this app.
    NobodySignedIn,
    /// The sign-in ended, or the person signed out.
    SignInEnded,
    /// The sign-in does not include permission to use the plan.
    NotIncluded,
}

impl std::fmt::Display for PlanUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NobodySignedIn => "nobody is signed in",
            Self::SignInEnded => "the sign-in has ended or was signed out",
            Self::NotIncluded => "the sign-in does not include permission to use the plan",
        })
    }
}

/// One saved account, as it may be shown to a person.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct AccountStatus {
    /// The email of the account, to recognize it by. Two registrations can
    /// share one.
    pub email: Option<String>,
    /// Whether its sign-in is in place. `false` after signing out, or once
    /// the sign-in has ended.
    pub signed_in: bool,
    /// Whether the sign-in includes permission to use the plan.
    pub plan_enabled: bool,
    /// Whether the person has yet to be told, once, that this app uses
    /// their ChatGPT plan.
    pub first_time: bool,
}

impl AccountStatus {
    pub(crate) fn of(record: &AccountRecord) -> Self {
        Self {
            email: record.email.clone(),
            signed_in: record.is_signed_in(),
            plan_enabled: record.plan_enabled(),
            first_time: !record.welcomed,
        }
    }
}

/// A sign-in finished and its record is saved: use it from now on.
#[acton_message]
pub(crate) struct SignedIn(pub(crate) AccountRecord);

/// The person has been told, once, that this app uses their plan.
#[acton_message]
pub(crate) struct Welcomed;

/// Asks to sign out.
#[acton_message]
pub(crate) struct SignOut;

impl Request for SignOut {
    type Response = SignOutAnswer;
}

/// How a sign-out went, or why the sign-in could not be cleared from this
/// machine.
#[acton_message]
pub(crate) struct SignOutAnswer(pub(crate) Result<SignedOut, ChatGptError>);

/// How a sign-out went.
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub struct SignedOut {
    /// Whether any account of this app was signed in. Signing out covers
    /// every account the app has signed in with, not only the active one.
    pub was_signed_in: bool,
    /// Whether OpenAI confirmed, for every one of them, that the session
    /// is over there too. When it did not, the tokens are still gone from
    /// this machine, and the person can disconnect the app in their
    /// ChatGPT settings.
    pub revoked: bool,
}

/// Broadcast when a sign-in can no longer be renewed, so that whatever
/// shows the person their session can say so.
#[acton_message]
#[derive(PartialEq, Eq)]
pub struct SessionEnded {
    /// Why, as an error to show.
    pub error: ChatGptError,
}

/// Sets the renewal timer for the account the actor started with.
#[acton_message]
struct Arm;

/// The scheduled renewal is due.
#[acton_message]
struct RenewDue {
    generation: u64,
}

/// A renewal finished.
#[acton_message]
struct RenewalSettled {
    generation: u64,
    result: Result<AccountRecord, ChatGptError>,
}

/// What to do with a request for a token.
#[derive(Debug, PartialEq, Eq)]
enum Decision {
    Answer(Result<Secret, ChatGptError>),
    Renew,
}

/// The actor that owns the active account's tokens.
#[acton_actor]
pub(crate) struct ChatGptSession {
    context: Option<Arc<Context>>,
    account: Option<AccountRecord>,
    /// Counts sign-ins and sign-outs. A renewal that was started for an
    /// earlier account must not put that account back.
    generation: u64,
    renewing: bool,
    /// Callers waiting for the renewal, each with the token it was refused.
    waiting: Vec<(OutboundEnvelope, Option<Secret>)>,
    timer: Option<ScheduledSend>,
    /// Why the last renewal failed, when it failed for a reason that may
    /// pass. Held only until the parked callers have been answered.
    last_failure: Option<ChatGptError>,
}

impl ChatGptSession {
    /// What a caller gets, given the account as it is at `now`.
    ///
    /// `can_renew` is false right after a renewal failed for a reason that
    /// may pass. A token that still works is then handed out as it is, and
    /// only a caller with nothing usable is told of the failure.
    fn decide(&self, refused: Option<&Secret>, now: u64, can_renew: bool) -> Decision {
        let Some(account) = self.account.as_ref().filter(|a| a.is_signed_in()) else {
            return Decision::Answer(Err(ChatGptErrorKind::NotSignedIn.into()));
        };
        if !account.plan_enabled() {
            return Decision::Answer(Err(ChatGptErrorKind::PlanNotEnabled.into()));
        }
        let Some(token) = account.access_token.as_ref() else {
            return Decision::Answer(Err(ChatGptErrorKind::NotSignedIn.into()));
        };
        let was_refused = refused == Some(token);
        let left = account.expires_at().saturating_sub(now);
        if !was_refused && left > if can_renew { FRESH_FOR_SECS } else { 0 } {
            Decision::Answer(Ok(token.clone()))
        } else {
            Decision::Renew
        }
    }

    /// When to renew on schedule: a while before the token expires, and
    /// not before the service allows.
    fn renew_in(account: &AccountRecord, now: u64) -> Duration {
        let ahead = account.expires_at().saturating_sub(RENEW_AHEAD_SECS);
        let at = ahead.max(account.earliest_refresh_at.unwrap_or(0));
        Duration::from_secs(at.saturating_sub(now))
    }

    /// Starts the actor with the account that was active when the program
    /// started, if any.
    pub(crate) async fn spawn(
        runtime: &mut ActorRuntime,
        context: Arc<Context>,
        account: Option<AccountRecord>,
    ) -> ActorHandle {
        let mut builder = runtime.new_actor_with_name::<Self>("chatgpt_session".to_string());
        builder.model.context = Some(context);
        builder.model.account = account;

        builder
            .mutate_on::<Arm>(|actor, _| {
                let account = actor
                    .model
                    .account
                    .clone()
                    .filter(AccountRecord::is_signed_in);
                if let Some((account, context)) = account.zip(actor.model.context.clone()) {
                    schedule(actor, &account, context.now());
                }
                Reply::ready()
            })
            .mutate_on::<GetAccessToken>(|actor, ctx| {
                let refused = ctx.message().refused.clone();
                let reply = ctx.reply_envelope();
                let Some(context) = actor.model.context.clone() else {
                    return Reply::ready();
                };
                match actor.model.decide(refused.as_ref(), context.now(), true) {
                    Decision::Answer(answer) => {
                        Reply::pending(async move { reply.send(AccessTokenAnswer(answer)).await })
                    }
                    Decision::Renew => {
                        actor.model.waiting.push((reply, refused));
                        start_renewal(actor, &context);
                        Reply::ready()
                    }
                }
            })
            .mutate_on::<RenewDue>(|actor, ctx| {
                if ctx.message().generation == actor.model.generation {
                    if let Some(context) = actor.model.context.clone() {
                        start_renewal(actor, &context);
                    }
                }
                Reply::ready()
            })
            .mutate_on::<RenewalSettled>(|actor, ctx| {
                let settled = ctx.message().clone();
                let Some(context) = actor.model.context.clone() else {
                    return Reply::ready();
                };
                actor.model.renewing = false;
                let now = context.now();
                let mut ended = None;
                let mut can_renew = true;
                if settled.generation == actor.model.generation {
                    match settled.result {
                        Ok(record) => {
                            schedule(actor, &record, now);
                            actor.model.account = Some(record);
                        }
                        Err(error) if error.needs_sign_in() => {
                            // The task has already cleared the tokens on
                            // disk. The registration is kept for next time.
                            actor.model.account =
                                actor.model.account.take().map(AccountRecord::signed_out);
                            cancel_timer(actor);
                            ended = Some(error);
                        }
                        Err(error) => {
                            tracing::warn!(%error, "could not renew the ChatGPT sign-in");
                            can_renew = false;
                            actor.model.last_failure = Some(error);
                        }
                    }
                }
                // Every parked caller is answered now, from the account as
                // it stands. One that still has nothing usable after a
                // failure that may pass is told of that failure.
                let failure = actor.model.last_failure.take();
                let answers: Vec<_> = std::mem::take(&mut actor.model.waiting)
                    .into_iter()
                    .map(|(reply, refused)| {
                        let answer = match actor.model.decide(refused.as_ref(), now, can_renew) {
                            Decision::Answer(answer) => answer,
                            Decision::Renew => Err(failure.clone().unwrap_or_else(|| {
                                ChatGptError::network("the sign-in could not be renewed")
                            })),
                        };
                        (reply, answer)
                    })
                    .collect();
                let broker = actor.broker().clone();
                Reply::pending(async move {
                    for (reply, answer) in answers {
                        reply.send(AccessTokenAnswer(answer)).await;
                    }
                    if let Some(error) = ended {
                        broker.broadcast(SessionEnded { error }).await;
                    }
                })
            })
            .mutate_on::<SignedIn>(|actor, ctx| {
                let record = ctx.message().0.clone();
                actor.model.generation += 1;
                if let Some(context) = actor.model.context.clone() {
                    schedule(actor, &record, context.now());
                }
                actor.model.account = Some(record);
                Reply::ready()
            })
            .mutate_on::<Welcomed>(|actor, _| {
                let Some(context) = actor.model.context.clone() else {
                    return Reply::ready();
                };
                let Some(account) = actor.model.account.as_mut().filter(|a| !a.welcomed) else {
                    return Reply::ready();
                };
                account.welcomed = true;
                let id = account.id.clone();
                // Only this one fact is written, to the record as it is on
                // disk, so that tokens another process renewed stay put.
                actor.handle().tracker().spawn(async move {
                    let store = context.store.clone();
                    let saved = blocking(move || {
                        let _lock = store.lock()?;
                        match store.account(&id)? {
                            Some(mut record) => {
                                record.welcomed = true;
                                store.save(&record)
                            }
                            None => Ok(()),
                        }
                    })
                    .await;
                    if let Err(error) = saved {
                        tracing::warn!(%error, "could not save that the plan notice was shown");
                    }
                });
                Reply::ready()
            })
            .mutate_on::<GetStatus>(|actor, ctx| {
                let status = SessionStatus {
                    account: actor.model.account.as_ref().map(AccountStatus::of),
                };
                let reply = ctx.reply_envelope();
                Reply::pending(async move { reply.send(status).await })
            })
            .mutate_on::<SignOut>(|actor, ctx| {
                let reply = ctx.reply_envelope();
                let Some(context) = actor.model.context.clone() else {
                    return Reply::ready();
                };
                actor.model.generation += 1;
                cancel_timer(actor);
                actor.model.account = actor.model.account.take().map(AccountRecord::signed_out);
                // Whoever was waiting for a token is not getting one.
                let parked = std::mem::take(&mut actor.model.waiting);
                actor.handle().tracker().spawn(async move {
                    for (waiter, _) in parked {
                        let gone = Err(ChatGptErrorKind::NotSignedIn.into());
                        waiter.send(AccessTokenAnswer(gone)).await;
                    }
                    reply.send(SignOutAnswer(sign_out(&context).await)).await;
                });
                Reply::ready()
            });

        let handle = builder.start().await;
        // The timer is the actor's own, so the actor sets it, as its first
        // message.
        handle.send(Arm).await;
        handle
    }
}

fn cancel_timer(actor: &mut ManagedActor<Started, ChatGptSession>) {
    if let Some(timer) = actor.model.timer.take() {
        timer.cancel();
    }
}

/// Sets the timer for the next scheduled renewal of `record`.
fn schedule(actor: &mut ManagedActor<Started, ChatGptSession>, record: &AccountRecord, now: u64) {
    cancel_timer(actor);
    let generation = actor.model.generation;
    let delay = ChatGptSession::renew_in(record, now);
    actor.model.timer = Some(actor.handle().send_after(RenewDue { generation }, delay));
}

/// Starts a renewal unless one is running or nobody is signed in.
fn start_renewal(actor: &mut ManagedActor<Started, ChatGptSession>, context: &Arc<Context>) {
    let Some(account) = actor
        .model
        .account
        .clone()
        .filter(AccountRecord::is_signed_in)
    else {
        return;
    };
    if actor.model.renewing {
        return;
    }
    actor.model.renewing = true;
    let generation = actor.model.generation;
    let session = actor.handle().clone();
    let context = Arc::clone(context);
    // The network and the file system are waited on here, in a task the
    // actor tracks, and never in a handler. The outcome comes back as a
    // message.
    actor.handle().tracker().spawn(async move {
        let result = renew(&context, account).await;
        session.send(RenewalSettled { generation, result }).await;
    });
}

/// Runs file system work that blocks, off the async threads.
pub(crate) async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, ChatGptError> + Send + 'static,
) -> Result<T, ChatGptError> {
    // A blocking task, because taking a file lock and syncing a file can
    // both wait on the system. It is awaited right here, by the tracked
    // task that needs the answer.
    tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|_| Err(ChatGptErrorKind::ShuttingDown.into()))
}

/// The record with the tokens of a refresh in place of the old ones.
pub(crate) fn renewed(mut record: AccountRecord, tokens: TokenResponse, now: u64) -> AccountRecord {
    let scopes = tokens.scopes();
    if !scopes.is_empty() {
        record.scopes = scopes;
    }
    record.access_token = Some(tokens.access_token);
    // The refresh token rotates: the one just used is spent.
    if let Some(refresh_token) = tokens.refresh_token {
        record.refresh_token = Some(refresh_token);
    }
    if let Some(id_token) = tokens.id_token {
        record.id_token = Some(id_token);
    }
    record.expires_in = tokens.expires_in.unwrap_or(3600);
    record.earliest_refresh_at = tokens.earliest_refresh_at;
    record.saved_at = now;
    record
}

/// Renews `ours` under the folder's lock, or adopts what another process
/// already renewed.
async fn renew(context: &Arc<Context>, ours: AccountRecord) -> Result<AccountRecord, ChatGptError> {
    let store = context.store.clone();
    let lock = blocking(move || store.lock()).await?;

    let store = context.store.clone();
    let id = ours.id.clone();
    let on_disk = blocking(move || store.account(&id)).await?;
    let Some(on_disk) = on_disk.filter(AccountRecord::is_signed_in) else {
        // Another process signed out while this one was running.
        return Err(ChatGptErrorKind::NotSignedIn.into());
    };
    let now = context.now();
    let another_process_renewed = on_disk.access_token != ours.access_token
        && on_disk.expires_at().saturating_sub(now) > FRESH_FOR_SECS;
    if another_process_renewed {
        return Ok(on_disk);
    }

    let Some(refresh_token) = on_disk.refresh_token.clone() else {
        return Err(ChatGptErrorKind::NotSignedIn.into());
    };
    let result = context
        .http
        .refresh(&on_disk.client_id, &refresh_token)
        .await;
    let record = match result {
        Ok(tokens) => renewed(on_disk, tokens, context.now()),
        Err(error) if error.needs_sign_in() => {
            // The tokens are of no more use. They are cleared on disk too,
            // so that the next start does not try them again.
            let store = context.store.clone();
            blocking(move || store.save(&on_disk.signed_out())).await?;
            return Err(error);
        }
        // Anything else may pass. The credentials stay as they are.
        Err(error) => return Err(error),
    };
    let store = context.store.clone();
    let saved = record.clone();
    blocking(move || store.save(&saved)).await?;
    drop(lock);
    Ok(record)
}

/// Signs every account of this app out: clears their tokens on disk, then
/// tells OpenAI each session is over.
///
/// What is revoked is what is on disk under the folder's lock, not what
/// this process last held. A renewal that was under way has finished by
/// the time the lock is had, so the token it was given is the one that is
/// cleared and revoked, and a renewal that starts later finds nobody
/// signed in.
async fn sign_out(context: &Arc<Context>) -> Result<SignedOut, ChatGptError> {
    let store = context.store.clone();
    let (leaving, cleared) = blocking(move || {
        let _lock = store.lock()?;
        let leaving: Vec<AccountRecord> = store
            .accounts()?
            .into_iter()
            .filter(AccountRecord::is_signed_in)
            .collect();
        let mut cleared = Ok(());
        for record in &leaving {
            if let Err(error) = store.save(&record.clone().signed_out()) {
                cleared = Err(error);
            }
        }
        store.remove_leftovers();
        Ok((leaving, cleared))
    })
    .await?;

    // Also when a file could not be cleared: a token that is still on disk
    // is at least of no more use.
    let mut revoked = !leaving.is_empty();
    for record in &leaving {
        let confirmed = match record.refresh_token.as_ref() {
            Some(refresh_token) => context
                .http
                .revoke(&record.client_id, refresh_token)
                .await
                .inspect_err(|error| tracing::warn!(%error, "OpenAI did not confirm the sign-out"))
                .is_ok(),
            None => false,
        };
        revoked &= confirmed;
    }
    cleared?;
    Ok(SignedOut {
        was_signed_in: !leaving.is_empty(),
        revoked,
    })
}
