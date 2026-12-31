//! LLM Provider actor implementation.
//!
//! The LLM Provider actor manages API calls to language models with
//! rate limiting, retry logic, and streaming support.

use crate::clock::WaitClock;
use crate::error::ProviderFault;
use crate::facade::listing::{AskService, ServiceAnswered, Unanswered};
use crate::llm::describe::{
    AskThinking, DescribeModel, HoldWindow, ModelDescription, TakeSampling, ThinkingLearned,
};
use crate::llm::failover::{CheckHealth, FailoverEvent, ProviderHealth};
use crate::llm::outages::{turned, Outages};
use crate::llm::pacer::{
    AskPermit, ModelGone, PermitBack, PermitId, PermitSaid, SentAnyway, SentBefore, Wait,
    RATE_LIMIT_WINDOW,
};
use crate::messages::{
    CancelRequest, LLMRequest, LLMResponse, LLMStreamEnd, LLMStreamStart, LLMStreamToken,
    LLMStreamToolCall, RequestHeld, RequestSent, RoundOutcome, RoundSettled, StopReason,
    SystemEvent, Usage, UsageReport,
};
use crate::prompt::RequestRefused;
use crate::remedy::{ModelUnfit, Remedy};
use crate::tell;
use crate::types::CorrelationId;
use acton_llm::breaker::{next_state, BreakerState};
use acton_llm::{
    build_client, ClientRequest, LLMClient, LLMError, LLMStreamEvent, ProviderConfig,
    SamplingParams, ThinkingDefault, WindowSettlement,
};
use acton_llm::{ReasoningEffort, ReasoningField};
use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use futures::{FutureExt, TryStreamExt};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

/// Message to initialize the LLM Provider with configuration.
#[acton_message]
#[non_exhaustive]
pub struct InitLLMProvider {
    /// The name this provider is registered under in the runtime.
    ///
    /// This is the **configured** name (the `[providers.NAME]` key), not the
    /// vendor — usage reports are keyed by it so a runtime with two Anthropic
    /// providers can tell them apart.
    pub name: String,
    /// The entry of the configuration it is reached through: another
    /// provider's name for one of that entry's further models, and its own
    /// name for any other. What a person can do about a failure is said of
    /// this one, since the key and the sign-in are kept there.
    pub service: String,
    /// Provider configuration
    pub config: ProviderConfig,
    /// The client to send requests through, when the application supplies
    /// its own. `None` builds the client the configuration describes.
    ///
    /// The client travels in this message and the actor keeps it from then
    /// on: there is no registry of clients to look one up in, and nothing
    /// else holds it unless the application kept its own clone of the `Arc`.
    pub client: Option<Arc<dyn LLMClient>>,
    /// Who counts its requests, when it shares its rate limit with other
    /// models. `None` lets it count its own.
    pacer: Option<ActorHandle>,
    /// What it measures its limits and its breaker by.
    clock: WaitClock,
    /// Who counts its failures, when it shares its breaker with the same
    /// provider of other runtimes. `None` lets it count its own.
    outages: Option<Outages>,
}

impl InitLLMProvider {
    /// Initializes a provider that builds the client its configuration
    /// describes.
    #[must_use]
    pub fn new(name: impl Into<String>, config: ProviderConfig) -> Self {
        let name = name.into();
        Self {
            service: name.clone(),
            name,
            config,
            client: None,
            pacer: None,
            clock: WaitClock::default(),
            outages: None,
        }
    }

    /// Has it ask this [`RequestPacer`](crate::llm::pacer::RequestPacer)
    /// before each request.
    pub(crate) fn with_pacer(mut self, pacer: ActorHandle) -> Self {
        self.pacer = Some(pacer);
        self
    }

    /// Has it measure its limits and its breaker by this clock.
    pub(crate) fn with_clock(mut self, clock: WaitClock) -> Self {
        self.clock = clock;
        self
    }

    /// Has it count its failures with the same provider of other runtimes.
    pub(crate) fn with_outages(mut self, outages: Outages) -> Self {
        self.outages = Some(outages);
        self
    }

    /// Says which entry of the configuration this is a further model of.
    #[must_use]
    pub fn with_service(mut self, service: impl Into<String>) -> Self {
        self.service = service.into();
        self
    }

    /// Has the provider send its requests through this client.
    #[must_use]
    pub fn with_client(mut self, client: Arc<dyn LLMClient>) -> Self {
        self.client = Some(client);
        self
    }
}

/// Tells a provider that it shares its rate limit from here on, because
/// another model was added beside it. What it sent so far counts.
#[acton_message]
pub(crate) struct ShareLimit(pub(crate) ActorHandle);

/// Tells a provider that its failures are counted together with those of the
/// same provider of other runtimes from here on. What it counted so far
/// counts.
#[acton_message]
pub(crate) struct JoinOutages(pub(crate) Outages);

/// What the provider knew of its failures is with the others'.
#[acton_message]
pub(crate) struct OutagesJoined;

impl Request for JoinOutages {
    type Response = OutagesJoined;
}

/// The pacer this provider asked is not there any more.
#[acton_message]
struct PacerGone;

/// What the provider sent so far is with the pacer, ahead of anything a
/// model asks it for after this.
#[acton_message]
pub(crate) struct LimitShared;

impl Request for ShareLimit {
    type Response = LimitShared;
}

/// Internal message for processing queued requests.
#[acton_message]
struct ProcessQueue;

/// Internal message reporting that the provider API refused a request with a
/// rate limit.
///
/// Carries the request back so it can be retried rather than dropped.
#[acton_message]
struct RateLimitReported {
    /// How long the API asked us to wait
    retry_after: Duration,
    /// The request that was refused
    request: LLMRequest,
    /// How many attempts this request has already used
    attempts: u32,
    /// The dispatch that was refused.
    dispatch: DispatchId,
}

/// Names one dispatch of one request.
///
/// A correlation ID is not enough: a rate-limited request is dispatched again
/// under the same one.
type DispatchId = u64;

/// Internal message reporting that a dispatch's task has nothing left to send.
#[acton_message]
struct DispatchEnded(DispatchId);

/// Asks a provider to say when it has no request queued or with its server.
///
/// By then every request it took has reported its usage and said how it
/// ended, because a dispatch does both before it ends.
#[acton_message]
pub(crate) struct WhenIdle;

/// The provider has no request queued or with its server.
#[acton_message]
pub(crate) struct ProviderIdle;

impl Request for WhenIdle {
    type Response = ProviderIdle;
}

/// Tells a provider to send nothing more, because the runtime is stopping.
///
/// What still waits its turn is dropped and settled as never sent, and a
/// request that arrives from here on is refused. Requests with the server go
/// on. Sent before the books close, so that a ledger gets back what it set
/// aside for a request that will not be sent.
#[acton_message]
pub(crate) struct SendNothingMore;

/// The provider's queue is empty and stays so, and no request that is over
/// has a word left to say to it.
#[acton_message]
pub(crate) struct QueueClosed;

impl Request for SendNothingMore {
    type Response = QueueClosed;
}

/// Internal message carrying what a [`DescribeModel`] question found, from
/// the task that asked the server back to the provider.
///
/// The provider keeps the windows, since it is the one that names them on
/// every request, and then answers whoever asked.
#[acton_message]
struct WindowSettled {
    /// The window to name on each request to the model, when its server
    /// takes one that way.
    window: Option<usize>,
    /// The same for the fallback model.
    fallback_window: Option<usize>,
    /// The answer for whoever asked.
    description: ModelDescription,
    /// Where the answer goes.
    reply_to: OutboundEnvelope,
}

/// Internal message carrying what an [`AskThinking`] question found, from
/// the task that asked the server back to the provider, which keeps it.
#[acton_message]
struct ThinkingFound {
    answer: ThinkingLearned,
    /// Where the answer goes.
    reply_to: OutboundEnvelope,
}

/// A request currently on the wire.
#[derive(Debug)]
struct InFlight {
    correlation_id: CorrelationId,
    /// Ends the request's network wait. Taken when the request is cancelled.
    ///
    /// Only the provider holds this. Dropping the actor drops it, which wakes
    /// the request too, even on a forced stop.
    cancel: Option<oneshot::Sender<()>>,
    /// Whether it has said how it ended. What follows is only the end of its
    /// task.
    over: bool,
}

impl InFlight {
    /// Whether the request ends by itself from here on, soon.
    fn is_ending(&self) -> bool {
        self.over || self.cancel.is_none()
    }
}

/// Internal message reporting the outcome of a dispatched request.
///
/// Sent by the request-processing helpers back to the provider so that success
/// and failure counts reflect what actually happened at the API, rather than
/// only what the handler managed to dispatch.
#[acton_message]
struct RequestOutcome {
    dispatch: DispatchId,
    ended: Ended,
}

/// How a request ended, for the provider's health.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ended {
    Served,
    /// It failed in a way that a provider which is down would cause.
    Failed,
    /// It was refused, so nothing is known: a proxy in front of a dead server
    /// can refuse a request too.
    Refused,
    /// Whoever asked went away.
    Cancelled,
}

/// Pending request in the queue.
#[derive(Debug, Clone)]
struct PendingRequest {
    /// The LLM request
    request: LLMRequest,
    /// Number of retry attempts already made for this request
    attempts: u32,
    /// When the request was queued, used to report queue wait time on drain
    queued_at: Instant,
}

/// Rate limiter state.
#[derive(Debug, Clone, Default)]
struct RateLimiterState {
    /// Requests made in the current window
    requests_in_window: u32,
    /// Tokens used in the current window
    tokens_in_window: u32,
    /// Start of the current window
    window_start: Option<Instant>,
    /// If rate limited, when we can retry
    rate_limited_until: Option<Instant>,
    /// Whether the requests of the window are counted by a pacer, for all
    /// models of the provider. Only what the API reports holds here then.
    shared: bool,
}

impl RateLimiterState {
    /// Returns the instant at which the next request may be made, or `None`
    /// if a request may be made right now.
    ///
    /// This is the single source of truth for rate-limit scheduling. Callers
    /// ask it both "may I go now?" (`is_none()`) and "when may I go?", so the
    /// two answers cannot drift apart.
    ///
    /// The two ways to be blocked are handled in order of precedence:
    ///
    /// 1. An explicit rate limit reported by the API (`rate_limited_until`).
    /// 2. The local per-minute request budget being spent for the current window.
    fn next_available_at(&self, config: &ProviderConfig, now: Instant) -> Option<Instant> {
        if let Some(until) = self.rate_limited_until {
            if now < until {
                return Some(until);
            }
        }

        let budget = config.rate_limit.requests_per_minute;
        if self.shared || budget == 0 || self.requests_in_window < budget {
            return None;
        }

        let Some(start) = self.window_start else {
            return None; // No window started yet
        };

        let window_ends_at = start + RATE_LIMIT_WINDOW;

        if now >= window_ends_at {
            return None; // Window expired, counters will be reset on next record
        }

        Some(window_ends_at)
    }

    /// Records a request being made.
    fn record_request(&mut self, estimated_tokens: u32, now: Instant) {
        // Reset window if expired
        if let Some(start) = self.window_start {
            if now.saturating_duration_since(start) >= RATE_LIMIT_WINDOW {
                self.requests_in_window = 0;
                self.tokens_in_window = 0;
                self.window_start = Some(now);
            }
        } else {
            self.window_start = Some(now);
        }

        self.requests_in_window = self.requests_in_window.saturating_add(1);
        self.tokens_in_window = self.tokens_in_window.saturating_add(estimated_tokens);
    }

    /// Records a rate limit reported by the provider API.
    fn record_rate_limit(&mut self, retry_after: Duration, now: Instant) {
        self.rate_limited_until = Some(now + retry_after);
    }

    /// Drops an explicit rate limit whose deadline has passed.
    ///
    /// Called before draining the queue so that a stale deadline does not keep
    /// re-arming the drain timer after the provider is free again.
    fn clear_expired_rate_limit(&mut self, now: Instant) {
        if let Some(until) = self.rate_limited_until {
            if now >= until {
                self.rate_limited_until = None;
            }
        }
    }
}

/// Returns whether another request fits in the queue.
///
/// `max_queue_size == 0` means unlimited, as documented on
/// [`RateLimitConfig::max_queue_size`](crate::llm::RateLimitConfig).
const fn queue_has_room(queue_len: usize, max_queue_size: usize) -> bool {
    max_queue_size == 0 || queue_len < max_queue_size
}

/// The LLM Provider actor state.
///
/// Manages API calls to language models with rate limiting and retries.
#[acton_actor]
pub struct LLMProvider {
    /// The configured name this provider answers to, used to key usage
    /// reports. Empty until [`InitLLMProvider`] lands.
    pub name: String,
    /// The configuration's entry it is reached through; see
    /// [`InitLLMProvider::service`].
    service: String,
    /// Configuration
    pub config: Option<ProviderConfig>,
    /// The LLM client (trait object for provider abstraction)
    client: Option<Arc<dyn LLMClient>>,
    /// Whether the application supplied the client. The provider then
    /// enforces the configured timeout itself, which the built-in clients
    /// do in their HTTP layer.
    client_supplied: bool,
    /// A second client bound to `config.fallback_model`, built at init.
    ///
    /// The model is fixed when a client is constructed, so degrading to a
    /// cheaper model means having a second client rather than threading a
    /// per-request model override through the whole `LLMClient` trait and
    /// both of its implementations. `None` unless `fallback_model` is set.
    fallback_client: Option<Arc<dyn LLMClient>>,
    /// The context window named on each request to the model, for a server
    /// that takes the window on each request. Settled once, by
    /// [`DescribeModel`], and the same for a turn, a summary and a delegated
    /// task alike: a server asked for another size loads the model again.
    request_window: Option<usize>,
    /// The sizes `request_window` had before. A turn that began with one
    /// goes on naming it.
    earlier_windows: BTreeSet<usize>,
    /// The same for the fallback model, which is loaded on its own.
    fallback_request_window: Option<usize>,
    /// Whether the runtime fixed the window with [`HoldWindow`], after
    /// which a settlement that arrives late changes nothing.
    window_held: bool,
    /// The reasoning levels the server said the model takes, named on every
    /// request so that the client can refuse one it lacks.
    request_efforts: Option<Vec<ReasoningEffort>>,
    /// The same for the fallback model.
    fallback_request_efforts: Option<Vec<ReasoningEffort>>,
    /// What the server showed its model to do with no effort named.
    thinking: Option<ThinkingDefault>,
    /// This provider's circuit breaker.
    ///
    /// State per actor, never a shared registry behind a lock: the actor that
    /// observes the failures is the one that owns the consequence.
    breaker: BreakerState,
    /// Who counts the failures in its place, when several runtimes do that
    /// together. `breaker` then stays as it began.
    outages: Option<Outages>,
    /// Request queue
    queue: VecDeque<PendingRequest>,
    /// Rate limiter state
    rate_limiter: RateLimiterState,
    /// What the limits and the breaker are measured by.
    clock: WaitClock,
    /// Who gives the permits to send, when the limit is shared.
    pacer: Option<ActorHandle>,
    /// The requests that wait for a permit. They are not in `queue`, which
    /// holds those that wait for the end of a limit the API reported.
    asking: HashMap<PermitId, PendingRequest>,
    /// The requests on the wire.
    in_flight: HashMap<DispatchId, InFlight>,
    /// Everyone waiting to hear that nothing is queued or in flight. Each
    /// is told once.
    waiting_for_idle: Vec<OutboundEnvelope>,
    /// Everyone who told the provider to send nothing more and has not been
    /// answered.
    closing_queue: Vec<OutboundEnvelope>,
    /// The number the next dispatch takes.
    next_dispatch: DispatchId,
    /// Whether the provider was told to send nothing more
    shutting_down: bool,
    /// The queue-drain timer currently armed, if any.
    ///
    /// Guarantees at most one outstanding timer no matter how many requests
    /// pile up while the provider is rate limited. The schedule ends with the
    /// actor, so it never outlives the provider.
    drain_timer: Option<ScheduledSend>,
    /// Metrics
    metrics: ProviderMetrics,
}

/// Metrics for the LLM Provider.
#[derive(Debug, Clone, Default)]
pub struct ProviderMetrics {
    /// Total requests dispatched to the provider API
    pub requests_total: u64,
    /// Requests that completed successfully
    pub requests_success: u64,
    /// Requests that failed
    pub requests_failed: u64,
    /// Requests that were refused by the provider with a rate limit
    pub rate_limits_hit: u64,
    /// Running total of estimated input tokens.
    ///
    /// This is the same rough estimate the rate limiter budgets against
    /// (roughly four characters per token), not a figure reported by the
    /// provider API.
    pub tokens_estimated: u64,
}

impl LLMProvider {
    /// Spawns the LLM Provider actor with the given configuration.
    ///
    /// # Arguments
    ///
    /// * `runtime` - The ActorRuntime
    /// * `name` - The name this provider is registered under. Usage reports
    ///   are keyed by it, so pass the configured provider name (the
    ///   `[providers.NAME]` key), not the vendor.
    /// * `config` - Provider configuration
    ///
    /// # Returns
    ///
    /// The ActorHandle for the started provider.
    pub async fn spawn(
        runtime: &mut ActorRuntime,
        name: impl Into<String>,
        config: ProviderConfig,
    ) -> ActorHandle {
        Self::spawn_as(runtime, InitLLMProvider::new(name, config)).await
    }

    /// Spawns the LLM Provider actor around a client the application
    /// supplies.
    ///
    /// Everything the provider does around a request applies to this client
    /// exactly as it does to the built-in ones: the rate limit and its queue,
    /// retries of an error that carries a retry-after, the circuit breaker,
    /// failover, cancellation, usage reports and telemetry. `config` supplies
    /// those settings and the model name they are reported under; start from
    /// [`ProviderConfig::custom`].
    ///
    /// The provider calls the client from a task it tracks, never from inside
    /// a message handler, and drops the client's future when a request is
    /// cancelled or the provider stops. A client must therefore be safe to
    /// drop at any `.await`.
    ///
    /// `config.fallback_model` is ignored here, with an error in the log: a
    /// second client for another model is something only the application can
    /// build. [`ActonAIBuilder::provider_client`](crate::facade::ActonAIBuilder::provider_client)
    /// refuses that combination at launch.
    pub async fn spawn_with_client(
        runtime: &mut ActorRuntime,
        name: impl Into<String>,
        config: ProviderConfig,
        client: Arc<dyn LLMClient>,
    ) -> ActorHandle {
        let init = InitLLMProvider::new(name, config).with_client(client);
        Self::spawn_as(runtime, init).await
    }

    /// Spawns the LLM Provider actor and starts it with `init`.
    pub(crate) async fn spawn_as(runtime: &mut ActorRuntime, init: InitLLMProvider) -> ActorHandle {
        let mut builder = runtime.new_actor_with_name::<LLMProvider>("llm_provider".to_string());

        // Set up lifecycle hooks
        builder
            .before_start(|_actor| {
                tracing::debug!("LLM Provider initializing");
                Reply::ready()
            })
            .after_start(|actor| {
                if let Some(config) = &actor.model.config {
                    tracing::info!(
                        model = %config.model,
                        "LLM Provider ready to accept requests"
                    );
                }
                Reply::ready()
            })
            .before_stop(|actor| {
                tracing::info!(
                    requests_total = actor.model.metrics.requests_total,
                    requests_success = actor.model.metrics.requests_success,
                    requests_failed = actor.model.metrics.requests_failed,
                    "LLM Provider shutting down"
                );
                let gone = ModelGone(actor.model.name.clone());
                let pacer = actor.model.pacer.clone();
                Reply::pending(async move {
                    if let Some(pacer) = pacer {
                        // Both can stop with the runtime, in any order.
                        tell::while_running(&pacer, gone).await;
                    }
                })
            });

        // Configure message handlers
        configure_handlers(&mut builder);

        let handle = builder.start().await;

        // Initialize with config
        handle.send(init).await;

        handle
    }
}

/// Tells everyone who asked that the provider is idle, once it is: nothing
/// queued and nothing with its server.
fn answer_when_idle(
    actor: &mut ManagedActor<Started, LLMProvider>,
) -> futures::future::BoxFuture<'static, ()> {
    let waiting = !(actor.model.queue.is_empty() && actor.model.asking.is_empty());
    if waiting || !actor.model.in_flight.is_empty() {
        return Reply::ready();
    }
    let waiting = std::mem::take(&mut actor.model.waiting_for_idle);
    Reply::pending(async move {
        for waiter in waiting {
            waiter.send(ProviderIdle).await;
        }
    })
}

/// Answers everyone who told the provider to send nothing more, once no
/// request is about to end.
///
/// A request's task says that it has ended after its caller has the answer. A
/// caller that then stops the runtime at once could close this mailbox before
/// that word arrived.
fn answer_when_closed(
    actor: &mut ManagedActor<Started, LLMProvider>,
) -> futures::future::BoxFuture<'static, ()> {
    if actor.model.in_flight.values().any(InFlight::is_ending) {
        return Reply::ready();
    }
    let waiting = std::mem::take(&mut actor.model.closing_queue);
    Reply::pending(async move {
        for waiter in waiting {
            waiter.send(QueueClosed).await;
        }
    })
}

impl LLMProvider {
    /// How this provider's breaker stands, whoever counts for it.
    fn breaker(&self) -> BreakerState {
        match &self.outages {
            Some(outages) => outages.of(&self.name),
            None => self.breaker,
        }
    }

    /// Has requests name `window` from here on.
    fn take_window(&mut self, window: Option<usize>) {
        let before = std::mem::replace(&mut self.request_window, window);
        self.earlier_windows.extend(before);
    }

    /// The window to name on `request`: the one its turn began with, where
    /// that is one the server gave this provider, and the current one
    /// otherwise. A provider that names none goes on naming none.
    fn window_named(&self, request: &LLMRequest) -> Option<usize> {
        let own = self.request_window?;
        let began_with = request
            .context_window
            .filter(|tokens| self.earlier_windows.contains(tokens));
        Some(began_with.unwrap_or(own))
    }
}

/// Tells the caller of a request that it is not sent, and why.
fn refuse(
    actor: &mut ManagedActor<Started, LLMProvider>,
    correlation_id: CorrelationId,
    error: &LLMError,
) -> BoxFuture<'static, ()> {
    tracing::error!(
        target: super::REQUEST_LOG,
        provider = %actor.model.name,
        correlation_id = %correlation_id,
        error = %error,
        "LLM request failed"
    );

    // Update metrics
    actor.model.metrics.requests_failed += 1;

    let broker = actor.broker().clone();
    let model = actor
        .model
        .config
        .as_ref()
        .map(|config| config.model.clone())
        .unwrap_or_default();
    // An open circuit or a full queue: the caller is told which.
    let told = failure_reason(error, &model);
    let remedy = remedy(error, &actor.model.service, &model);
    let fault = match error.kind {
        acton_llm::LLMErrorKind::CircuitOpen { remaining, .. } => {
            Some(ProviderFault::LeftAlone(remaining))
        }
        _ => None,
    };
    let rate_limit = error.retry_after().map(|retry_after| {
        (
            actor
                .model
                .client
                .as_ref()
                .map(|c| c.provider_name().to_string())
                .unwrap_or_else(|| "unknown".to_string()),
            retry_after,
        )
    });

    Box::pin(async move {
        if let Some((provider_name, retry_after)) = rate_limit {
            broker
                .broadcast(SystemEvent::RateLimitHit {
                    provider: provider_name,
                    retry_after_secs: retry_after.as_secs(),
                })
                .await;
        }

        // Nothing was dispatched, so nothing else will ever close
        // this round — and its caller is blocked on the terminal
        // event. Refusing a request is only fail-fast if the caller
        // finds out fast.
        settle_round(&broker, &correlation_id, RoundOutcome::NotServed).await;
        broker
            .broadcast(LLMStreamEnd {
                correlation_id,
                stop_reason: StopReason::Error,
                usage: Usage::default(),
                model,
                // A refusal is deliberate — an open circuit or a
                // full queue — so an immediate re-dispatch would be
                // refused identically.
                transient_error: None,
                failure_reason: told,
                remedy,
                fault,
                sign_in_required: false,
                user_after_tools_refused: false,
                request_refused: None,
                reasoning_state: None,
                broken_call: None,
            })
            .await;
    })
}

/// Configures message handlers for the LLM Provider actor.
fn configure_handlers(builder: &mut ManagedActor<Idle, LLMProvider>) {
    // Handle initialization
    builder.mutate_on::<InitLLMProvider>(|actor, envelope| {
        let config = envelope.message().config.clone();
        let name = envelope.message().name.clone();
        actor.model.service.clone_from(&envelope.message().service);
        actor.model.pacer.clone_from(&envelope.message().pacer);
        actor.model.clock.clone_from(&envelope.message().clock);
        actor.model.outages.clone_from(&envelope.message().outages);
        actor.model.rate_limiter.shared = actor.model.pacer.is_some();

        let supplied = envelope.message().client.clone();

        // A second client for the degraded model, built here so the rate-limit
        // path can switch to it without doing any construction work while a
        // request is waiting. A supplied client has no second model to
        // switch to: the runtime cannot build another one of it.
        let fallback_client = match (&config.fallback_model, &supplied) {
            (None, _) => None,
            (Some(model), Some(_)) => {
                tracing::error!(
                    fallback_model = %model,
                    "a fallback model cannot be used with a supplied client; rate limits \
                     will queue instead of degrading"
                );
                None
            }
            (Some(model), None) => {
                let degraded = config.clone().with_model(model);
                match build_client(&degraded) {
                    Ok(client) => Some(client),
                    Err(e) => {
                        tracing::error!(
                            error = %e,
                            fallback_model = %model,
                            "Failed to create the fallback-model client; rate limits will \
                             queue instead of degrading"
                        );
                        None
                    }
                }
            }
        };

        let client_supplied = supplied.is_some();
        match supplied.map_or_else(|| build_client(&config), Ok) {
            Ok(client) => {
                actor.model.client_supplied = client_supplied;
                let provider_name = client.provider_name();
                actor.model.client = Some(client);
                actor.model.fallback_client = fallback_client;
                actor.model.name = name;
                actor.model.config = Some(config);
                actor.model.shutting_down = false;
                actor.model.breaker = BreakerState::default();
                tracing::info!(provider = %provider_name, "LLM Provider configured");
            }
            Err(e) => {
                tracing::error!(error = %e, "Failed to create LLM client");
            }
        }

        Reply::ready()
    });

    // Handle LLM requests with fallible handler pattern
    builder
        .try_mutate_on::<LLMRequest, (), LLMError>(|actor, envelope| {
            let request = envelope.message().clone();
            let correlation_id = request.correlation_id.clone();

            if actor.model.shutting_down {
                tracing::warn!(
                    target: super::REQUEST_LOG,
                    correlation_id = %correlation_id,
                    "Rejecting request - provider is shutting down"
                );
                return Reply::try_err(LLMError::shutting_down());
            }

            let Some(config) = actor.model.config.clone() else {
                return Reply::try_err(LLMError::invalid_config(
                    "provider",
                    "Provider not configured",
                ));
            };

            // An image no provider can be sent is the caller's mistake, not
            // the provider's. Refused here, before the circuit breaker and
            // the rate limiter are consulted, it costs nobody else anything.
            if let Err(error) = acton_llm::validate_images(&request.messages) {
                tracing::warn!(
                    target: super::REQUEST_LOG,
                    correlation_id = %correlation_id,
                    error = %error,
                    "Rejecting request - it carries an image that cannot be sent"
                );
                return Reply::try_err(error);
            }

            let now = actor.model.clock.now();

            // A tripped circuit refuses without touching the wire. This is
            // the whole point of the breaker: five failures in a row means
            // the next request is very unlikely to be the one that works, and
            // sending it anyway costs latency the caller pays for.
            //
            // `consecutive_failures` is reported as the threshold because
            // that is what the circuit tripped at — the open state does not
            // carry a running count, since nothing is counting while it is
            // open.
            if let ProviderHealth::Open { remaining } =
                ProviderHealth::from_state(actor.model.breaker(), now)
            {
                tracing::warn!(
                    target: super::REQUEST_LOG,
                    correlation_id = %correlation_id,
                    provider = %actor.model.name,
                    remaining_secs = remaining.as_secs_f64(),
                    "Refusing request - circuit breaker is open"
                );
                return Reply::try_err(LLMError::circuit_open(
                    remaining,
                    config.circuit_breaker.failure_threshold,
                ));
            }

            // Check rate limits
            if let Some(available_at) = actor.model.rate_limiter.next_available_at(&config, now) {
                // Degrading to a cheaper model is tried before queueing:
                // waiting out a rate limit costs the caller the whole window,
                // and a configured fallback model is an explicit statement
                // that a lesser answer now beats a better one later.
                if let Some(retry_after) = degradation_window(
                    actor.model.rate_limiter.rate_limited_until,
                    actor.model.fallback_client.as_ref(),
                    now,
                ) {
                    let sampling = merge_sampling(&config.sampling, request.sampling.as_ref());
                    let estimated = estimate_tokens(&request);

                    actor.model.rate_limiter.record_request(estimated, now);
                    actor.model.metrics.requests_total += 1;
                    actor.model.metrics.tokens_estimated += u64::from(estimated);

                    dispatch_request(actor, request, sampling, 0, Some(retry_after));

                    return match actor.model.pacer.clone() {
                        Some(pacer) => Reply::try_pending(async move {
                            pacer.send(SentAnyway(PermitId::new())).await;
                            Ok(())
                        }),
                        None => Reply::try_ok(()),
                    };
                }

                if !config.rate_limit.queue_when_limited {
                    return Reply::try_err(LLMError::rate_limited(
                        available_at.saturating_duration_since(now),
                    ));
                }

                if !queue_has_room(actor.model.queue.len(), config.rate_limit.max_queue_size) {
                    tracing::warn!(
                        target: super::REQUEST_LOG,
                        correlation_id = %correlation_id,
                        queue_size = actor.model.queue.len(),
                        "Request queue full, rejecting request"
                    );
                    return Reply::try_err(queue_full());
                }

                actor.model.queue.push_back(PendingRequest {
                    request,
                    attempts: 0,
                    queued_at: now,
                });

                tracing::debug!(
                    correlation_id = %correlation_id,
                    queue_size = actor.model.queue.len(),
                    "Request queued due to rate limit"
                );

                // Without this the request would sit in the queue forever:
                // nothing else ever sends `ProcessQueue`.
                arm_drain_timer(actor, available_at);

                return Reply::try_ok(());
            }

            let pending = PendingRequest {
                request,
                attempts: 0,
                queued_at: now,
            };
            if actor.model.pacer.is_some() {
                let limit = &config.rate_limit;
                let wait = match (limit.queue_when_limited, limit.max_queue_size) {
                    (false, _) => Wait::Never,
                    (true, 0) => Wait::Always,
                    (true, room) => Wait::Behind(room),
                };
                let asked = ask_permit(actor, pending, wait);
                return Reply::try_pending(async move {
                    asked.await;
                    Ok(())
                });
            }
            send_now(actor, &config, pending);

            Reply::try_ok(())
        })
        .on_error::<LLMRequest, LLMError>(|actor, envelope, error| {
            refuse(actor, envelope.message().correlation_id.clone(), error)
        });

    // Stop working on a request nobody is waiting for any more
    builder.mutate_on::<CancelRequest>(|actor, envelope| {
        let correlation_id = &envelope.message().correlation_id;

        for request in actor.model.in_flight.values_mut() {
            if request.correlation_id == *correlation_id {
                // The dispatch task closes the round once it has let go of
                // the connection.
                if let Some(cancel) = request.cancel.take() {
                    let _ = cancel.send(());
                }
            }
        }

        let queued = actor.model.queue.len();
        actor
            .model
            .queue
            .retain(|pending| pending.request.correlation_id != *correlation_id);
        let unneeded: Vec<PermitId> = actor
            .model
            .asking
            .iter()
            .filter(|(_, pending)| pending.request.correlation_id == *correlation_id)
            .map(|(permit, _)| permit.clone())
            .collect();
        for permit in &unneeded {
            actor.model.asking.remove(permit);
        }
        if actor.model.queue.len() == queued && unneeded.is_empty() {
            return Reply::ready();
        }
        let pacer = actor.model.pacer.clone();
        // The queue may have just emptied with nothing in flight.
        let idle = answer_when_idle(actor);

        // It was never sent, so no dispatch task exists to close its round.
        tracing::debug!(correlation_id = %correlation_id, "Dropped a queued request: cancelled");
        let broker = actor.broker().clone();
        let end = failed_round(correlation_id.clone(), configured_model(actor));
        Reply::pending(async move {
            settle_round(&broker, &end.correlation_id, RoundOutcome::NotServed).await;
            broker.broadcast(end).await;
            if let Some(pacer) = pacer {
                for permit in unneeded {
                    pacer.send(PermitBack(permit)).await;
                }
            }
            idle.await;
        })
    });

    builder.mutate_on::<DispatchEnded>(|actor, envelope| {
        actor.model.in_flight.remove(&envelope.message().0);
        let (closed, idle) = (answer_when_closed(actor), answer_when_idle(actor));
        Reply::pending(async move {
            closed.await;
            idle.await;
        })
    });

    builder.mutate_on::<WhenIdle>(|actor, envelope| {
        actor.model.waiting_for_idle.push(envelope.reply_envelope());
        answer_when_idle(actor)
    });

    builder.mutate_on::<SendNothingMore>(|actor, envelope| {
        actor.model.shutting_down = true;
        let mut never_sent = std::mem::take(&mut actor.model.queue);
        // A permit that comes for one of these is handed back.
        never_sent.extend(actor.model.asking.drain().map(|(_, waiting)| waiting));
        let model = configured_model(actor);
        actor.model.closing_queue.push(envelope.reply_envelope());
        let (closed, idle) = (answer_when_closed(actor), answer_when_idle(actor));
        let broker = actor.broker().clone();
        Reply::pending(async move {
            for waiting in never_sent {
                let end = failed_round(waiting.request.correlation_id, model.clone());
                settle_round(&broker, &end.correlation_id, RoundOutcome::NotServed).await;
                broker.broadcast(end).await;
            }
            closed.await;
            idle.await;
        })
    });

    // Handle queue processing
    builder.mutate_on::<ProcessQueue>(|actor, _envelope| {
        // The timer that delivered this message has fired; a later queue
        // insertion is free to arm a new one.
        actor.model.drain_timer = None;
        let now = actor.model.clock.now();
        actor.model.rate_limiter.clear_expired_rate_limit(now);

        drain_queue(actor)
    });

    builder.mutate_on::<PermitSaid>(|actor, envelope| heard(actor, envelope.message()));

    // Nobody answers those that ask, so it counts its own requests again. A
    // limit that is not shared is better than a request that never ends.
    builder.mutate_on::<PacerGone>(|actor, _| {
        if actor.model.pacer.take().is_none() {
            return Reply::ready();
        }
        tracing::error!(
            provider = %actor.model.name,
            "nobody counts the requests of this provider's models together any more; \
             each model now keeps the rate limit on its own"
        );
        actor.model.rate_limiter.shared = false;
        let mut waiting: Vec<_> = actor.model.asking.drain().map(|(_, one)| one).collect();
        waiting.sort_by_key(|one| one.queued_at);
        actor.model.queue.extend(waiting);
        drain_queue(actor)
    });

    builder.mutate_on::<ShareLimit>(|actor, envelope| {
        let pacer = envelope.message().0.clone();
        let limiter = &mut actor.model.rate_limiter;
        limiter.shared = true;
        let sent = limiter.window_start.map(|since| SentBefore {
            requests: limiter.requests_in_window,
            since,
        });
        actor.model.pacer = Some(pacer.clone());
        // Those that wait for the limit it had alone ask with the others.
        let asked = drain_queue(actor);
        let reply = envelope.reply_envelope();
        Reply::pending(async move {
            if let Some(sent) = sent {
                pacer.send(sent).await;
            }
            asked.await;
            reply.send(LimitShared).await;
        })
    });

    builder.mutate_on::<JoinOutages>(|actor, envelope| {
        let outages = envelope.message().0.clone();
        let stood = std::mem::take(&mut actor.model.breaker);
        let name = actor.model.name.clone();
        actor.model.outages = Some(outages.clone());
        let reply = envelope.reply_envelope();
        // Awaited here, so that the next request goes by it.
        Reply::pending(async move {
            outages.take_over(name, stood).await;
            reply.send(OutagesJoined).await;
        })
    });

    // Handle a rate limit reported by the provider API
    builder.mutate_on::<RateLimitReported>(|actor, envelope| {
        let msg = envelope.message();
        let request = msg.request.clone();
        let attempts = msg.attempts;

        actor.model.metrics.rate_limits_hit += 1;
        let now = actor.model.clock.now();
        actor
            .model
            .rate_limiter
            .record_rate_limit(msg.retry_after, now);

        // The caller may have given up while the refusal was on its way here.
        let cancelled = actor
            .model
            .in_flight
            .get(&msg.dispatch)
            .is_some_and(|request| request.cancel.is_none());

        let mut asked: BoxFuture<'static, ()> = Reply::ready();
        let drop_reason = match actor.model.config.clone() {
            _ if cancelled => Some("cancelled"),
            _ if actor.model.shutting_down => Some("the runtime is stopping"),
            None => Some("provider not configured"),
            Some(config) if attempts >= config.retry.max_retries => Some("max retries exceeded"),
            Some(config) => {
                // Degrading beats queueing for the same reason as on the
                // inbound path: the caller asked for an answer, and a
                // configured fallback model says a cheaper one now is worth
                // more than the good one after the window clears.
                if let Some(retry_after) = degradation_window(
                    actor.model.rate_limiter.rate_limited_until,
                    actor.model.fallback_client.as_ref(),
                    now,
                ) {
                    let sampling = merge_sampling(&config.sampling, request.sampling.as_ref());

                    actor.model.metrics.requests_total += 1;
                    dispatch_request(
                        actor,
                        request.clone(),
                        sampling,
                        attempts + 1,
                        Some(retry_after),
                    );

                    None
                } else if !queue_has_room(actor.model.queue.len(), config.rate_limit.max_queue_size)
                {
                    Some("request queue full")
                } else {
                    // Ahead of newer work: this request was accepted first.
                    actor.model.queue.push_front(PendingRequest {
                        request: request.clone(),
                        attempts: attempts + 1,
                        queued_at: now,
                    });

                    match actor.model.rate_limiter.next_available_at(&config, now) {
                        Some(available_at) => arm_drain_timer(actor, available_at),
                        None => asked = drain_queue(actor),
                    }

                    None
                }
            }
        };

        let Some(reason) = drop_reason else {
            return asked;
        };

        tracing::warn!(
            target: super::REQUEST_LOG,
            correlation_id = %request.correlation_id,
            attempts,
            queue_size = actor.model.queue.len(),
            reason,
            "Dropping rate-limited request"
        );

        // The dropped request's caller is still waiting on its stream. The
        // dispatch path suppressed the terminal event because a retry was
        // expected, so this handler owns closing the round; without it the
        // caller waits forever.
        //
        // The end is not marked transient: the provider already retried this
        // request to its configured limit before dropping it, and another loop
        // of retries on top would just extend the same rate limit.
        let broker = actor.broker().clone();
        let model = configured_model(actor);
        let limited = LLMError::rate_limited(Duration::ZERO);
        let end = LLMStreamEnd {
            failure_reason: failure_reason(&limited, &model),
            remedy: remedy(&limited, &actor.model.service, &model),
            fault: None,
            ..failed_round(request.correlation_id, model)
        };
        Reply::pending(async move {
            // Every attempt was answered with a rate limit.
            settle_round(&broker, &end.correlation_id, RoundOutcome::NotServed).await;
            broker.broadcast(end).await;
        })
    });

    // Handle request outcome reports from the processing helpers
    builder.mutate_on::<RequestOutcome>(|actor, envelope| {
        let RequestOutcome { dispatch, ended } = *envelope.message();
        if let Some(request) = actor.model.in_flight.get_mut(&dispatch) {
            request.over = true;
        }
        match ended {
            Ended::Served => actor.model.metrics.requests_success += 1,
            Ended::Failed | Ended::Refused => actor.model.metrics.requests_failed += 1,
            Ended::Cancelled => {}
        }
        // The count stays as it is, and a circuit that lets a request out to
        // see how the provider is goes on letting them out.
        if matches!(ended, Ended::Refused | Ended::Cancelled) {
            return Reply::ready();
        }
        let succeeded = ended == Ended::Served;

        let config = actor
            .model
            .config
            .as_ref()
            .map(|config| config.circuit_breaker)
            .unwrap_or_default();

        if let Some(outages) = &actor.model.outages {
            let name = actor.model.name.clone();
            return Reply::pending(outages.ended(actor.handle(), name, succeeded, config));
        }

        // One `now` for the transition and both phase readings. Three separate
        // clock reads would let a short cooldown expire *between* them, and
        // the edge would be computed against a state nobody was ever in.
        let now = actor.model.clock.now();
        let before = actor.model.breaker;
        let after = next_state(before, &config, succeeded, now);
        actor.model.breaker = after;

        let Some(event) = turned(&actor.model.name, &config, before, after, now) else {
            return Reply::ready();
        };

        let broker = actor.broker().clone();
        Reply::pending(async move {
            broker.broadcast(event).await;
        })
    });

    // Answer health queries from the prompt loop's failover walk.
    //
    // `act_on`, not `mutate_on`: reading the breaker changes nothing, and
    // several candidates can be asked at once. Mailboxes are FIFO, so an
    // answer here also proves every outcome reported before the ask has
    // already been folded in.
    builder.act_on::<CheckHealth>(|actor, envelope| {
        if let Some(outages) = &actor.model.outages {
            // Asked there, behind what this one has told it.
            let (name, to) = (actor.model.name.clone(), envelope.reply_envelope());
            return Reply::pending(outages.tell_health(actor.handle(), name, to));
        }
        let health = ProviderHealth::from_state(actor.model.breaker, actor.model.clock.now());
        let reply_to = envelope.reply_envelope();
        Reply::pending(async move {
            reply_to.send(health).await;
        })
    });

    // Settle what the model can take.
    //
    // The question itself runs on the tracker: a server slow to answer, or
    // one loading a model in order to answer, must not hold up the requests
    // queued behind this message. What it finds comes back as a message, so
    // the windows are written here, by the actor that owns them.
    builder.act_on_sync::<DescribeModel>(|actor, envelope| {
        let client = actor.model.client.clone();
        let fallback_client = actor.model.fallback_client.clone();
        let wanted = envelope.message().wanted;
        let reply_to = envelope.reply_envelope();
        let provider = actor.handle().clone();
        actor.handle().tracker().spawn(async move {
            let (settled, fallback_settled) = futures::join!(
                settled_by(client, wanted),
                settled_by(fallback_client, wanted)
            );
            let (window, fallback_window, description) =
                window_settled(settled, fallback_settled, wanted);
            provider
                .send(WindowSettled {
                    window,
                    fallback_window,
                    description,
                    reply_to,
                })
                .await;
        });
    });

    // What its model does unasked. On the tracker as well, for it takes
    // several requests, and nobody waits for it.
    builder.mutate_on::<AskThinking>(|actor, envelope| {
        let name = envelope.message().name.clone();
        let reply_to = envelope.reply_envelope();
        let known = actor.model.thinking.clone();
        let client = actor.model.client.clone();
        if let (None, Some(client)) = (&known, client) {
            let provider = actor.handle().clone();
            actor.handle().tracker().spawn(async move {
                let asked = std::panic::AssertUnwindSafe(client.model_thinking());
                // A client that panics while asking is one that does not say.
                let thinking = asked.catch_unwind().await.unwrap_or_default();
                let answer = ThinkingLearned { name, thinking };
                provider.send(ThinkingFound { answer, reply_to }).await;
            });
            return Reply::ready();
        }
        let answer = ThinkingLearned {
            name,
            thinking: known,
        };
        Reply::pending(async move { reply_to.send(answer).await })
    });

    builder.mutate_on::<ThinkingFound>(|actor, envelope| {
        let ThinkingFound { answer, reply_to } = envelope.message().clone();
        actor.model.thinking = answer.thinking.clone();
        Reply::pending(async move { reply_to.send(answer).await })
    });

    // Which models its service has. On the tracker, as the question about
    // its own model is: requests go on meanwhile.
    builder.act_on_sync::<AskService>(|actor, envelope| {
        let AskService { entry, asked } = envelope.message().clone();
        let reply_to = envelope.reply_envelope();
        let client = actor.model.client.clone();
        let model = configured_model(actor);
        actor.handle().tracker().spawn(async move {
            let answer = match client {
                Some(client) => client.available_models().await,
                None => Err(LLMError::shutting_down()),
            };
            let outcome = answer.map_err(|error| {
                tracing::warn!(
                    target: super::REQUEST_LOG,
                    provider = %entry,
                    %error,
                    "the service gave no list of models"
                );
                let why = failure_reason(&error, &model)
                    .unwrap_or_else(|| "its answer could not be read".to_string());
                Unanswered {
                    why: format!("'{entry}' gave no list of models: {why}."),
                    remedy: remedy(&error, &entry, &model),
                }
            });
            let answered = ServiceAnswered {
                entry,
                asked,
                outcome,
            };
            reply_to.send(answered).await;
        });
    });

    // The configuration names another effort or temperature. A request
    // already with the server keeps what it was sent with.
    builder.mutate_on_sync::<TakeSampling>(|actor, envelope| {
        let taken = envelope.message();
        if let Some(config) = actor.model.config.as_mut() {
            config.sampling.temperature = taken.temperature;
            config.sampling.reasoning_effort = taken.reasoning_effort;
        }
    });

    // The runtime stopped waiting and started with a size of its own. That
    // size is the one in use from here on.
    builder.mutate_on_sync::<HoldWindow>(|actor, envelope| {
        let tokens = envelope.message().tokens;
        actor.model.take_window(Some(tokens));
        actor.model.fallback_request_window = Some(tokens);
        actor.model.window_held = true;
    });

    builder.mutate_on::<WindowSettled>(|actor, envelope| {
        let settled = envelope.message().clone();
        let described = &settled.description;
        if let Some(levels) = &described.reasoning_efforts {
            actor.model.request_efforts = Some(levels.clone());
        }
        if let Some(levels) = &described.fallback_reasoning_efforts {
            actor.model.fallback_request_efforts = Some(levels.clone());
        }
        if actor.model.window_held {
            tracing::warn!(
                provider = %actor.model.name,
                settled = ?settled.window,
                in_use = ?actor.model.request_window,
                "the model's context window was settled after the runtime had started with \
                 another size; the size in use stays, and the next start settles it again",
            );
        } else if settled.description.refusal.is_some() && actor.model.request_window.is_some() {
            // The model cannot have the size that was asked for while the
            // runtime was running. The size in use stays in use: requests
            // go on naming it, and the server loads the model with it again.
            tracing::warn!(
                provider = %actor.model.name,
                in_use = ?actor.model.request_window,
                "the model's context window stays as it was",
            );
        } else {
            actor.model.take_window(settled.window);
            actor.model.fallback_request_window = settled.fallback_window;
        }
        Reply::pending(async move {
            settled.reply_to.send(settled.description).await;
        })
    });
}

/// What a client's server settles for its model's window.
///
/// A client that panics while asking is one that does not say: the size of
/// a window is never worth the runtime that asked for it.
async fn settled_by(
    client: Option<Arc<dyn LLMClient>>,
    wanted: Option<usize>,
) -> Result<Option<WindowSettlement>, LLMError> {
    let Some(client) = client else {
        return Ok(None);
    };
    match std::panic::AssertUnwindSafe(client.settle_window(wanted))
        .catch_unwind()
        .await
    {
        Ok(settled) => settled,
        Err(panic) => {
            tracing::error!(
                provider = client.provider_name(),
                panic = panic_message(&*panic),
                "the client panicked when asked for its model's limits",
            );
            Ok(None)
        }
    }
}

/// Folds what both clients settled into what the provider keeps and what it
/// answers: the window to name on each request to the model, the same for
/// the fallback model, and the description for whoever asked.
///
/// A server that could not be asked settles nothing, and may be there by
/// the first request. A window the user set is then still named on each
/// request, so a server that takes one loads the model with what the
/// runtime trims the history to.
fn window_settled(
    settled: Result<Option<WindowSettlement>, LLMError>,
    fallback_settled: Result<Option<WindowSettlement>, LLMError>,
    wanted: Option<usize>,
) -> (Option<usize>, Option<usize>, ModelDescription) {
    let mut description = ModelDescription::default();
    let mut window_of = |settled: Result<Option<WindowSettlement>, LLMError>| match settled {
        Ok(Some(settlement)) => {
            description.notices.extend(settlement.notices);
            (
                Some(settlement.limits),
                settlement.per_request,
                settlement.reasoning_efforts,
                settlement.thinking,
            )
        }
        Ok(None) => (None, wanted, None, None),
        Err(refusal) => {
            description.refusal.get_or_insert(refusal.to_string());
            (None, None, None, None)
        }
    };
    let (limits, window, efforts, thinking) = window_of(settled);
    let (fallback_limits, fallback_window, fallback_efforts, _) = window_of(fallback_settled);
    description.limits = limits;
    description.fallback_limits = fallback_limits;
    description.reasoning_efforts = efforts;
    description.thinking = thinking;
    description.fallback_reasoning_efforts = fallback_efforts;
    (window, fallback_window, description)
}

/// Drains as many queued requests as the rate limiter currently permits.
///
/// Re-arms the drain timer if requests remain, so a partially drained queue
/// still makes progress.
fn drain_queue(actor: &mut ManagedActor<Started, LLMProvider>) -> BoxFuture<'static, ()> {
    let Some(config) = actor.model.config.clone() else {
        return Reply::ready();
    };
    let now = actor.model.clock.now();
    let mut asked = Vec::new();

    while actor
        .model
        .rate_limiter
        .next_available_at(&config, now)
        .is_none()
    {
        let Some(pending) = actor.model.queue.pop_front() else {
            break; // Queue drained completely; no timer needed.
        };

        if actor.model.pacer.is_some() {
            // It was let in before, so it is not refused now.
            asked.push(ask_permit(actor, pending, Wait::Always));
            continue;
        }

        tracing::debug!(
            correlation_id = %pending.request.correlation_id,
            waited_ms = now.saturating_duration_since(pending.queued_at).as_millis(),
            attempts = pending.attempts,
            "Dispatching queued request"
        );

        send_now(actor, &config, pending);
    }

    // Still rate limited with work outstanding: come back when it clears.
    if !actor.model.queue.is_empty() {
        if let Some(available_at) = actor.model.rate_limiter.next_available_at(&config, now) {
            arm_drain_timer(actor, available_at);
        }
    }

    Reply::pending(async move {
        for ask in asked {
            ask.await;
        }
    })
}

/// Sends a request that nothing holds back, and counts it.
fn send_now(
    actor: &mut ManagedActor<Started, LLMProvider>,
    config: &ProviderConfig,
    pending: PendingRequest,
) {
    let sampling = merge_sampling(&config.sampling, pending.request.sampling.as_ref());
    let estimated = estimate_tokens(&pending.request);

    let now = actor.model.clock.now();
    actor.model.rate_limiter.record_request(estimated, now);
    actor.model.metrics.requests_total += 1;
    actor.model.metrics.tokens_estimated += u64::from(estimated);

    dispatch_request(actor, pending.request, sampling, pending.attempts, None);
}

/// Asks for a permit to send `pending`, which waits here for the answer.
fn ask_permit(
    actor: &mut ManagedActor<Started, LLMProvider>,
    pending: PendingRequest,
    wait: Wait,
) -> BoxFuture<'static, ()> {
    let Some(pacer) = &actor.model.pacer else {
        return Reply::ready();
    };
    let to = actor.handle().create_envelope(Some(pacer.reply_address()));
    let ask = AskPermit {
        permit: PermitId::new(),
        model: actor.model.name.clone(),
        wait,
    };
    actor.model.asking.insert(ask.permit.clone(), pending);
    let me = actor.handle().clone();
    Reply::pending(async move {
        if to.try_send(ask).await.is_err() {
            // By the scheduler, because this actor may have no room for a
            // message while it handles this one.
            me.send_after(PacerGone, Duration::ZERO);
        }
    })
}

/// Takes what became of a permit.
fn heard(
    actor: &mut ManagedActor<Started, LLMProvider>,
    said: &PermitSaid,
) -> BoxFuture<'static, ()> {
    let (permit, refusal) = match said {
        PermitSaid::Go(permit) => (permit, None),
        PermitSaid::NotNow(permit, left) => (permit, Some(LLMError::rate_limited(*left))),
        PermitSaid::Full(permit) => (permit, Some(queue_full())),
    };
    let pending = actor.model.asking.remove(permit);
    if let (Some(pending), Some(error)) = (&pending, &refusal) {
        let refused = refuse(actor, pending.request.correlation_id.clone(), error);
        let idle = answer_when_idle(actor);
        return Reply::pending(async move {
            refused.await;
            idle.await;
        });
    }
    let Some(config) = actor.model.config.clone() else {
        return Reply::ready();
    };
    let now = actor.model.clock.now();
    let limited = actor.model.rate_limiter.next_available_at(&config, now);
    let mut refused: BoxFuture<'static, ()> = Reply::ready();
    match (pending, limited) {
        (Some(pending), None) => {
            send_now(actor, &config, pending);
            return Reply::ready();
        }
        // The API reported a limit while this one waited. What is done about
        // it is what a request that comes now would meet.
        (Some(pending), Some(available_at)) => {
            if let Some(retry_after) = degradation_window(
                actor.model.rate_limiter.rate_limited_until,
                actor.model.fallback_client.as_ref(),
                now,
            ) {
                let sampling = merge_sampling(&config.sampling, pending.request.sampling.as_ref());
                actor.model.metrics.requests_total += 1;
                let attempts = pending.attempts;
                dispatch_request(
                    actor,
                    pending.request,
                    sampling,
                    attempts,
                    Some(retry_after),
                );
                return Reply::ready();
            }
            if config.rate_limit.queue_when_limited || pending.attempts > 0 {
                // With a new permit, when that is over.
                actor.model.queue.push_back(pending);
                arm_drain_timer(actor, available_at);
            } else {
                let left = available_at.saturating_duration_since(now);
                let id = pending.request.correlation_id;
                refused = refuse(actor, id, &LLMError::rate_limited(left));
            }
        }
        // It was cancelled meanwhile.
        (None, _) => {}
    }
    let idle = answer_when_idle(actor);
    let pacer = actor.model.pacer.clone().filter(|_| refusal.is_none());
    let back = PermitBack(permit.clone());
    Reply::pending(async move {
        refused.await;
        if let Some(pacer) = pacer {
            pacer.send(back).await;
        }
        idle.await;
    })
}

/// What a request is refused with when as many wait as may.
fn queue_full() -> LLMError {
    LLMError::api_error(429, "Request queue full", Some("queue_full".to_string()))
}

/// Arms a one-shot scheduled send of `ProcessQueue` once `at` has passed.
///
/// Does nothing if a timer is already armed: `drain_timer` bounds this to one
/// outstanding schedule no matter how many requests queue up meanwhile.
fn arm_drain_timer(actor: &mut ManagedActor<Started, LLMProvider>, at: Instant) {
    if actor.model.drain_timer.is_some() {
        return;
    }
    let me = actor.model.clock.times(actor.handle());
    actor.model.drain_timer = Some(me.send_at(ProcessQueue, at));
}

/// Start independent HTTP work on the provider's task tracker.
///
/// The actor owns admission and receives outcomes as messages. Waiting for
/// the stream in a handler would stall later requests, even in an `act_on`
/// batch. Acton's `stop()` waits for tracked work to finish.
fn dispatch_request(
    actor: &mut ManagedActor<Started, LLMProvider>,
    request: LLMRequest,
    sampling: Option<SamplingParams>,
    attempts: u32,
    degraded_for: Option<Duration>,
) {
    let primary_model = actor
        .model
        .config
        .as_ref()
        .map(|config| config.model.clone())
        .unwrap_or_default();

    // `degraded_for` is only ever `Some` where a fallback client was proved
    // to exist, so falling back to the primary here is belt and braces
    // rather than a routing decision.
    let degraded = match (
        degraded_for,
        actor.model.fallback_client.clone(),
        actor
            .model
            .config
            .as_ref()
            .and_then(|config| config.fallback_model.clone()),
    ) {
        (Some(retry_after), Some(client), Some(model)) => Some((client, model, retry_after)),
        _ => None,
    };
    let sampling = actor
        .model
        .effort_settled(sampling, &request, degraded.is_some());

    let (context_window, reasoning_efforts) = if degraded.is_some() {
        (
            actor.model.fallback_request_window,
            actor.model.fallback_request_efforts.clone(),
        )
    } else {
        (
            actor.model.window_named(&request),
            actor.model.request_efforts.clone(),
        )
    };
    let (client, model, pending_event) = match degraded {
        Some((client, model, retry_after)) => {
            let event = FailoverEvent::ModelDegraded {
                provider: actor.model.name.clone(),
                from_model: primary_model,
                to_model: model.clone(),
                retry_after_secs: retry_after.as_secs(),
            };
            // Another model answers now, so no command leaves this out.
            tracing::warn!(
                target: "acton_ai::llm::failover",
                event = %event,
                "Degrading to the fallback model"
            );
            (client, model, Some(event))
        }
        None => {
            let Some(client) = actor.model.client.clone() else {
                tracing::error!(
                    correlation_id = %request.correlation_id,
                    "Cannot dispatch request: provider has no client"
                );
                return;
            };
            (client, primary_model, None)
        }
    };

    let streaming = actor
        .model
        .config
        .as_ref()
        .is_none_or(|config| config.streaming);

    let allowed = actor.model.config.as_ref();
    let allowed = allowed.map_or(Duration::MAX, |config| config.timeout);
    let deadline = (actor.model.client_supplied && allowed < Duration::MAX)
        .then(|| (tokio::time::Instant::now() + allowed, allowed));

    let dispatch = actor.model.next_dispatch;
    actor.model.next_dispatch += 1;
    let (cancel, mut cancelled) = oneshot::channel();
    actor.model.in_flight.insert(
        dispatch,
        InFlight {
            correlation_id: request.correlation_id.clone(),
            cancel: Some(cancel),
            over: false,
        },
    );

    let ctx = DispatchContext {
        dispatch,
        provider_name: client.provider_name().to_string(),
        configured_name: actor.model.name.clone(),
        service: actor.model.service.clone(),
        model,
        client,
        broker: actor.broker().clone(),
        provider: actor.handle().clone(),
        sampling,
        context_window,
        reasoning_efforts,
        reasoning_field: actor
            .model
            .config
            .as_ref()
            .and_then(|config| config.reasoning_field),
        asks_for_reasoning_field: actor
            .model
            .config
            .as_ref()
            .is_none_or(|config| config.openai_api() != Some(acton_llm::OpenAiApi::Responses)),
        attempts,
        pending_event,
        allowed,
        deadline,
    };

    ctx.provider.tracker().spawn(async move {
        // Published from inside the dispatch task, before the request goes
        // out, so it is on the broker strictly before this round's terminal
        // event — a subscriber that sees the round finish has necessarily
        // already been sent the degradation notice.
        if let Some(event) = ctx.pending_event.clone() {
            ctx.broker.broadcast(event).await;
        }

        ctx.broker
            .broadcast(RequestSent {
                correlation_id: request.correlation_id.clone(),
                model: ctx.model.clone(),
                allowed: ctx.allowed,
            })
            .await;

        if streaming {
            process_streaming_request(&ctx, &request, &mut cancelled).await;
        } else {
            process_non_streaming_request(&ctx, &request, &mut cancelled).await;
        }
        // Last, so a rate-limit report from this dispatch is handled while
        // the provider still knows whether the request was cancelled.
        tell::while_running(&ctx.provider, DispatchEnded(ctx.dispatch)).await;
    });
}

/// How long the API-reported rate limit still has to run, when degrading to
/// the fallback model is possible right now.
///
/// Pure, and deliberately narrow. `None` means dispatch normally:
///
/// - no fallback client was built, so there is nothing to degrade to;
/// - or the provider is not under an API-reported rate limit. A spent *local*
///   per-minute budget is our own bookkeeping, not the API refusing us, and
///   switching models would not make it go away.
fn degradation_window(
    rate_limited_until: Option<Instant>,
    fallback_client: Option<&Arc<dyn LLMClient>>,
    now: Instant,
) -> Option<Duration> {
    fallback_client?;
    let until = rate_limited_until?;
    (until > now).then(|| until.saturating_duration_since(now))
}

impl LLMProvider {
    /// `sampling` with the reasoning effort the model gets.
    ///
    /// The one the provider is configured with is left out for a model that
    /// takes none, and a fallback model gets the nearest it has: launch
    /// said both. One that a request asks for itself goes to the client as
    /// it is, which refuses it by name when the model lacks it.
    fn effort_settled(
        &self,
        mut sampling: Option<SamplingParams>,
        request: &LLMRequest,
        degraded: bool,
    ) -> Option<SamplingParams> {
        // A supplied client decides for itself what it sends.
        let config = self.config.as_ref().filter(|_| !self.client_supplied);
        let (Some(config), Some(asked)) = (config, sampling.as_mut()) else {
            return sampling;
        };
        let Some(effort) = asked.reasoning_effort else {
            return sampling;
        };
        if degraded {
            let model = config.fallback_model.as_deref().unwrap_or_default();
            let named = self.fallback_request_efforts.as_deref();
            if let Some(levels) = config.certain_efforts(model, named) {
                asked.reasoning_effort = acton_llm::fallback_effort(levels, effort);
            }
        } else if request
            .sampling
            .as_ref()
            .is_none_or(|own| own.reasoning_effort.is_none())
        {
            let named = self.request_efforts.as_deref();
            let levels = config.certain_efforts(&config.model, named);
            if levels.is_some_and(acton_llm::takes_no_effort) {
                asked.reasoning_effort = None;
            }
        }
        sampling
    }
}

/// Merges provider-level sampling defaults with per-request overrides.
///
/// Returns `None` when neither side asks for anything, so the client can omit
/// the sampling block entirely.
fn merge_sampling(
    base: &SamplingParams,
    overrides: Option<&SamplingParams>,
) -> Option<SamplingParams> {
    match overrides {
        Some(overrides) => Some(base.merge_with(overrides)),
        None if !base.is_empty() => Some(base.clone()),
        None => None,
    }
}

/// Reports a client error back to the provider actor.
///
/// Records the failure, and when the provider reported a rate limit, tells the
/// limiter about it and asks for the request to be retried so it is not lost.
async fn report_failure(ctx: &DispatchContext, request: &LLMRequest, error: &LLMError) {
    // Before the provider can send it again.
    if error.retry_after().is_some() {
        let correlation_id = request.correlation_id.clone();
        ctx.broker.broadcast(RequestHeld { correlation_id }).await;
    }
    // An unknown model, a refused key and a conversation that is too long are
    // answers the service gave correctly about one request or one account.
    // They are no evidence that the provider is failing, and must not take it
    // away from other conversations.
    let ended = if error.is_the_providers_failure() {
        Ended::Failed
    } else {
        Ended::Refused
    };
    tell::while_running(
        &ctx.provider,
        RequestOutcome {
            dispatch: ctx.dispatch,
            ended,
        },
    )
    .await;

    let Some(retry_after) = error.retry_after() else {
        return;
    };

    ctx.broker
        .broadcast(SystemEvent::RateLimitHit {
            provider: ctx.provider_name.clone(),
            retry_after_secs: retry_after.as_secs(),
        })
        .await;

    tell::while_running(
        &ctx.provider,
        RateLimitReported {
            retry_after,
            request: request.clone(),
            attempts: ctx.attempts,
            dispatch: ctx.dispatch,
        },
    )
    .await;
}

/// Broadcasts what a request that is over cost.
///
/// Published unconditionally: the message is tiny, and with no subscriber a
/// broadcast is a no-op. Whether anything tallies it is decided by the
/// facade's `usage_tracking` toggle, which governs only whether the
/// accountant actor exists — the provider has no opinion and holds no handle
/// to it.
async fn report_usage(ctx: &DispatchContext, request: &LLMRequest, usage: Usage, estimated: bool) {
    let mut report = UsageReport::new(
        ctx.configured_name.clone(),
        ctx.model.clone(),
        request.correlation_id.clone(),
        request.agent_id.clone(),
        usage,
    );
    report.estimated = estimated;
    ctx.broker.broadcast(report).await;
}

/// What a request brought back, as far as an estimate of its cost needs to
/// know.
#[derive(Default)]
struct CameBack<'a> {
    /// The answer's text.
    text: &'a str,
    /// How many bytes of reasoning arrived.
    reasoning_bytes: usize,
    /// The tool calls the model made.
    tool_calls: &'a [crate::messages::ToolCall],
    /// The call whose arguments did not parse.
    broken_call: Option<&'a crate::llm::BrokenToolCall>,
    /// The provider answered with an error, or the request never left.
    refused: bool,
}

impl CameBack<'_> {
    /// The size of everything the model wrote, in bytes.
    fn bytes(&self) -> usize {
        let calls = if self.tool_calls.is_empty() {
            0
        } else {
            serde_json::to_vec(self.tool_calls).map_or(0, |json| json.len())
        };
        let broken = self.broken_call.map_or(0, |call| {
            call.name.len().saturating_add(call.arguments.len())
        });
        self.text
            .len()
            .saturating_add(self.reasoning_bytes)
            .saturating_add(calls)
            .saturating_add(broken)
    }
}

/// What to count for a request that is over: the provider's figures, or an
/// estimate when it sent none.
///
/// Some servers report no usage, most often when streaming, and no server
/// reports any for a request that was cancelled, timed out or lost its
/// connection. Counting such a request as nothing leaves a cap that never
/// fills, which is worse than one that is a little off. The estimate is one
/// token for every three bytes of the request and of what came back, the
/// same rule the budget uses to set a request's worst case aside, and it
/// overstates most text.
///
/// Nothing is estimated for a request the provider refused before it wrote
/// anything, or one that never left: neither used any tokens.
fn usage_or_estimate(
    request: &LLMRequest,
    reported: Usage,
    came_back: &CameBack<'_>,
) -> (Usage, bool) {
    let bytes = came_back.bytes();
    if !reported.is_empty() || (bytes == 0 && came_back.refused) {
        return (reported, false);
    }
    let estimate = Usage {
        input_tokens: crate::prompt::counted_input_estimate(request),
        output_tokens: u64::try_from(bytes.div_ceil(3)).unwrap_or(u64::MAX),
        ..Usage::default()
    };
    (estimate, true)
}

/// Closes the books on a request that ended before any answer arrived.
///
/// When the provider may have received it and worked on it, the request is
/// counted by estimate. One that was refused or never left is not counted.
async fn settle_unanswered(ctx: &DispatchContext, request: &LLMRequest, outcome: RoundOutcome) {
    if outcome == RoundOutcome::Unknown {
        let (counted, estimated) =
            usage_or_estimate(request, Usage::default(), &CameBack::default());
        report_usage(ctx, request, counted, estimated).await;
    }
    settle_round(&ctx.broker, &request.correlation_id, outcome).await;
}

/// Everything a dispatched request needs to report back to the actor system.
///
/// Bundled into one struct so the processing helpers stay within clippy's
/// argument-count limit without losing any of the context they need.
struct DispatchContext {
    /// Which dispatch this is
    dispatch: DispatchId,
    /// The client that performs the API call
    client: Arc<dyn LLMClient>,
    /// Broker used to publish stream events and system events
    broker: ActorHandle,
    /// Handle to the provider actor that dispatched this request
    provider: ActorHandle,
    /// Vendor name of the provider ("anthropic" / "openai"), for logging and
    /// system events.
    provider_name: String,
    /// The runtime-configured name this provider is registered under. Usage
    /// reports are keyed by this, never by the vendor.
    configured_name: String,
    /// The configuration's entry this provider is reached through. What a
    /// person can do about a failure names it.
    service: String,
    /// The model serving **this dispatch**, which is the fallback model when
    /// the provider degraded. Carried on usage reports and on the round's
    /// terminal event, so what gets billed and what gets charted are the same
    /// model that actually answered.
    model: String,
    /// Merged sampling parameters, if any apply
    sampling: Option<SamplingParams>,
    /// The context window to name on the request, for a server that takes
    /// one that way. The window of the model serving this dispatch.
    context_window: Option<usize>,
    /// The reasoning levels its model takes, where its server said.
    reasoning_efforts: Option<Vec<ReasoningEffort>>,
    /// The field this provider is configured to get reasoning back in.
    reasoning_field: Option<ReasoningField>,
    /// Whether `reasoning_field` may be the way out of a refusal. The
    /// Responses API has no use for it.
    asks_for_reasoning_field: bool,
    /// How many attempts this request has already used
    attempts: u32,
    /// An event to publish before the request goes out, if this dispatch is
    /// itself news — currently only model degradation.
    pending_event: Option<FailoverEvent>,
    /// How long this request may take, to the end of its answer.
    allowed: Duration,
    /// When this request must be finished by, and the allowance that was
    /// counted from. Set only for a client the application supplied.
    deadline: Option<(tokio::time::Instant, Duration)>,
}

/// Whether an in-band stream error event names a failure worth re-running.
///
/// These are wire error types (Anthropic's `error` stream event carries
/// them): overload, rate limiting, timeouts, and the provider's own internal
/// errors clear on their own, while anything else — an invalid request, bad
/// credentials, a too-large prompt — will fail identically on every retry
/// and is deliberately left out.
fn in_band_error_is_transient(error_type: &str) -> bool {
    matches!(
        error_type,
        "overloaded_error" | "api_error" | "rate_limit_error" | "timeout_error"
    )
}

/// Why a request stopped before it finished.
enum Halted {
    /// Its caller cancelled it, or the provider actor stopped. Says nothing
    /// about the provider's health.
    Cancelled,
    /// It failed.
    Failed(LLMError),
}

/// Waits on the network until the request is cancelled or the provider stops.
///
/// Interrupts only this wait. The caller still publishes one terminal event
/// and finishes any accounting in progress. Must not be called again once it
/// has returned [`Halted`].
async fn await_http<T>(
    ctx: &DispatchContext,
    cancelled: &mut oneshot::Receiver<()>,
    operation: impl std::future::Future<Output = Result<T, LLMError>>,
) -> Result<T, Halted> {
    // A client is code the provider does not control. If it panics, the
    // task this runs on would end without a terminal event and the caller
    // would wait forever, with the breaker and the failover chain none the
    // wiser. Caught here, a panic is one more way for a request to fail.
    let operation = std::panic::AssertUnwindSafe(operation).catch_unwind();
    // The built-in clients enforce the configured timeout in their HTTP
    // layer. A supplied client has no such layer the provider can see, so
    // the provider holds the deadline for it: one for the whole request,
    // from dispatch to the last piece of the answer.
    let deadline = async {
        match ctx.deadline {
            Some((at, _)) => tokio::time::sleep_until(at).await,
            None => std::future::pending().await,
        }
    };
    tokio::select! {
        // Either way the request was under way. An error here means that the
        // provider dropped its end, so it is gone.
        _ = cancelled => Err(Halted::Cancelled),
        () = deadline => Err(Halted::Failed(LLMError::timeout(
            ctx.deadline.map_or(Duration::ZERO, |(_, allowed)| allowed),
        ))),
        result = operation => match result {
            Ok(result) => result.map_err(Halted::Failed),
            Err(panic) => Err(Halted::Failed(LLMError::client_panicked(
                panic_message(&*panic),
            ))),
        },
    }
}

/// Tells whoever keeps the books what is known about a finished request's
/// cost. Sent before the round's terminal event, so the books are settled
/// before the caller hears the round is over.
async fn settle_round(broker: &ActorHandle, correlation_id: &CorrelationId, outcome: RoundOutcome) {
    broker
        .broadcast(RoundSettled {
            correlation_id: correlation_id.clone(),
            outcome,
        })
        .await;
}

/// What a request that failed before any response says about its cost.
///
/// An error the provider answered with cost nothing, and neither did a
/// connection that could not be made, because then nothing was sent. A
/// timeout or a connection lost after the request went out says nothing
/// either way: the provider may have received it and worked on it. So does
/// a client that panicked, which may have sent the request first.
fn outcome_of_failure(error: &LLMError) -> RoundOutcome {
    if error.never_sent() {
        return RoundOutcome::NotServed;
    }
    match error.kind {
        acton_llm::LLMErrorKind::RateLimited { .. }
        | acton_llm::LLMErrorKind::ApiError { .. }
        | acton_llm::LLMErrorKind::AuthenticationFailed { .. }
        | acton_llm::LLMErrorKind::InvalidRequest { .. }
        | acton_llm::LLMErrorKind::ModelOverloaded { .. }
        | acton_llm::LLMErrorKind::PlanLimitReached { .. }
        | acton_llm::LLMErrorKind::QuotaExhausted { .. }
        | acton_llm::LLMErrorKind::PlanNotEligible { .. }
        | acton_llm::LLMErrorKind::SignInRequired { .. } => RoundOutcome::NotServed,
        _ => RoundOutcome::Unknown,
    }
}

/// What a panic said, when it said it in words.
fn panic_message(panic: &(dyn std::any::Any + Send)) -> &str {
    panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message")
}

/// The terminal event of a round that produced nothing and spent nothing.
///
/// Not marked transient: whoever builds one of these has already decided that
/// sending the request again would not help.
fn failed_round(correlation_id: CorrelationId, model: String) -> LLMStreamEnd {
    LLMStreamEnd {
        correlation_id,
        stop_reason: StopReason::Error,
        usage: Usage::default(),
        model,
        transient_error: None,
        failure_reason: None,
        remedy: None,
        fault: None,
        sign_in_required: false,
        user_after_tools_refused: false,
        request_refused: None,
        reasoning_state: None,
        broken_call: None,
    }
}

/// The call a reply ended in the middle of, and what the provider reported
/// for that reply if it said that the reply was over. `None` for any other
/// failure.
fn broken_reply(error: &LLMError) -> Option<(&crate::llm::BrokenToolCall, Option<Usage>)> {
    match &error.kind {
        acton_llm::LLMErrorKind::BrokenToolCall { call, usage, .. } => Some((call, *usage)),
        _ => None,
    }
}

/// Ends a round whose whole reply arrived and held a call that does not
/// parse. The provider did its work, so the reply counts like any other, and
/// the model can be told what was wrong.
async fn end_broken_reply(
    ctx: &DispatchContext,
    request: &LLMRequest,
    error: &LLMError,
    (call, reported): (&crate::llm::BrokenToolCall, Option<Usage>),
) {
    let usage = reported.unwrap_or_default();
    let outcome = match reported {
        Some(_) => RoundOutcome::Served,
        None => RoundOutcome::Unknown,
    };
    let came_back = CameBack {
        broken_call: Some(call),
        ..CameBack::default()
    };
    let (counted, estimated) = usage_or_estimate(request, usage, &came_back);
    report_usage(ctx, request, counted, estimated).await;
    settle_round(&ctx.broker, &request.correlation_id, outcome).await;
    tell::while_running(
        &ctx.provider,
        RequestOutcome {
            dispatch: ctx.dispatch,
            ended: Ended::Served,
        },
    )
    .await;
    ctx.broker
        .broadcast(LLMStreamEnd {
            usage,
            transient_error: Some(error.to_string()),
            failure_reason: ctx.failure_reason(error),
            broken_call: Some(call.clone()),
            ..failed_round(request.correlation_id.clone(), ctx.model.clone())
        })
        .await;
}

/// What a caller is told about a reply that the provider could not make fit
/// its schema. The reply is discarded and the request sent again, which is
/// what the provider documents.
const SCHEMA_NOT_MET: &str = "the provider could not make its reply fit the schema. The prompt \
     and the schema may ask for different things, or the input may lack a value the schema requires";

/// Whether a round's reasoning is sent back later. A round that failed has
/// no message to keep it on, and one that ends the turn needs it only where
/// the provider wants it for the whole chat.
fn reasoning_is_wanted(state: &acton_llm::ReasoningState, stop_reason: StopReason) -> bool {
    match stop_reason {
        StopReason::ToolUse => true,
        StopReason::Error => false,
        _ => state.kept == acton_llm::ReasoningKept::Chat,
    }
}

/// Logs that the provider refused the reasoning it was sent back, and
/// answered without it.
fn warn_of_refusal(
    ctx: &DispatchContext,
    correlation_id: &CorrelationId,
    state: &acton_llm::ReasoningState,
) {
    if let Some(reason) = state.earlier_refused() {
        tracing::warn!(
            provider = %ctx.configured_name,
            model = %ctx.model,
            correlation_id = %correlation_id,
            reason = %reason,
            "the provider refused the model's earlier reasoning, so the request was sent once \
             more without it"
        );
    }
}

/// Whether the failure is a sign-in that is missing or has ended.
fn needs_sign_in(error: &LLMError) -> bool {
    matches!(error.kind, acton_llm::LLMErrorKind::SignInRequired { .. })
}

/// Whether the model's chat template refused a message from the user that
/// follows tool results.
///
/// Some templates, Mistral's among them, count such a message as a second
/// one from the user in a row. A server that runs the template passes its
/// words on, as a 400 or as a failure of its own.
fn wants_roles_in_turn(error: &LLMError) -> bool {
    use acton_llm::LLMErrorKind as Kind;

    match &error.kind {
        Kind::InvalidRequest { reason: said }
        | Kind::ApiError { message: said, .. }
        | Kind::StreamError { message: said } => names_the_order_of_roles(said),
        _ => false,
    }
}

/// Whether `said` is a template's complaint about the order of the roles.
fn names_the_order_of_roles(said: &str) -> bool {
    let said = said.to_ascii_lowercase();
    said.contains("roles must alternate")
        || said.contains("unexpected role 'user' after role 'tool'")
}

/// Whether the provider refused the request itself, so that the same one
/// without its images may be taken.
///
/// By the status, or by words about images: a llama.cpp server whose model
/// has no projector answers with a 500, and OpenRouter with a 404.
fn request_refusal(error: &LLMError) -> Option<RequestRefused> {
    use acton_llm::LLMErrorKind as Kind;

    match &error.kind {
        Kind::InvalidRequest { reason } => {
            refused_over_images(reason).or(Some(RequestRefused::AsItIs))
        }
        // The account, not the request.
        Kind::ApiError {
            status_code: 401 | 402 | 403 | 429,
            ..
        } => None,
        Kind::ApiError {
            status_code,
            message,
            ..
        } => refused_over_images(message).or_else(|| {
            matches!(status_code, 400 | 413 | 415 | 422).then_some(RequestRefused::AsItIs)
        }),
        Kind::StreamError { message } => refused_over_images(message),
        _ => None,
    }
}

/// What `said` tells about the images of a request. `None` when it does not
/// speak of any.
fn refused_over_images(said: &str) -> Option<RequestRefused> {
    /// How servers say that a model takes no images at all: llama.cpp,
    /// Ollama, vLLM, OpenRouter, OpenAI and DeepSeek. One that is missing
    /// here costs little: then each new image is tried once.
    const TAKES_NONE: [&str; 9] = [
        "image input is not supported",
        "you may need to provide the mmproj",
        "missing data required for image input",
        "is not a multimodal model",
        "support image input",
        "does not support images",
        "does not support vision",
        "image_url is only supported by certain models",
        "unknown variant `image_url`",
    ];
    let said = said.to_ascii_lowercase();
    if TAKES_NONE.iter().any(|words| said.contains(words)) {
        Some(RequestRefused::TakesNoImages)
    } else if said.contains("image") {
        Some(RequestRefused::AsItIs)
    } else {
        None
    }
}

/// What the caller is told when the time for a request ran out in the middle
/// of its answer.
fn not_finished_within(allowed: Duration) -> String {
    format!(
        "the provider did not finish its answer within {} seconds",
        allowed.as_secs().max(1)
    )
}

/// What the caller of a turn is told about a failed request.
///
/// Written here, never copied from the server: an error body can repeat
/// part of the request, and a refused key is often echoed back in it. The
/// server's own words go to the log. They are read here only to tell one
/// kind of refusal from another. `model` is the name this provider is
/// configured with.
///
/// A reason says what went wrong and, where there is one, the setting to
/// look at. `None` is left for a failure of this program itself, which has
/// nothing for the caller to act on.
fn failure_reason(error: &LLMError, model: &str) -> Option<String> {
    use acton_llm::LLMErrorKind as Kind;

    const TOO_LARGE: &str = "the request is larger than the model accepts; shorten the \
        conversation, or set `context_window_tokens` on the provider to the model's real \
        size so that history is cut to fit";

    const REPLY_TOO_LARGE: &str = "the reply the model was asked for is longer than it can \
        give; lower `max_tokens` on the provider";

    match refused_size(error) {
        Size::Request => return Some(TOO_LARGE.to_string()),
        Size::Reply => return Some(REPLY_TOO_LARGE.to_string()),
        Size::Neither => {}
    }

    if request_refusal(error) == Some(RequestRefused::TakesNoImages) {
        return Some(format!(
            "the model '{model}' takes no images, and the conversation holds one"
        ));
    }

    Some(match &error.kind {
        Kind::AuthenticationFailed { .. } => {
            "the API key was refused; check the key this provider is configured with".to_string()
        }
        Kind::ApiError {
            status_code: 413, ..
        } => TOO_LARGE.to_string(),
        Kind::InvalidRequest { .. } => {
            "the provider did not accept the request as valid for this model".to_string()
        }
        Kind::ApiError {
            status_code: 404, ..
        } => format!(
            "the model '{model}' was not found; check the model's name and the provider's address"
        ),
        Kind::ApiError {
            status_code: 403, ..
        } => format!(
            "access to the model '{model}' was refused; the key may not be allowed to use it"
        ),
        Kind::ApiError {
            status_code: 402, ..
        } => "the provider says the account has no credit for this request".to_string(),
        Kind::ApiError {
            status_code: code @ 500..=599,
            ..
        } => format!("the provider failed on its side (HTTP {code}); sending again may work"),
        Kind::ApiError { status_code, .. } => {
            format!("the provider refused the request (HTTP {status_code})")
        }
        Kind::RateLimited { .. } => "the provider's rate limit was reached and waiting did not \
            clear it; the account may be out of quota"
            .to_string(),
        Kind::ConnectionFailed { .. } => "the provider could not be reached; check that it is \
            running and that its address is right"
            .to_string(),
        Kind::Network { .. } => {
            "the connection to the provider failed; check the network".to_string()
        }
        Kind::Timeout { duration } => format!(
            "the provider did not answer within {} seconds",
            duration.as_secs().max(1)
        ),
        Kind::ModelOverloaded { .. } => {
            "the provider says the model is overloaded; sending again in a moment may work"
                .to_string()
        }
        Kind::StreamError { .. } => {
            "the connection was lost while the answer was arriving".to_string()
        }
        Kind::ParseError { .. } => "the provider's reply could not be read; check that its \
            address is an API of the kind this provider is configured as"
            .to_string(),
        Kind::BrokenToolCall { .. } => {
            "the model called a tool with arguments that are not whole or not valid JSON"
                .to_string()
        }
        Kind::PlanLimitReached { .. } => format!(
            "your ChatGPT plan has no usage left for now; see {} for when it resets",
            acton_llm::CHATGPT_USAGE_URL
        ),
        Kind::QuotaExhausted { .. } => "the provider says the account has no quota left; \
            check the plan and billing of the account this key belongs to"
            .to_string(),
        Kind::PlanNotEligible { message } => {
            format!("this ChatGPT account cannot use its plan in other apps: {message}")
        }
        Kind::SignInRequired { .. } => {
            "nobody is signed in with ChatGPT, or the sign-in has ended; sign in again".to_string()
        }
        // The client names the setting and why it cannot be sent.
        Kind::InvalidConfig { reason, .. } => reason.clone(),
        Kind::CircuitOpen { remaining, .. } => format!(
            "the provider failed several times in a row and is left alone for another {} seconds",
            remaining.as_secs().max(1)
        ),
        _ => return None,
    })
}

impl DispatchContext {
    /// What the failure was, where that decides what the caller does next. A
    /// request that goes out again after a rate limit had got there before.
    fn fault(&self, error: &LLMError) -> Option<ProviderFault> {
        use acton_llm::LLMErrorKind as Kind;
        match &error.kind {
            Kind::ConnectionFailed { .. } if self.attempts == 0 => {
                Some(ProviderFault::NoConnection)
            }
            Kind::ShuttingDown => None,
            _ => (!error.is_the_providers_failure()).then_some(ProviderFault::Refused),
        }
    }

    /// What the caller of the turn is told about this request's failure.
    fn failure_reason(&self, error: &LLMError) -> Option<String> {
        self.asks_for_reasoning_field
            .then(|| reasoning_refused(error, self.reasoning_field))
            .flatten()
            .or_else(|| failure_reason(error, &self.model))
    }

    /// What a person can do about this request's failure.
    fn remedy(&self, error: &LLMError) -> Option<Remedy> {
        if self.asks_for_reasoning_field && reasoning_refused(error, self.reasoning_field).is_some()
        {
            // The way out is a setting or a new chat, and the words say
            // which.
            return None;
        }
        remedy(error, &self.service, &self.model)
    }
}

/// What a person can do about a failed request to `provider`, which is
/// configured with `model`. It goes with the words of [`failure_reason`].
///
/// A wrong step is worse than none, so a step is named only where the kind,
/// the status or the code of the failure settles it. The server's words
/// count where nothing else tells, and then only words that leave no doubt.
fn remedy(error: &LLMError, provider: &str, model: &str) -> Option<Remedy> {
    use acton_llm::LLMErrorKind as Kind;

    let provider = || provider.to_string();
    let unfit = |because| Remedy::PickModel {
        provider: provider(),
        model: model.to_string(),
        because,
    };
    let check = || Remedy::CheckProvider {
        provider: provider(),
    };
    let again = |after| Remedy::TryAgain { after };

    if request_refusal(error) == Some(RequestRefused::TakesNoImages) {
        return Some(unfit(ModelUnfit::TakesNoImages));
    }

    match &error.kind {
        Kind::AuthenticationFailed { .. } => Some(Remedy::AddKey {
            provider: provider(),
        }),
        Kind::QuotaExhausted { .. } => Some(Remedy::AddCredit {
            provider: provider(),
        }),
        Kind::PlanLimitReached { .. } => Some(Remedy::WaitForPlan {
            provider: provider(),
            after: None,
        }),
        Kind::PlanNotEligible { .. } => Some(Remedy::SetUpProvider),
        Kind::SignInRequired { .. } => Some(Remedy::SignIn {
            provider: provider(),
        }),
        Kind::ConnectionFailed { .. } | Kind::InvalidConfig { .. } => Some(check()),
        Kind::RateLimited { retry_after } => Some(again(Some(*retry_after))),
        Kind::CircuitOpen { remaining, .. } => Some(again(Some(*remaining))),
        Kind::Network { .. } | Kind::Timeout { .. } | Kind::ModelOverloaded { .. } => {
            Some(again(None))
        }
        // A connection that was lost, unless the server said what failed.
        Kind::StreamError { message } => (!message.contains("(code: ")
            || message.contains("(code: server_error)"))
        .then(|| again(None)),
        Kind::InvalidRequest { reason } => match size_named(reason) {
            Size::Request if names_the_context(reason) => Some(Remedy::Shorten),
            Size::Reply => Some(check()),
            _ => None,
        },
        Kind::ApiError {
            status_code,
            message,
            error_type,
        } => {
            let code = error_type.as_deref();
            let names_the_model = !model.is_empty() && message.contains(model);
            match status_code {
                401 => Some(Remedy::AddKey {
                    provider: provider(),
                }),
                402 => Some(Remedy::AddCredit {
                    provider: provider(),
                }),
                _ if matches!(
                    code,
                    Some("context_length_exceeded" | "exceed_context_size_error")
                ) =>
                {
                    Some(Remedy::Shorten)
                }
                413 => Some(Remedy::Shorten),
                404 if code == Some("model_not_found") || names_the_model => {
                    Some(unfit(ModelUnfit::NotFound))
                }
                403 if code == Some("model_not_found") || names_the_model => {
                    Some(unfit(ModelUnfit::NotAllowed))
                }
                408 | 429 | 500 | 502 | 503 | 504 | 529 => Some(again(None)),
                400 | 422 if names_the_context(message) => Some(Remedy::Shorten),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether a refusal speaks of the model's context window, and not only of
/// something that is too large.
fn names_the_context(said: &str) -> bool {
    let said = said.to_ascii_lowercase();
    CONTEXT_WORDS.iter().any(|words| said.contains(words))
}

/// What to tell the caller when a provider refused a request over the
/// model's reasoning: one wants it back and did not get it, another does
/// not take the field. `sent_as` is the field it was sent in, if any.
///
/// The way out is one setting, `reasoning_field`, so it is named together
/// with the value to give it. `None` when the refusal is about something
/// else.
fn reasoning_refused(error: &LLMError, sent_as: Option<ReasoningField>) -> Option<String> {
    use acton_llm::LLMErrorKind as Kind;

    let said = match &error.kind {
        Kind::InvalidRequest { reason } => reason,
        Kind::ApiError {
            status_code: 400..=499,
            message,
            ..
        } => message,
        _ => return None,
    };
    let named = reasoning_field_named(said)?;
    let not_taken = {
        let said = said.to_ascii_lowercase();
        [
            "unsupported",
            "not supported",
            "not allowed",
            "not permitted",
            "unknown",
            "unrecognized",
            "unexpected",
            "extra",
            "additional propert",
        ]
        .iter()
        .any(|way| said.contains(way))
    };
    Some(match sent_as {
        Some(field) if not_taken => format!(
            "the provider does not take the model's reasoning back in `{field}`; take \
             `reasoning_field` out of the provider's settings, or set it to the field the \
             provider's documentation names"
        ),
        None if not_taken => return None,
        Some(field) if field == named => format!(
            "the provider wants the model's earlier reasoning back in `{field}`, and this chat \
             no longer has all of it: reasoning is not saved with a chat. Start a new chat, or \
             go on with another provider"
        ),
        _ => format!(
            "the provider wants the model's reasoning back in later requests; set \
             `reasoning_field = \"{named}\"` on the provider"
        ),
    })
}

/// The field for reasoning that a server's refusal names, if it does.
///
/// `reasoning` is also a plain word, and part of other settings' names, so
/// it counts only where it is written as a field: quoted, or after a dot.
fn reasoning_field_named(said: &str) -> Option<ReasoningField> {
    let mut before = None;
    let mut rest = said;
    let is_part = |c: char| c.is_ascii_alphanumeric() || c == '_';
    while let Some(start) = rest.find(is_part) {
        if start > 0 {
            before = rest[..start].chars().next_back();
        }
        let word = &rest[start..];
        let end = word.find(|c| !is_part(c)).unwrap_or(word.len());
        match &word[..end] {
            "reasoning_content" => return Some(ReasoningField::ReasoningContent),
            "reasoning_details" => return Some(ReasoningField::ReasoningDetails),
            "reasoning" if matches!(before, Some('\'' | '"' | '`' | '.')) => {
                return Some(ReasoningField::Reasoning)
            }
            _ => {}
        }
        rest = &word[end..];
    }
    None
}

/// Which size a failure is about: what the server said, where it refused
/// the request. A server's own failure is not one, whatever its words.
fn refused_size(error: &LLMError) -> Size {
    use acton_llm::LLMErrorKind as Kind;

    match &error.kind {
        Kind::InvalidRequest { reason } => size_named(reason),
        Kind::ApiError {
            status_code,
            message,
            ..
        } if *status_code < 500 => size_named(message),
        _ => Size::Neither,
    }
}

/// Which size a server's refusal is about, if any.
#[derive(Debug, PartialEq, Eq)]
enum Size {
    /// The conversation does not fit the model's context window.
    Request,
    /// The limit set on the reply is more than the model can give.
    Reply,
    Neither,
}

/// How servers say that a conversation does not fit the model's context
/// window: OpenAI, Anthropic, llama.cpp, vLLM and Ollama.
const CONTEXT_WORDS: [&str; 9] = [
    "context length",
    "context_length",
    "context window",
    "context size",
    "maximum context",
    "too many tokens",
    "prompt is too long",
    "input is too long",
    "reduce the length",
];

/// Reads a server's refusal for the few ways servers say that something is
/// too large. They agree on no code for it.
///
/// A refusal that names the context window is about the request, also when
/// it names `max_tokens` on the way: some servers word a conversation that
/// is too long as "your messages plus `max_tokens` exceed the context
/// length". One that names only the reply limit is about that limit.
fn size_named(said: &str) -> Size {
    let said = said.to_ascii_lowercase();
    let says = |ways: &[&str]| ways.iter().any(|way| said.contains(way));
    if says(&CONTEXT_WORDS) {
        return Size::Request;
    }
    let too_much = says(&[
        "too large",
        "too long",
        "too high",
        "exceed",
        "at most",
        "maximum",
    ]);
    if says(&["max_tokens", "max_completion_tokens", "max_output_tokens"]) && too_much {
        return Size::Reply;
    }
    if says(&["too large", "too long"]) {
        return Size::Request;
    }
    Size::Neither
}

/// The model this provider is configured to use, or empty before it has been
/// initialized.
fn configured_model(actor: &ManagedActor<Started, LLMProvider>) -> String {
    actor
        .model
        .config
        .as_ref()
        .map(|config| config.model.clone())
        .unwrap_or_default()
}

/// Processes a streaming request using the unified LLMClient trait.
/// The request a client is handed: borrowed views of what the actor's
/// request message holds, so nothing is copied to make the call.
fn client_request<'a>(
    ctx: &'a DispatchContext,
    request: &'a LLMRequest,
    tools: Option<&'a [crate::messages::ToolDefinition]>,
) -> ClientRequest<'a> {
    let mut client_request = ClientRequest::new(&request.messages);
    client_request.tools = tools;
    client_request.sampling = ctx.sampling.as_ref();
    client_request.tool_choice = request.tool_choice.as_ref();
    client_request.max_tokens = request.max_tokens;
    client_request.context_window = ctx.context_window;
    client_request.reasoning_efforts = ctx.reasoning_efforts.as_deref();
    client_request
}

async fn process_streaming_request(
    ctx: &DispatchContext,
    request: &LLMRequest,
    cancelled: &mut oneshot::Receiver<()>,
) {
    let correlation_id = &request.correlation_id;
    let DispatchContext { client, broker, .. } = ctx;

    // Convert tools if present
    let tools = request.tools.as_deref();

    // Send stream start
    broker
        .broadcast(LLMStreamStart {
            correlation_id: correlation_id.clone(),
        })
        .await;

    // Time to first token is measured from here rather than from the first
    // byte off the socket: what a caller waits through includes establishing
    // the request and the model's own prefill, and a metric that excluded
    // them would report a latency nobody experiences.
    let stream_started = std::time::Instant::now();

    // Start streaming request
    match await_http(
        ctx,
        cancelled,
        client.send_streaming_request(client_request(ctx, request, tools)),
    )
    .await
    {
        Ok(mut stream) => {
            let mut accumulated_text = String::new();
            let mut tool_calls = Vec::new();
            let mut stop_reason;
            let mut usage = Usage::default();
            // Carries the failure out of the event loop's two error arms so
            // the terminal broadcast can say whether re-dispatching the
            // round is worth anything.
            let mut transient_error: Option<String> = None;
            // What the caller may be told about a failure, if anything.
            let mut told: Option<String> = None;
            let mut remedy = None;
            let mut sign_in_required = false;
            let mut user_after_tools_refused = false;
            let mut request_refused = None;
            // Whether the provider did its work although the round failed:
            // its reply was whole, and could not be used.
            let mut answered = false;
            let mut reasoning_state = None;
            // The call the reply ended in the middle of.
            let mut broken_call = None;
            // Whether the provider said that such a reply was over.
            let mut reply_ended = false;
            let mut was_cancelled = false;
            // For an estimate of what the round cost, should one be needed.
            let mut reasoning_bytes = 0usize;
            let mut refused = false;

            // Taken once per round and cleared by the first token, which is
            // what keeps a long stream from re-recording on every chunk.
            let mut awaiting_first_token = Some(stream_started);

            // Left at the word that says how the reply ended.
            loop {
                let next = await_http(ctx, cancelled, stream.try_next()).await;
                let result = match next.transpose() {
                    Some(result) => result,
                    // Its connection closed in the middle of the reply. What
                    // arrived is not taken for the whole of it.
                    None => Err(Halted::Failed(LLMError::stream_error(
                        "the stream ended before the reply was complete",
                    ))),
                };
                match result {
                    Ok(event) => {
                        match event {
                            LLMStreamEvent::Start { .. } => {
                                // Stream already started, no action needed
                            }
                            // Reasoning is available from the direct client.
                            // Keep it out of answer broadcasts and history.
                            // Only its size is noted.
                            LLMStreamEvent::Reasoning { text } => {
                                reasoning_bytes = reasoning_bytes.saturating_add(text.len());
                            }
                            // Kept for the next request of the turn, and
                            // told to nobody but whoever runs the turn.
                            LLMStreamEvent::ReasoningState { state } => {
                                warn_of_refusal(ctx, correlation_id, &state);
                                // How many, and nothing of what they hold.
                                tracing::debug!(
                                    correlation_id = %correlation_id,
                                    items = state.items.len(),
                                    "reasoning kept to hand back with this round's calls"
                                );
                                reasoning_state = Some(state);
                            }
                            LLMStreamEvent::Token { text } => {
                                if let Some(started) = awaiting_first_token.take() {
                                    crate::telemetry::metrics::record_time_to_first_token(
                                        &ctx.configured_name,
                                        &ctx.model,
                                        started.elapsed().as_secs_f64(),
                                    );
                                }
                                accumulated_text.push_str(&text);

                                // Broadcast token
                                broker
                                    .broadcast(LLMStreamToken {
                                        correlation_id: correlation_id.clone(),
                                        token: text,
                                    })
                                    .await;
                            }
                            LLMStreamEvent::ToolCall { mut tool_call } => {
                                // Named before anyone hears of it, so the
                                // call has one id everywhere.
                                if request.own_call_ids {
                                    tool_call.id = crate::types::ToolCallId::new().to_string();
                                }
                                // Broadcast tool call
                                broker
                                    .broadcast(LLMStreamToolCall {
                                        correlation_id: correlation_id.clone(),
                                        tool_call: tool_call.clone(),
                                    })
                                    .await;

                                tool_calls.push(tool_call);
                            }
                            LLMStreamEvent::End {
                                stop_reason: reason,
                                usage: reported,
                            } => {
                                stop_reason = reason;
                                usage = reported;
                                if reason == StopReason::SchemaEnforcementFailed {
                                    tracing::warn!(
                                        correlation_id = %correlation_id,
                                        "the reply could not be made to fit its schema"
                                    );
                                    answered = true;
                                    transient_error = Some(SCHEMA_NOT_MET.to_string());
                                    told = Some(SCHEMA_NOT_MET.to_string());
                                    stop_reason = StopReason::Error;
                                }
                                break;
                            }
                            LLMStreamEvent::Error {
                                error_type,
                                message,
                            } => {
                                tracing::error!(
                                    target: super::REQUEST_LOG,
                                    provider = %ctx.configured_name,
                                    correlation_id = %correlation_id,
                                    error_type = %error_type,
                                    message = %message,
                                    "Stream error"
                                );
                                if in_band_error_is_transient(&error_type) {
                                    transient_error = Some(format!("{error_type}: {message}"));
                                }
                                user_after_tools_refused = names_the_order_of_roles(&message);
                                request_refused = refused_over_images(&message);
                                refused = true;
                                stop_reason = StopReason::Error;
                                break;
                            }
                            // An event kind added to the client surface
                            // later is ignored until the provider learns
                            // what to do with it.
                            _ => {}
                        }
                    }
                    Err(Halted::Cancelled) => {
                        tracing::debug!(correlation_id = %correlation_id, "Stream cancelled");
                        was_cancelled = true;
                        stop_reason = StopReason::Error;
                        break;
                    }
                    Err(Halted::Failed(e)) => {
                        tracing::error!(
                            target: super::REQUEST_LOG,
                            provider = %ctx.configured_name,
                            correlation_id = %correlation_id,
                            error = %e,
                            "Stream error"
                        );
                        // A stream that dies mid-flight has delivered a
                        // partial answer, not a complete one. Leaving the
                        // reason at `EndTurn` would present the fragment as
                        // the model's finished turn: the caller would get a
                        // truncated answer with no error, the history would
                        // record it as final, and — because the round looked
                        // successful — no failover would be attempted.
                        // A tool call with broken arguments is worth another
                        // round too: the model is told what was wrong.
                        let reason = e.to_string();
                        transient_error = (e.is_transient()
                            || crate::llm::describes_model_tool_fault(&reason))
                        .then_some(reason);
                        let has_begun = !accumulated_text.is_empty()
                            || !tool_calls.is_empty()
                            || reasoning_bytes > 0;
                        told = match e.kind {
                            acton_llm::LLMErrorKind::Timeout { duration } if has_begun => {
                                Some(not_finished_within(duration))
                            }
                            _ => ctx.failure_reason(&e),
                        };
                        remedy = ctx.remedy(&e);
                        sign_in_required = needs_sign_in(&e);
                        user_after_tools_refused = wants_roles_in_turn(&e);
                        request_refused = request_refusal(&e);
                        refused = outcome_of_failure(&e) == RoundOutcome::NotServed;
                        if let Some((call, reported)) = broken_reply(&e) {
                            broken_call = Some(call.clone());
                            usage = reported.unwrap_or_default();
                            reply_ended = reported.is_some();
                        }
                        stop_reason = StopReason::Error;
                        break;
                    }
                }
            }
            // Closes the connection, which is what stops the provider
            // generating, before anyone is told the round is over.
            drop(stream);

            // Only a round that reached a terminal event counts as served.
            // The circuit breaker and the failover chain both key off this,
            // so a broken stream has to be reported as the failure it is.
            // A round the provider killed over the model's own bad tool
            // call was served correctly: the provider is healthy, it just
            // refused to run what the model wrote. Counting those as
            // failures walks the circuit breaker open on a healthy host.
            let model_fault = transient_error
                .as_deref()
                .is_some_and(crate::llm::describes_model_tool_fault);
            let ended = if was_cancelled {
                Ended::Cancelled
            } else if stop_reason != StopReason::Error || model_fault || answered {
                Ended::Served
            } else {
                Ended::Failed
            };

            // The books are settled before anyone hears the round is over, so
            // a caller that asks what its request cost gets an answer that
            // includes it. The caller walking away is no evidence for or
            // against the provider, so the breaker hears nothing about it.
            let (counted, estimated) = usage_or_estimate(
                request,
                usage,
                &CameBack {
                    text: &accumulated_text,
                    reasoning_bytes,
                    tool_calls: &tool_calls,
                    broken_call: broken_call.as_ref(),
                    refused,
                },
            );
            report_usage(ctx, request, counted, estimated).await;
            // A stream that was cut short may be billed for more than it
            // reported, so only a clean end counts as a known cost. A reply
            // that the provider ended in the middle of a call has one.
            let is_whole = stop_reason != StopReason::Error || answered || reply_ended;
            let outcome = if is_whole {
                RoundOutcome::Served
            } else {
                RoundOutcome::Unknown
            };
            settle_round(broker, correlation_id, outcome).await;
            tell::while_running(
                &ctx.provider,
                RequestOutcome {
                    dispatch: ctx.dispatch,
                    ended,
                },
            )
            .await;

            broker
                .broadcast(LLMStreamEnd {
                    correlation_id: correlation_id.clone(),
                    stop_reason,
                    usage,
                    model: ctx.model.clone(),
                    transient_error,
                    failure_reason: told,
                    remedy,
                    fault: None,
                    sign_in_required,
                    user_after_tools_refused,
                    request_refused,
                    reasoning_state: reasoning_state
                        .filter(|state| reasoning_is_wanted(state, stop_reason)),
                    broken_call,
                })
                .await;

            if answered {
                // Nobody is to use any of it.
                accumulated_text.clear();
                tool_calls.clear();
            }
            // Also broadcast the complete response for non-streaming consumers
            broker
                .broadcast(LLMResponse {
                    correlation_id: correlation_id.clone(),
                    content: accumulated_text,
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls)
                    },
                    stop_reason,
                })
                .await;
        }
        Err(Halted::Cancelled) => {
            tracing::debug!(correlation_id = %correlation_id, "Request cancelled");
            // It was sent. Whether the provider worked on it is not known.
            settle_unanswered(ctx, request, RoundOutcome::Unknown).await;
            broker
                .broadcast(failed_round(correlation_id.clone(), ctx.model.clone()))
                .await;
        }
        Err(Halted::Failed(e)) => {
            tracing::error!(
                target: super::REQUEST_LOG,
                provider = %ctx.configured_name,
                correlation_id = %correlation_id,
                error = %e,
                "Failed to start streaming request"
            );

            let will_retry = e.retry_after().is_some();
            report_failure(ctx, request, &e).await;

            // A retryable failure keeps the round open: the retry runs under
            // the same correlation ID, so ending the round here would both
            // complete the caller's turn early and orphan the retry as a
            // duplicate request nobody is collecting. If the provider drops
            // the request instead of retrying, the `RateLimitReported`
            // handler closes the round.
            //
            // Deliberately not marked transient even when the failure is:
            // nothing streamed yet, so this failure class already has owners
            // — the provider's own retry machinery for anything with a
            // retry-after, the circuit breaker, and the failover chain. The
            // caller-side re-dispatch exists only for streams that died after
            // they started.
            if !will_retry {
                settle_unanswered(ctx, request, outcome_of_failure(&e)).await;
                broker
                    .broadcast(LLMStreamEnd {
                        failure_reason: ctx.failure_reason(&e),
                        remedy: ctx.remedy(&e),
                        fault: ctx.fault(&e),
                        sign_in_required: needs_sign_in(&e),
                        user_after_tools_refused: wants_roles_in_turn(&e),
                        request_refused: request_refusal(&e),
                        ..failed_round(correlation_id.clone(), ctx.model.clone())
                    })
                    .await;
            }
        }
    }
}

/// Processes a non-streaming request using the unified LLMClient trait.
async fn process_non_streaming_request(
    ctx: &DispatchContext,
    request: &LLMRequest,
    cancelled: &mut oneshot::Receiver<()>,
) {
    let correlation_id = &request.correlation_id;
    let DispatchContext { client, broker, .. } = ctx;

    // Convert tools if present
    let tools = request.tools.as_deref();

    match await_http(
        ctx,
        cancelled,
        client.send_request(client_request(ctx, request, tools)),
    )
    .await
    {
        Ok(response) => {
            let usage = response.usage;
            let discarded = response.stop_reason == StopReason::SchemaEnforcementFailed;
            let stop_reason = if discarded {
                StopReason::Error
            } else {
                response.stop_reason
            };
            let told = discarded.then(|| SCHEMA_NOT_MET.to_string());
            if let Some(state) = &response.reasoning_state {
                warn_of_refusal(ctx, correlation_id, state);
            }
            let reasoning_state = response
                .reasoning_state
                .filter(|state| reasoning_is_wanted(state, stop_reason));

            // Settled before the round ends, as for a streamed one.
            let (counted, estimated) = usage_or_estimate(
                request,
                usage,
                &CameBack {
                    text: &response.content,
                    reasoning_bytes: response.reasoning.as_ref().map_or(0, String::len),
                    tool_calls: &response.tool_calls,
                    broken_call: None,
                    refused: false,
                },
            );
            report_usage(ctx, request, counted, estimated).await;
            settle_round(broker, correlation_id, RoundOutcome::Served).await;
            tell::while_running(
                &ctx.provider,
                RequestOutcome {
                    dispatch: ctx.dispatch,
                    ended: Ended::Served,
                },
            )
            .await;

            let mut tool_calls = response.tool_calls;
            if request.own_call_ids {
                for call in &mut tool_calls {
                    call.id = crate::types::ToolCallId::new().to_string();
                }
            }
            broker
                .broadcast(LLMResponse {
                    correlation_id: correlation_id.clone(),
                    content: response.content,
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls)
                    },
                    stop_reason,
                })
                .await;
            broker
                .broadcast(LLMStreamEnd {
                    correlation_id: correlation_id.clone(),
                    stop_reason,
                    usage,
                    model: ctx.model.clone(),
                    transient_error: told.clone(),
                    failure_reason: told,
                    remedy: None,
                    fault: None,
                    sign_in_required: false,
                    user_after_tools_refused: false,
                    request_refused: None,
                    reasoning_state,
                    broken_call: None,
                })
                .await;
        }
        Err(Halted::Cancelled) => {
            tracing::debug!(correlation_id = %correlation_id, "Request cancelled");
            // It was sent. Whether the provider worked on it is not known.
            settle_unanswered(ctx, request, RoundOutcome::Unknown).await;
            broker
                .broadcast(failed_round(correlation_id.clone(), ctx.model.clone()))
                .await;
        }
        Err(Halted::Failed(e)) => {
            tracing::error!(
                target: super::REQUEST_LOG,
                provider = %ctx.configured_name,
                correlation_id = %correlation_id,
                error = %e,
                "Non-streaming request failed"
            );
            if let Some(broken) = broken_reply(&e) {
                end_broken_reply(ctx, request, &e, broken).await;
                return;
            }

            // A retry keeps the round open, as for a streamed one.
            let will_retry = e.retry_after().is_some();
            report_failure(ctx, request, &e).await;
            if !will_retry {
                settle_unanswered(ctx, request, outcome_of_failure(&e)).await;
                broker
                    .broadcast(LLMStreamEnd {
                        failure_reason: ctx.failure_reason(&e),
                        remedy: ctx.remedy(&e),
                        fault: ctx.fault(&e),
                        sign_in_required: needs_sign_in(&e),
                        user_after_tools_refused: wants_roles_in_turn(&e),
                        request_refused: request_refusal(&e),
                        ..failed_round(correlation_id.clone(), ctx.model.clone())
                    })
                    .await;
            }
        }
    }
}

/// Estimates the number of tokens in a request.
fn estimate_tokens(request: &LLMRequest) -> u32 {
    // Rough estimate: 4 characters per token, and a flat figure per image.
    // The length of an image's data says nothing about what it costs.
    let (chars, images) =
        request
            .messages
            .iter()
            .fold((0_usize, 0_usize), |(chars, images), message| {
                (
                    chars + message.content.text_len(),
                    images + message.content.images().count(),
                )
            });

    u32::try_from(chars / 4 + images * acton_llm::DEFAULT_IMAGE_TOKENS).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_template_that_wants_the_roles_in_turn_is_recognized_by_its_words() {
        let llama = "Jinja Exception: After the optional system message, conversation roles \
            must alternate user and assistant roles except for tool calls and results.";
        assert!(wants_roles_in_turn(&LLMError::api_error(500, llama, None)));
        assert!(wants_roles_in_turn(&LLMError::invalid_request(
            "Unexpected role 'user' after role 'tool'"
        )));
        assert!(!wants_roles_in_turn(&LLMError::api_error(
            400,
            "the role is unknown",
            None
        )));
    }

    #[test]
    fn figures_a_provider_reports_are_counted_as_they_are() {
        let request = LLMRequest::simple("hello");
        let reported = Usage {
            input_tokens: 7,
            output_tokens: 3,
            ..Usage::default()
        };
        assert_eq!(
            usage_or_estimate(&request, reported, &text("hi")),
            (reported, false)
        );
    }

    #[test]
    fn an_answer_with_no_usage_is_counted_by_estimate() {
        let request = LLMRequest::simple("hello");
        let (usage, estimated) =
            usage_or_estimate(&request, Usage::default(), &text("twelve bytes"));
        assert!(estimated);
        assert_eq!(usage.output_tokens, 4, "one token for every three bytes");
        assert_eq!(
            usage.input_tokens,
            crate::prompt::input_token_estimate(&request),
            "without an image, the rule a hold uses"
        );
        assert!(usage.input_tokens > 0);
    }

    #[test]
    fn an_image_is_counted_as_one_image_and_not_by_its_bytes() {
        // A megabyte of picture is some 450,000 tokens by its base64.
        let picture = crate::messages::Image::from_bytes("image/png", &vec![7u8; 1_000_000]);
        let with_picture = LLMRequest::builder()
            .message(crate::messages::Message::user(
                crate::messages::Content::default()
                    .text("What is this?")
                    .image(picture),
            ))
            .build();
        let without = LLMRequest::builder()
            .message(crate::messages::Message::user("What is this?"))
            .build();

        let (usage, estimated) =
            usage_or_estimate(&with_picture, Usage::default(), &text("A square."));
        let (plain, _) = usage_or_estimate(&without, Usage::default(), &text("A square."));

        assert!(estimated);
        let image_tokens = u64::try_from(acton_llm::DEFAULT_IMAGE_TOKENS).unwrap();
        assert!(
            usage.input_tokens >= plain.input_tokens + image_tokens
                && usage.input_tokens <= plain.input_tokens + image_tokens + 50,
            "the text as before and one image: {} against {}",
            usage.input_tokens,
            plain.input_tokens
        );
        assert!(
            crate::prompt::input_token_estimate(&with_picture) > 400_000,
            "a hold still sets the whole request aside"
        );
    }

    #[test]
    fn a_tool_call_with_no_usage_is_counted_by_estimate() {
        let request = LLMRequest::simple("hello");
        let call = crate::messages::ToolCall {
            id: "call_1".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({"path": "a.txt"}),
        };
        let (usage, estimated) = usage_or_estimate(
            &request,
            Usage::default(),
            &CameBack {
                tool_calls: &[call],
                ..CameBack::default()
            },
        );
        assert!(estimated);
        assert!(usage.output_tokens > 0);
    }

    #[test]
    fn reasoning_with_no_answer_yet_is_counted_by_estimate() {
        let request = LLMRequest::simple("hello");
        let (usage, estimated) = usage_or_estimate(
            &request,
            Usage::default(),
            &CameBack {
                reasoning_bytes: 30,
                ..CameBack::default()
            },
        );
        assert!(estimated);
        assert_eq!(usage.output_tokens, 10);
        assert!(usage.input_tokens > 0);
    }

    #[test]
    fn a_request_that_brought_nothing_back_counts_only_when_it_may_have_been_worked_on() {
        let request = LLMRequest::simple("hello");
        let (usage, estimated) =
            usage_or_estimate(&request, Usage::default(), &CameBack::default());
        assert!(estimated && usage.input_tokens > 0);
        assert_eq!(usage.output_tokens, 0);

        let refused = CameBack {
            refused: true,
            ..CameBack::default()
        };
        assert_eq!(
            usage_or_estimate(&request, Usage::default(), &refused),
            (Usage::default(), false)
        );
    }

    fn text(text: &str) -> CameBack<'_> {
        CameBack {
            text,
            ..CameBack::default()
        }
    }

    use super::*;
    use crate::actor_host::ActorHost;
    use crate::llm::{OpenAIClient, RateLimitConfig};

    /// A config whose per-minute budget is small enough to exhaust in a test.
    fn config_with_request_budget(requests_per_minute: u32) -> ProviderConfig {
        ProviderConfig::new("test-key")
            .with_rate_limit(RateLimitConfig::new(requests_per_minute, 1_000_000))
    }

    #[test]
    fn a_refused_key_is_told_in_our_words_not_the_servers() {
        let refused = LLMError::authentication_failed("Incorrect API key provided: sk-abc123");

        let told = failure_reason(&refused, "m").expect("a reason");

        assert!(told.contains("the API key was refused"), "{told}");
        // Our words, not the server's: nothing it sent is passed on.
        assert!(!told.contains("sk-abc123"), "{told}");
        assert!(!told.contains("Incorrect"), "{told}");
    }

    #[test]
    fn each_kind_of_failure_has_a_reason_the_caller_can_act_on() {
        let secret = "sk-abc123 said the server";
        for (error, expected) in [
            (
                LLMError::api_error(404, secret, Some("not_found_error".to_string())),
                "the model 'qwen3' was not found",
            ),
            (
                LLMError::api_error(403, secret, None),
                "access to the model 'qwen3' was refused",
            ),
            (LLMError::api_error(402, secret, None), "no credit"),
            (LLMError::api_error(503, secret, None), "(HTTP 503)"),
            (LLMError::api_error(409, secret, None), "(HTTP 409)"),
            (
                LLMError::api_error(413, secret, None),
                "larger than the model accepts",
            ),
            (
                LLMError::invalid_request(
                    "This model's maximum context length is 8192 tokens. sk-abc123",
                ),
                "larger than the model accepts",
            ),
            (
                LLMError::api_error(
                    400,
                    "the request exceeds the available context size, sk-abc123",
                    None,
                ),
                "larger than the model accepts",
            ),
            (
                LLMError::invalid_request("sk-abc123: unknown field `tools`"),
                "did not accept the request as valid",
            ),
            (
                LLMError::rate_limited(Duration::from_secs(60)),
                "rate limit was reached",
            ),
            (LLMError::connection_failed(secret), "could not be reached"),
            (
                LLMError::network(secret),
                "the connection to the provider failed",
            ),
            (
                LLMError::timeout(Duration::from_secs(300)),
                "within 300 seconds",
            ),
            (LLMError::model_overloaded("qwen3"), "overloaded"),
            (
                LLMError::stream_error(secret),
                "while the answer was arriving",
            ),
            (LLMError::parse_error(secret), "could not be read"),
        ] {
            let told =
                failure_reason(&error, "qwen3").unwrap_or_else(|| panic!("no reason for {error}"));
            assert!(told.contains(expected), "{error}: {told}");
            assert!(!told.contains("sk-abc123"), "{told}");
            assert!(!told.contains("said the server"), "{told}");
        }
        // A failure of this program itself has nothing to act on.
        assert_eq!(failure_reason(&LLMError::shutting_down(), "qwen3"), None);
    }

    #[test]
    fn a_refusal_over_reasoning_names_the_setting_and_its_value() {
        let told =
            |said: &str, sent_as| reasoning_refused(&LLMError::invalid_request(said), sent_as);
        let deepseek =
            "The `reasoning_content` in the thinking mode must be passed back to the API.";
        let groq = "'messages.2' : for 'role:assistant' the following must be satisfied\
                    [('messages.2' : property 'reasoning_content' is unsupported)]";

        // Nothing was sent back: the setting that sends it.
        let unset = told(deepseek, None).expect("a reason");
        assert!(
            unset.contains("`reasoning_field = \"reasoning_content\"`"),
            "{unset}"
        );
        // Sent back under another name.
        let other = told(deepseek, Some(ReasoningField::Reasoning)).expect("a reason");
        assert!(
            other.contains("`reasoning_field = \"reasoning_content\"`"),
            "{other}"
        );
        // Sent, but the chat was reopened and no longer has it all.
        let reopened = told(deepseek, Some(ReasoningField::ReasoningContent)).expect("a reason");
        assert!(reopened.contains("not saved with a chat"), "{reopened}");
        assert!(reopened.contains("Start a new chat"), "{reopened}");
        // A provider that does not take it.
        let refused = told(groq, Some(ReasoningField::ReasoningContent)).expect("a reason");
        assert!(refused.contains("take `reasoning_field` out"), "{refused}");

        for (said, named) in [
            (
                "messages.1.reasoning_details is required",
                "reasoning_details",
            ),
            (
                "missing field 'reasoning' on an assistant message",
                "reasoning",
            ),
        ] {
            let told = told(said, None).expect("a reason");
            assert!(told.contains(&format!("\"{named}\"")), "{said}: {told}");
        }
        // The word alone, and other settings with it in their name.
        for said in [
            "reasoning_effort is not supported with this model",
            "'reasoning_effort' must be one of low, high",
            "this model has no reasoning mode",
        ] {
            assert_eq!(told(said, None), None, "{said}");
        }
        // A failure on the server's side is not a refusal.
        let broke = LLMError::api_error(500, deepseek, None);
        assert_eq!(reasoning_refused(&broke, None), None);
    }

    #[test]
    fn a_reply_limit_that_is_too_large_points_at_max_tokens() {
        for said in [
            "max_tokens is too large",
            "max_tokens: 100000 > 8192, which is the maximum allowed number of output tokens",
            "max_completion_tokens is too large: 50000. This model supports at most 16384",
        ] {
            let told = failure_reason(&LLMError::invalid_request(said), "m").expect("a reason");
            assert!(told.contains("lower `max_tokens`"), "{said}: {told}");
            assert!(!told.contains("shorten the conversation"), "{said}: {told}");
        }
        // The limit named with nothing said to be wrong with its size.
        let told = failure_reason(&LLMError::invalid_request("max_tokens must be set"), "m")
            .expect("a reason");
        assert!(
            told.contains("did not accept the request as valid"),
            "{told}"
        );
    }

    #[test]
    fn a_context_window_that_is_full_wins_over_the_reply_limit_named_with_it() {
        let said = "This model's maximum context length is 8192 tokens. However, you requested \
                    9000 tokens (5000 in the messages, 4000 in max_tokens). Please reduce the \
                    length of the messages or max_tokens.";
        let told = failure_reason(&LLMError::invalid_request(said), "m").expect("a reason");
        assert!(told.contains("larger than the model accepts"), "{told}");
        assert!(!told.contains("lower `max_tokens`"), "{told}");
        assert_eq!(
            size_named("max_tokens exceeds the context window"),
            Size::Request
        );
    }

    #[test]
    fn a_server_error_about_size_is_not_taken_for_a_request_too_large() {
        let told = failure_reason(
            &LLMError::api_error(500, "upstream response too large", None),
            "m",
        )
        .expect("a reason");
        assert!(told.contains("(HTTP 500)"), "{told}");
    }

    #[test]
    fn each_failure_a_person_can_do_something_about_says_what() {
        let provider = || "main".to_string();
        let again = |seconds: Option<u64>| Remedy::TryAgain {
            after: seconds.map(Duration::from_secs),
        };
        let check = Remedy::CheckProvider {
            provider: provider(),
        };
        let cases = [
            (LLMError::connection_failed("refused"), check.clone()),
            (LLMError::invalid_request("max_tokens is too large"), check),
            (LLMError::network("reset"), again(None)),
            (LLMError::stream_error("the connection closed"), again(None)),
            (LLMError::api_error(503, "busy", None), again(None)),
            (
                LLMError::rate_limited(Duration::from_secs(20)),
                again(Some(20)),
            ),
            (
                LLMError::sign_in_required("ended"),
                Remedy::SignIn {
                    provider: provider(),
                },
            ),
            (
                LLMError::plan_limit_reached("none left"),
                Remedy::WaitForPlan {
                    provider: provider(),
                    after: None,
                },
            ),
            (LLMError::plan_not_eligible("no"), Remedy::SetUpProvider),
        ];

        for (error, step) in cases {
            assert_eq!(remedy(&error, "main", "m"), Some(step), "{error}");
            assert!(failure_reason(&error, "m").is_some(), "{error}");
        }
    }

    #[test]
    fn a_failure_that_settles_no_step_names_none() {
        for error in [
            LLMError::shutting_down(),
            LLMError::invalid_request("a tool's schema is not valid"),
            LLMError::invalid_request("the image is too large"),
            LLMError::stream_error("the response failed: no (code: invalid_prompt)"),
            LLMError::parse_error("not JSON"),
            // The address may be wrong as well.
            LLMError::api_error(404, "404 page not found", None),
            LLMError::api_error(403, "Country, region, or territory not supported", None),
            LLMError::api_error(501, "This server does not support that", None),
        ] {
            assert_eq!(remedy(&error, "main", "a-model"), None, "{error}");
        }
    }

    #[test]
    fn a_round_that_failed_carries_what_the_caller_may_be_told() {
        let id = CorrelationId::new();
        let refused = LLMError::authentication_failed("bad key");

        let end = LLMStreamEnd {
            failure_reason: failure_reason(&refused, "m"),
            ..failed_round(id.clone(), "m".to_string())
        };

        assert_eq!(end.stop_reason, StopReason::Error);
        assert_eq!(end.transient_error, None, "a refused key is not sent again");
        assert_eq!(end.failure_reason, failure_reason(&refused, "m"));
        assert_eq!(failed_round(id, "m".to_string()).failure_reason, None);
    }

    #[test]
    fn fresh_limiter_is_available_immediately() {
        let state = RateLimiterState::default();
        let config = ProviderConfig::new("test-key");

        assert_eq!(state.next_available_at(&config, Instant::now()), None);
    }

    #[test]
    fn rate_limiter_tracks_requests() {
        let mut state = RateLimiterState::default();

        state.record_request(100, Instant::now());

        assert_eq!(state.requests_in_window, 1);
        assert_eq!(state.tokens_in_window, 100);
    }

    #[test]
    fn reported_rate_limit_defers_until_its_deadline() {
        let mut state = RateLimiterState::default();
        let config = ProviderConfig::new("test-key");
        let now = Instant::now();

        state.record_rate_limit(Duration::from_secs(60), Instant::now());

        let available_at = state
            .next_available_at(&config, now)
            .expect("a reported rate limit must block the provider");
        assert!(available_at > now);
    }

    #[test]
    fn expired_rate_limit_no_longer_blocks() {
        let config = ProviderConfig::new("test-key");

        // A deadline that has already passed must not defer anything.
        let state = RateLimiterState {
            rate_limited_until: Some(Instant::now() - Duration::from_secs(1)),
            ..RateLimiterState::default()
        };

        assert_eq!(state.next_available_at(&config, Instant::now()), None);
    }

    #[test]
    fn expired_rate_limit_is_pruned() {
        let mut state = RateLimiterState {
            rate_limited_until: Some(Instant::now() - Duration::from_secs(1)),
            ..RateLimiterState::default()
        };

        state.clear_expired_rate_limit(Instant::now());

        assert_eq!(state.rate_limited_until, None);
    }

    #[test]
    fn live_rate_limit_survives_pruning() {
        let mut state = RateLimiterState::default();
        state.record_rate_limit(Duration::from_secs(60), Instant::now());

        state.clear_expired_rate_limit(Instant::now());

        assert!(state.rate_limited_until.is_some());
    }

    #[test]
    fn local_providers_allow_unlimited_requests_but_observe_server_backoff() {
        let now = Instant::now();
        let mut state = RateLimiterState {
            window_start: Some(now),
            requests_in_window: u32::MAX,
            tokens_in_window: u32::MAX,
            ..RateLimiterState::default()
        };
        // Even saturating the counters must not create a local deadline.
        state.record_request(1, Instant::now());
        let configs = [
            ProviderConfig::ollama("local"),
            ProviderConfig::openai_compatible("http://localhost:8080/v1", "local"),
            config_with_request_budget(0),
        ];
        for config in &configs {
            assert_eq!(state.next_available_at(config, now), None);
        }

        state.record_rate_limit(Duration::from_secs(5), Instant::now());
        let retry_at = state.rate_limited_until.unwrap();
        for config in &configs {
            assert_eq!(state.next_available_at(config, now), Some(retry_at));
            assert_eq!(state.next_available_at(config, retry_at), None);
        }
    }

    #[test]
    fn explicit_local_request_budget_is_enforced() {
        let config = ProviderConfig::ollama("local").with_rate_limit(RateLimitConfig::new(1, 0));
        let mut state = RateLimiterState::default();
        state.record_request(100, Instant::now());
        let start = state.window_start.unwrap();
        assert_eq!(
            state.next_available_at(&config, start),
            Some(start + RATE_LIMIT_WINDOW)
        );
    }

    #[test]
    fn spent_request_budget_defers_to_end_of_window() {
        let mut state = RateLimiterState::default();
        let config = config_with_request_budget(2);
        let now = Instant::now();

        state.record_request(10, Instant::now());
        state.record_request(10, Instant::now());

        let window_start = state.window_start.expect("recording opens a window");
        assert_eq!(
            state.next_available_at(&config, now),
            Some(window_start + RATE_LIMIT_WINDOW)
        );
    }

    #[test]
    fn unspent_request_budget_stays_available() {
        let mut state = RateLimiterState::default();
        let config = config_with_request_budget(2);

        state.record_request(10, Instant::now());

        assert_eq!(state.next_available_at(&config, Instant::now()), None);
    }

    #[test]
    fn budget_frees_up_once_the_window_has_elapsed() {
        let mut state = RateLimiterState::default();
        let config = config_with_request_budget(1);

        state.record_request(10, Instant::now());
        let window_start = state.window_start.expect("recording opens a window");

        assert!(state.next_available_at(&config, window_start).is_some());
        assert_eq!(
            state.next_available_at(&config, window_start + RATE_LIMIT_WINDOW),
            None
        );
    }

    #[test]
    fn zero_max_queue_size_means_unlimited() {
        assert!(queue_has_room(0, 0));
        assert!(queue_has_room(10_000, 0));
    }

    #[test]
    fn positive_max_queue_size_is_enforced() {
        assert!(queue_has_room(0, 2));
        assert!(queue_has_room(1, 2));
        assert!(!queue_has_room(2, 2));
        assert!(!queue_has_room(3, 2));
    }

    /// A stand-in client, only ever used to prove `degradation_window` looks
    /// at whether a fallback client *exists*.
    fn some_client() -> Arc<dyn LLMClient> {
        Arc::new(
            OpenAIClient::new(
                "http://localhost:1/v1".to_string(),
                &ProviderConfig::openai_compatible("http://localhost:1/v1", "fallback-model"),
            )
            .expect("constructing a client against a local URL must succeed"),
        )
    }

    #[test]
    fn without_a_fallback_client_nothing_degrades() {
        let now = Instant::now();

        assert_eq!(
            degradation_window(Some(now + Duration::from_secs(30)), None, now),
            None,
            "a provider with no fallback model must queue as it always has"
        );
    }

    #[test]
    fn a_live_api_rate_limit_opens_the_degradation_window() {
        let now = Instant::now();
        let client = some_client();

        assert_eq!(
            degradation_window(Some(now + Duration::from_secs(30)), Some(&client), now),
            Some(Duration::from_secs(30))
        );
    }

    #[test]
    fn a_spent_local_budget_is_not_a_reason_to_change_models() {
        let now = Instant::now();
        let client = some_client();

        // `rate_limited_until` is only ever set from an API-reported 429. A
        // provider blocked purely by its own per-minute budget has none.
        assert_eq!(degradation_window(None, Some(&client), now), None);
    }

    #[test]
    fn an_expired_rate_limit_closes_the_degradation_window() {
        let now = Instant::now();
        let client = some_client();

        assert_eq!(
            degradation_window(Some(now), Some(&client), now),
            None,
            "degradation is self-healing: once the window passes, the primary model serves again"
        );
        assert_eq!(
            degradation_window(Some(now - Duration::from_secs(1)), Some(&client), now),
            None
        );
    }

    #[test]
    fn merge_sampling_returns_none_when_nothing_is_set() {
        assert_eq!(merge_sampling(&SamplingParams::default(), None), None);
    }

    #[test]
    fn merge_sampling_falls_back_to_provider_defaults() {
        let base = SamplingParams::new().with_temperature(0.2);

        let merged = merge_sampling(&base, None).expect("provider defaults must be applied");

        assert_eq!(merged.temperature, Some(0.2));
    }

    #[test]
    fn merge_sampling_lets_the_request_win() {
        let base = SamplingParams::new().with_temperature(0.2).with_top_k(10);
        let overrides = SamplingParams::new().with_temperature(0.9);

        let merged = merge_sampling(&base, Some(&overrides)).expect("overrides must be applied");

        assert_eq!(merged.temperature, Some(0.9));
        assert_eq!(merged.top_k, Some(10), "unset overrides keep the default");
    }

    #[test]
    fn estimate_tokens_calculation() {
        use crate::messages::Message;
        use crate::types::{AgentId, CorrelationId};

        let request = LLMRequest {
            correlation_id: CorrelationId::new(),
            agent_id: AgentId::new(),
            messages: vec![Message::user("Hello world")], // 11 chars
            tools: None,
            sampling: None,
            tool_choice: None,
            max_tokens: None,
            own_call_ids: false,
            context_window: None,
        };

        let tokens = estimate_tokens(&request);
        assert_eq!(tokens, 2); // 11 / 4 = 2
    }

    #[test]
    fn provider_metrics_default() {
        let metrics = ProviderMetrics::default();

        assert_eq!(metrics.requests_total, 0);
        assert_eq!(metrics.requests_success, 0);
        assert_eq!(metrics.requests_failed, 0);
        assert_eq!(metrics.rate_limits_hit, 0);
        assert_eq!(metrics.tokens_estimated, 0);
    }

    #[test]
    fn streaming_is_on_by_default() {
        assert!(ProviderConfig::new("test-key").streaming);
        assert!(ProviderConfig::ollama("qwen2.5:7b").streaming);
    }

    #[test]
    fn disabling_queueing_leaves_streaming_alone() {
        // Streaming used to be derived from `queue_when_limited`, so opting out
        // of queueing silently turned streaming off as well.
        let config = ProviderConfig::new("test-key")
            .with_rate_limit(RateLimitConfig::default().without_queueing());

        assert!(config.streaming);
    }

    /// Observes `LLMStreamEnd` broadcasts so tests can assert a round closed.
    #[acton_actor]
    struct EndProbe;

    /// Subscribes to the stream ends broadcast from here on.
    async fn watch_ends(
        runtime: &mut ActorRuntime,
    ) -> tokio::sync::mpsc::UnboundedReceiver<LLMStreamEnd> {
        let (ends, receiver) = tokio::sync::mpsc::unbounded_channel();
        let mut probe = runtime.new_actor::<EndProbe>();
        probe.act_on_sync::<LLMStreamEnd>(move |_actor, ctx| {
            let _ = ends.send(ctx.message().clone());
        });
        probe.handle().subscribe::<LLMStreamEnd>().await;
        probe.start().await;
        receiver
    }

    #[tokio::test]
    async fn cancelling_a_queued_request_drops_it_and_closes_its_stream() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let mut ends = watch_ends(&mut runtime).await;
        let provider = LLMProvider::spawn(
            &mut runtime,
            "test-provider",
            ProviderConfig::new("test-key"),
        )
        .await;

        // The refusal queues the request behind a deadline far beyond this
        // test, so only the cancellation can close its stream.
        let request = LLMRequest::simple("hello");
        let correlation_id = request.correlation_id.clone();
        provider
            .send(RateLimitReported {
                retry_after: Duration::from_secs(3_600),
                request,
                attempts: 0,
                dispatch: 0,
            })
            .await;
        provider
            .send(CancelRequest {
                correlation_id: correlation_id.clone(),
            })
            .await;

        let end = tokio::time::timeout(Duration::from_secs(5), ends.recv())
            .await
            .expect("cancelling a queued request must close its stream")
            .expect("the probe is running");
        assert_eq!(end.correlation_id, correlation_id);
        assert_eq!(end.stop_reason, StopReason::Error);
        assert_eq!(end.transient_error, None, "nobody should send it again");

        runtime.shutdown_all().await.expect("clean shutdown");
    }

    #[tokio::test]
    async fn dropped_rate_limited_request_closes_its_stream() {
        use crate::llm::RetryConfig;
        use crate::messages::Message;
        use crate::types::{AgentId, CorrelationId};

        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");

        let (end_tx, mut end_rx) = tokio::sync::mpsc::channel::<(CorrelationId, StopReason)>(1);
        let mut probe = runtime.new_actor::<EndProbe>();
        probe.act_on::<LLMStreamEnd>(move |_actor, ctx| {
            let tx = end_tx.clone();
            let correlation_id = ctx.message().correlation_id.clone();
            let stop_reason = ctx.message().stop_reason;
            Reply::pending(async move {
                let _ = tx.send((correlation_id, stop_reason)).await;
            })
        });
        probe.handle().subscribe::<LLMStreamEnd>().await;
        let _probe = probe.start().await;

        let provider = LLMProvider::spawn(
            &mut runtime,
            "test-provider",
            ProviderConfig::new("test-key").with_retry(RetryConfig::no_retries()),
        )
        .await;

        let request = LLMRequest {
            correlation_id: CorrelationId::new(),
            agent_id: AgentId::new(),
            messages: vec![Message::user("hello")],
            tools: None,
            sampling: None,
            tool_choice: None,
            max_tokens: None,
            own_call_ids: false,
            context_window: None,
        };
        let correlation_id = request.correlation_id.clone();

        // With retries disabled the provider must drop this request — and a
        // dropped request's caller is waiting on the stream, so the drop must
        // broadcast the round's terminal event.
        provider
            .send(RateLimitReported {
                retry_after: Duration::from_secs(60),
                request,
                attempts: 0,
                dispatch: 0,
            })
            .await;

        let (ended, stop_reason) = tokio::time::timeout(Duration::from_secs(5), end_rx.recv())
            .await
            .expect("dropping a rate-limited request must close its stream")
            .expect("probe channel closed before delivering the stream end");
        assert_eq!(ended, correlation_id);
        assert_eq!(stop_reason, StopReason::Error);

        runtime
            .shutdown_all()
            .await
            .expect("runtime should shut down cleanly");
    }

    /// A client that says which model it was asked for.
    #[derive(Debug)]
    struct Named(
        &'static str,
        tokio::sync::mpsc::UnboundedSender<&'static str>,
    );

    #[async_trait::async_trait]
    impl LLMClient for Named {
        async fn send_request(
            &self,
            _: ClientRequest<'_>,
        ) -> Result<acton_llm::LLMClientResponse, LLMError> {
            let _ = self.1.send(self.0);
            Ok(acton_llm::LLMClientResponse::new(
                "fine",
                StopReason::EndTurn,
            ))
        }

        fn provider_name(&self) -> &'static str {
            "named"
        }
    }

    /// Two models that share one request a minute, by a clock of the test's.
    struct Siblings {
        clock: ManualClock,
        pacer: ActorHandle,
        opus: ActorHandle,
        haiku: ActorHandle,
        /// Who was asked, in order.
        asked: tokio::sync::mpsc::UnboundedReceiver<&'static str>,
        ends: tokio::sync::mpsc::UnboundedReceiver<LLMStreamEnd>,
    }

    impl Siblings {
        async fn start(runtime: &mut ActorRuntime, limit: RateLimitConfig) -> Self {
            use crate::llm::pacer::RequestPacer;
            let ends = watch_ends(runtime).await;
            let clock = ManualClock::new();
            let per_minute = limit.requests_per_minute;
            let pacer = RequestPacer::spawn(runtime, per_minute, Arc::new(clock.clone())).await;
            let (tell, asked) = tokio::sync::mpsc::unbounded_channel();
            let mut started = Vec::new();
            for name in ["opus", "haiku"] {
                let config = ProviderConfig::custom(name).with_rate_limit(limit);
                let init = InitLLMProvider::new(name, config)
                    .with_client(Arc::new(Named(name, tell.clone())))
                    .with_pacer(pacer.clone());
                started.push(LLMProvider::spawn_as(runtime, init).await);
            }
            let [opus, haiku] = <[ActorHandle; 2]>::try_from(started).expect("two");
            Self {
                clock,
                pacer,
                opus,
                haiku,
                asked,
                ends,
            }
        }

        async fn next(&mut self) -> &'static str {
            tokio::time::timeout(Duration::from_secs(5), self.asked.recv())
                .await
                .expect("a model is asked")
                .expect("the clients are there")
        }

        /// Everything sent to `provider` so far was handled, and what it
        /// asked of the pacer too.
        async fn settled(provider: &ActorHandle) {
            provider.ask(CheckHealth).await.expect("it answers");
        }

        async fn end_of(&mut self, id: &CorrelationId) -> LLMStreamEnd {
            loop {
                let end = tokio::time::timeout(Duration::from_secs(5), self.ends.recv())
                    .await
                    .expect("the round ends")
                    .expect("the probe runs");
                if end.correlation_id == *id {
                    return end;
                }
            }
        }
    }

    fn one_a_minute() -> RateLimitConfig {
        RateLimitConfig::new(1, 0)
    }

    /// The number a person wrote is for the provider. Who asked first goes
    /// first, and a request that was cancelled leaves its turn to the next.
    #[tokio::test]
    async fn models_of_one_provider_take_turns_under_one_limit() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let mut both = Siblings::start(&mut runtime, one_a_minute()).await;

        both.opus.send(LLMRequest::simple("one")).await;
        assert_eq!(both.next().await, "opus");
        let cancelled = LLMRequest::simple("two");
        let id = cancelled.correlation_id.clone();
        both.opus.send(cancelled).await;
        Siblings::settled(&both.opus).await;
        both.haiku.send(LLMRequest::simple("three")).await;
        Siblings::settled(&both.haiku).await;
        both.opus.send(LLMRequest::simple("four")).await;
        Siblings::settled(&both.opus).await;
        both.opus
            .send(CancelRequest {
                correlation_id: id.clone(),
            })
            .await;
        assert_eq!(both.end_of(&id).await.stop_reason, StopReason::Error);
        assert!(both.asked.try_recv().is_err(), "the minute is not over");

        both.clock.advance(RATE_LIMIT_WINDOW);
        assert_eq!(both.next().await, "haiku");
        // Its window is armed once the pacer has served the one before.
        let idle = async |provider: &ActorHandle| {
            provider.ask(WhenIdle).await.expect("it answers");
        };
        idle(&both.haiku).await;
        assert!(both.asked.try_recv().is_err(), "one a minute");
        both.clock.advance(RATE_LIMIT_WINDOW);
        assert_eq!(both.next().await, "opus");
        idle(&both.opus).await;
        runtime.shutdown_all().await.expect("clean shutdown");
    }

    /// Nothing waits for an answer that can't come: neither what asks when
    /// the pacer is gone nor what waited for it before.
    #[tokio::test]
    async fn a_model_counts_alone_when_the_pacer_is_gone() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let mut both = Siblings::start(&mut runtime, RateLimitConfig::new(2, 0)).await;
        for prompt in ["one", "two"] {
            both.haiku.send(LLMRequest::simple(prompt)).await;
            assert_eq!(both.next().await, "haiku");
        }
        both.opus.send(LLMRequest::simple("three")).await;
        Siblings::settled(&both.opus).await;
        assert!(both.asked.try_recv().is_err(), "it waits");

        both.pacer.stop().await.expect("the pacer stops");
        both.opus.send(LLMRequest::simple("four")).await;
        assert_eq!(both.next().await, "opus");
        assert_eq!(both.next().await, "opus");
        both.opus.ask(WhenIdle).await.expect("nothing waits");
        runtime.shutdown_all().await.expect("clean shutdown");
    }

    /// Without a queue, a request over the shared limit is refused at once,
    /// with the reason.
    #[tokio::test]
    async fn a_request_over_a_shared_limit_can_be_refused() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let limit = one_a_minute().without_queueing();
        let mut both = Siblings::start(&mut runtime, limit).await;
        both.opus.send(LLMRequest::simple("one")).await;
        assert_eq!(both.next().await, "opus");

        let request = LLMRequest::simple("two");
        let id = request.correlation_id.clone();
        both.haiku.send(request).await;
        let end = both.end_of(&id).await;
        assert_eq!(end.stop_reason, StopReason::Error);
        let why = end.failure_reason.expect("a reason");
        assert!(why.contains("rate limit"), "{why}");
        both.haiku.ask(WhenIdle).await.expect("nothing waits");
        runtime.shutdown_all().await.expect("clean shutdown");
    }

    /// Services limit each model on its own, so a limit one of them reports
    /// holds that model and no other. Stopping leaves nothing behind.
    #[tokio::test]
    async fn a_limit_the_service_reports_holds_one_model_only() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let limit = RateLimitConfig::new(100, 0);
        let mut both = Siblings::start(&mut runtime, limit).await;
        let refused = LLMRequest::simple("one");
        let id = refused.correlation_id.clone();
        both.opus
            .send(RateLimitReported {
                retry_after: Duration::from_secs(3_600),
                request: refused,
                attempts: 0,
                dispatch: 0,
            })
            .await;
        both.haiku.send(LLMRequest::simple("two")).await;
        assert_eq!(both.next().await, "haiku");
        both.opus.ask(SendNothingMore).await.expect("it closes");
        assert_eq!(both.end_of(&id).await.stop_reason, StopReason::Error);
        assert!(both.asked.try_recv().is_err());
        runtime.shutdown_all().await.expect("clean shutdown");
    }

    /// A turn that comes to a model the service has limited meanwhile goes
    /// to the next in line, in the same minute.
    #[tokio::test]
    async fn a_limited_model_gives_its_turn_to_the_next() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let mut both = Siblings::start(&mut runtime, one_a_minute()).await;
        both.haiku.send(LLMRequest::simple("one")).await;
        assert_eq!(both.next().await, "haiku");
        both.opus.send(LLMRequest::simple("two")).await;
        Siblings::settled(&both.opus).await;
        both.haiku.send(LLMRequest::simple("three")).await;
        Siblings::settled(&both.haiku).await;
        both.opus
            .send(RateLimitReported {
                retry_after: Duration::from_secs(3_600),
                request: LLMRequest::simple("four"),
                attempts: 0,
                dispatch: 0,
            })
            .await;
        Siblings::settled(&both.opus).await;

        both.clock.advance(RATE_LIMIT_WINDOW);
        assert_eq!(both.next().await, "haiku");
        both.haiku.ask(WhenIdle).await.expect("it answers");
        assert!(both.asked.try_recv().is_err(), "opus is limited");
        both.opus.ask(SendNothingMore).await.expect("it closes");
        runtime.shutdown_all().await.expect("clean shutdown");
    }

    #[test]
    fn a_panicked_client_leaves_the_cost_of_its_request_unknown() {
        // The client may have sent the request before it panicked, so the
        // books must not call it free.
        assert_eq!(
            outcome_of_failure(&LLMError::client_panicked("a bug")),
            RoundOutcome::Unknown
        );
        // What a ChatGPT client answers when it finds no session to ask for
        // a token, before it sends anything.
        assert_eq!(
            outcome_of_failure(&LLMError::shutting_down()),
            RoundOutcome::NotServed
        );
        // An error the provider answered with still cost nothing.
        assert_eq!(
            outcome_of_failure(&LLMError::api_error(500, "down", None)),
            RoundOutcome::NotServed
        );
    }

    #[test]
    fn a_settled_window_is_named_on_requests_and_reported_with_its_notices() {
        use acton_llm::ModelLimits;
        let settled = WindowSettlement::per_request(16_384).with_notice("loaded with 16384");
        let fallback = WindowSettlement::fixed(ModelLimits::new(131_072));

        let (window, fallback_window, description) =
            window_settled(Ok(Some(settled)), Ok(Some(fallback)), None);

        assert_eq!(window, Some(16_384));
        // A model whose window is fixed where it runs is not asked for one.
        assert_eq!(fallback_window, None);
        assert_eq!(description.limits, Some(ModelLimits::new(16_384)));
        assert_eq!(description.fallback_limits, Some(ModelLimits::new(131_072)));
        assert_eq!(description.notices, ["loaded with 16384"]);
        assert_eq!(description.refusal, None);
    }

    #[test]
    fn a_server_that_could_not_be_asked_is_still_sent_the_window_the_user_set() {
        // Down when the runtime started, and perhaps up by the first
        // request. The history is trimmed to what the user set, so that is
        // what the model has to be loaded with.
        let (window, fallback_window, description) =
            window_settled(Ok(None), Ok(None), Some(32_768));
        assert_eq!(window, Some(32_768));
        assert_eq!(fallback_window, Some(32_768));
        assert_eq!(description, ModelDescription::default());

        // With nothing set there is nothing to name.
        let (window, fallback_window, _) = window_settled(Ok(None), Ok(None), None);
        assert_eq!((window, fallback_window), (None, None));
    }

    #[test]
    fn a_window_the_model_cannot_have_is_a_refusal_and_names_nothing() {
        let refused = || {
            Err(LLMError::invalid_config(
                "context_window_tokens",
                "the model could not be loaded with 65536 tokens",
            ))
        };
        let (window, _, description) = window_settled(refused(), Ok(None), Some(65_536));
        assert_eq!(window, None);
        let refusal = description.refusal.expect("the launch has to be told");
        assert!(
            refusal.contains("could not be loaded with 65536"),
            "{refusal}"
        );

        // The fallback model's refusal stops the launch as well: a turn that
        // degraded to it would be cut by the server without a word.
        let settled = WindowSettlement::per_request(65_536);
        let (window, fallback_window, description) =
            window_settled(Ok(Some(settled)), refused(), Some(65_536));
        assert_eq!((window, fallback_window), (Some(65_536), None));
        assert!(description.refusal.is_some());
    }
}
