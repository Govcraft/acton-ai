//! One circuit breaker for the same provider of several runtimes.
//!
//! Each runtime has providers of its own, and each of those counts its own
//! failures. The trials of an evaluation that work in copies have a runtime
//! each, so none of them would ever see enough failures in a row to leave
//! the provider alone. There one actor counts for all of them. A provider
//! tells it how each request ended, and looks at what it publishes before
//! the next.
//!
//! The same goes for an application's runtimes that work
//! [beside](crate::facade::ActonAIBuilder::beside) each other.
//!
//! It is only for runtimes that are launched from one configuration: the
//! name of a provider then stands for the same address and the same key in
//! each of them.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use acton_llm::breaker::{next_state, phase, BreakerPhase, BreakerState};
use acton_llm::CircuitBreakerConfig;
use acton_reactive::prelude::*;
use tokio::sync::watch;

use crate::clock::WaitClock;
use crate::llm::failover::{FailoverEvent, ProviderHealth};

/// How each provider stands, by its name.
type Known = Arc<HashMap<String, Stands>>;

/// How a provider stands.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Stands {
    breaker: BreakerState,
    /// Whether it ever answered a request.
    answered: bool,
}

/// What several runtimes know together of their providers' failures.
#[derive(Debug, Clone)]
pub(crate) struct Outages {
    keeper: ActorHandle,
    known: watch::Receiver<Known>,
}

/// Whose failures a runtime counts with its own.
#[derive(Debug, Clone)]
pub(crate) enum ShareOutages {
    /// Those of the runtimes that will join it.
    Begin,
    /// Those of the runtimes that have these.
    With(Outages),
}

/// A request to `provider` ended, and this says something about its health.
#[acton_message]
struct Ended {
    provider: String,
    succeeded: bool,
    config: CircuitBreakerConfig,
}

/// Has `to` told how `provider` stands.
#[acton_message]
struct TellHealth {
    provider: String,
    to: OutboundEnvelope,
}

/// Forgets the failures of `provider`, unless it ever answered.
#[acton_message]
struct Afresh {
    provider: String,
}

/// The provider's failures are forgotten, or it had answered.
#[acton_message]
struct AfreshDone;

impl Request for Afresh {
    type Response = AfreshDone;
}

/// Goes on from what a runtime that counted alone knows of `provider`.
#[acton_message]
struct TakeOver {
    provider: String,
    breaker: BreakerState,
}

/// What was known is counted on from here.
#[acton_message]
struct TakenOver;

impl Request for TakeOver {
    type Response = TakenOver;
}

/// Owns the breakers of all the runtimes' providers.
#[acton_actor(no_default)]
struct OutageKeeper {
    publish: watch::Sender<Known>,
    clock: WaitClock,
}

impl Default for OutageKeeper {
    fn default() -> Self {
        Self {
            publish: watch::Sender::new(Known::default()),
            clock: WaitClock::default(),
        }
    }
}

impl Outages {
    /// Starts the actor that counts in `runtime`, which must outlive the
    /// runtimes that join. It is there that a circuit that opens or closes
    /// is broadcast, once for all of them.
    pub(crate) async fn start(runtime: &mut ActorRuntime, clock: WaitClock) -> Self {
        let (outages, begin) = Self::prepare(runtime, clock);
        begin.await;
        outages
    }

    /// The same in two steps, for an actor that keeps these at once and
    /// has them begin when it can wait. Nothing counts before that.
    pub(crate) fn prepare(
        runtime: &mut ActorRuntime,
        clock: WaitClock,
    ) -> (Self, impl std::future::Future<Output = ()> + Send + 'static) {
        let mut builder = runtime.new_actor_with_name::<OutageKeeper>("outage_keeper".to_string());
        builder.model.clock = clock;
        let known = builder.model.publish.subscribe();
        builder.mutate_on::<Ended>(|actor, ctx| {
            let Ended {
                provider,
                succeeded,
                config,
            } = ctx.message();
            let now = actor.model.clock.now();
            let stood = of(&actor.model.publish.borrow(), provider);
            let before = stood.breaker;
            let after = next_state(before, config, *succeeded, now);
            let stands = Stands {
                breaker: after,
                answered: stood.answered || *succeeded,
            };
            if stands != stood {
                actor.model.publish.send_modify(|known| {
                    Arc::make_mut(known).insert(provider.clone(), stands);
                });
            }
            let Some(event) = turned(provider, config, before, after, now) else {
                return Reply::ready();
            };
            let broker = actor.broker().clone();
            Reply::pending(async move { broker.broadcast(event).await })
        });
        builder.act_on::<TellHealth>(|actor, ctx| {
            let TellHealth { provider, to } = ctx.message().clone();
            let state = of(&actor.model.publish.borrow(), &provider).breaker;
            let health = ProviderHealth::from_state(state, actor.model.clock.now());
            Reply::pending(async move { to.send(health).await })
        });
        builder.mutate_on::<Afresh>(|actor, ctx| {
            let provider = &ctx.message().provider;
            let stood = of(&actor.model.publish.borrow(), provider);
            let forgets = !stood.answered && stood != Stands::default();
            if forgets {
                actor.model.publish.send_modify(|known| {
                    Arc::make_mut(known).remove(provider);
                });
            }
            // It was told that the circuit had opened.
            let was_open = forgets && matches!(stood.breaker, BreakerState::Open { .. });
            let closed = was_open.then(|| FailoverEvent::CircuitClosed {
                provider: provider.clone(),
            });
            let (to, broker) = (ctx.reply_envelope(), actor.broker().clone());
            Reply::pending(async move {
                if let Some(closed) = closed {
                    broker.broadcast(closed).await;
                }
                to.send(AfreshDone).await;
            })
        });
        builder.mutate_on::<TakeOver>(|actor, ctx| {
            let TakeOver { provider, breaker } = ctx.message().clone();
            let stood = of(&actor.model.publish.borrow(), &provider);
            // Another runtime's count is newer than one that ends here.
            if stood == Stands::default() && breaker != BreakerState::default() {
                let stands = Stands {
                    breaker,
                    answered: false,
                };
                actor.model.publish.send_modify(|known| {
                    Arc::make_mut(known).insert(provider, stands);
                });
            }
            let to = ctx.reply_envelope();
            Reply::pending(async move { to.send(TakenOver).await })
        });
        let outages = Self {
            keeper: builder.handle().clone(),
            known,
        };
        let begin = async move {
            builder.start().await;
        };
        (outages, begin)
    }

    /// Goes on from how `provider` stood in a runtime that counted alone
    /// until now.
    pub(crate) async fn take_over(&self, provider: String, breaker: BreakerState) {
        if let Err(error) = self.keeper.ask(TakeOver { provider, breaker }).await {
            tracing::debug!(%error, "the failures of a provider so far are forgotten");
        }
    }

    /// How `provider` stands.
    pub(crate) fn of(&self, provider: &str) -> BreakerState {
        of(&self.known.borrow(), provider).breaker
    }

    /// Whether `provider` answered a request of one of the runtimes.
    pub(crate) fn has_answered(&self, provider: &str) -> bool {
        of(&self.known.borrow(), provider).answered
    }

    /// Forgets the failures of `provider`, unless it ever answered. What is
    /// asked of it after this is sent.
    pub(crate) async fn begin_afresh(&self, provider: &str) {
        let provider = provider.to_string();
        if let Err(error) = self.keeper.ask(Afresh { provider }).await {
            tracing::debug!(%error, "the failures of a provider are still counted");
        }
    }

    /// Counts how a request to `provider` ended, for `me`.
    pub(crate) fn ended(
        &self,
        me: &ActorHandle,
        provider: String,
        succeeded: bool,
        config: CircuitBreakerConfig,
    ) -> impl std::future::Future<Output = ()> + Send + 'static {
        self.tell(
            me,
            Ended {
                provider,
                succeeded,
                config,
            },
        )
    }

    /// Has `to` told how `provider` stands, after all that `me` said before.
    pub(crate) fn tell_health(
        &self,
        me: &ActorHandle,
        provider: String,
        to: OutboundEnvelope,
    ) -> impl std::future::Future<Output = ()> + Send + 'static {
        self.tell(me, TellHealth { provider, to })
    }

    fn tell(
        &self,
        me: &ActorHandle,
        message: impl ActonMessage,
    ) -> impl std::future::Future<Output = ()> + Send + 'static {
        let to = me.create_envelope(Some(self.keeper.reply_address()));
        async move {
            // It stops with the runtime the others were launched beside, so
            // there is no request left that would go by it.
            if let Err(error) = to.try_send(message).await {
                tracing::debug!(%error, "nobody counts the failures of a provider any more");
            }
        }
    }
}

fn of(known: &Known, provider: &str) -> Stands {
    known.get(provider).copied().unwrap_or_default()
}

/// What there is to tell of a breaker that went from `before` to `after`.
///
/// Only the edges are worth telling anyone about: a circuit that stays closed
/// through a successful request is the ordinary case, and an event per
/// request would drown the two that matter.
pub(super) fn turned(
    provider: &str,
    config: &CircuitBreakerConfig,
    before: BreakerState,
    after: BreakerState,
    now: Instant,
) -> Option<FailoverEvent> {
    let provider = provider.to_string();
    let event = match (phase(before, now), phase(after, now)) {
        (BreakerPhase::Closed, BreakerPhase::Open) => FailoverEvent::CircuitOpened {
            provider,
            consecutive_failures: config.failure_threshold,
            cooldown_secs: config.cooldown.as_secs(),
        },
        (BreakerPhase::HalfOpen | BreakerPhase::Open, BreakerPhase::Closed) => {
            FailoverEvent::CircuitClosed { provider }
        }
        _ => return None,
    };
    tracing::info!(event = %event, "Circuit breaker state changed");
    Some(event)
}
