//! Provider health queries, failover events and actor integration.

use acton_llm::breaker::BreakerState;
use acton_reactive::prelude::*;

use crate::error::ProviderFault;
use crate::record::AnsweredBy;
use crate::remedy::Remedy;
use std::time::{Duration, Instant};

/// Asks a provider actor how its circuit breaker stands.
///
/// Answered from a read-only handler, so it never queues behind the
/// provider's own request processing beyond ordinary mailbox order. The
/// prompt loop asks this only when a failover chain is configured for the
/// provider it resolved — an unconfigured runtime performs no health asks at
/// all.
///
/// ```rust,ignore
/// let health = provider.ask(CheckHealth).await?;
/// ```
#[acton_message]
pub struct CheckHealth;

impl Request for CheckHealth {
    type Response = ProviderHealth;
}

/// A provider's answer to [`CheckHealth`].
#[acton_message]
#[derive(PartialEq, Eq)]
pub enum ProviderHealth {
    /// The circuit is closed: requests are flowing.
    Closed {
        /// Failures observed back-to-back since the last success. Zero on a
        /// provider that has never failed.
        consecutive_failures: u32,
    },
    /// The circuit is tripped and requests are being refused.
    Open {
        /// How much of the cooldown is left before the next probe.
        remaining: Duration,
    },
    /// The cooldown has elapsed: the next request through is the probe.
    HalfOpen,
}

impl ProviderHealth {
    /// Renders a provider's health as a state and, when tripped, how long it
    /// stays that way.
    #[must_use]
    pub(crate) fn from_state(state: BreakerState, now: Instant) -> Self {
        match state {
            BreakerState::Closed {
                consecutive_failures,
            } => Self::Closed {
                consecutive_failures,
            },
            BreakerState::Open { until } if now >= until => Self::HalfOpen,
            BreakerState::Open { until } => Self::Open {
                remaining: until.saturating_duration_since(now),
            },
        }
    }

    /// Whether this provider is refusing requests outright.
    ///
    /// False for a half-open provider: the cooldown has elapsed, so the next
    /// request is a probe rather than a refusal.
    ///
    /// ```rust
    /// use acton_ai::prelude::ProviderHealth;
    /// use std::time::Duration;
    ///
    /// let tripped = ProviderHealth::Open {
    ///     remaining: Duration::from_secs(12),
    /// };
    /// assert!(tripped.is_open());
    /// assert!(tripped.to_string().contains("12.0s"));
    ///
    /// assert!(!ProviderHealth::HalfOpen.is_open());
    /// assert!(!ProviderHealth::Closed {
    ///     consecutive_failures: 3
    /// }
    /// .is_open());
    /// ```
    #[must_use]
    pub fn is_open(&self) -> bool {
        matches!(self, Self::Open { .. })
    }
}

impl std::fmt::Display for ProviderHealth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Closed {
                consecutive_failures: 0,
            } => write!(f, "healthy"),
            Self::Closed {
                consecutive_failures,
            } => write!(
                f,
                "healthy after {consecutive_failures} consecutive failure(s)"
            ),
            Self::Open { remaining } => write!(
                f,
                "circuit open for another {:.1}s",
                remaining.as_secs_f64()
            ),
            Self::HalfOpen => write!(f, "circuit half-open; next request probes"),
        }
    }
}

/// A provider of a turn's failover chain did not serve, and one after it
/// answered instead.
///
/// [`CollectedResponse::stood_in`](crate::stream::CollectedResponse::stood_in)
/// has those of a turn. A chat shows each once:
/// [`EndedTurn::news_of_stand_ins`](crate::session::view::EndedTurn::news_of_stand_ins).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct StoodIn {
    /// The provider that did not serve.
    pub instead_of: String,
    /// Why, in our own words and never the server's. It is only the cause.
    /// What to do about it is in [`remedy`](Self::remedy).
    pub reason: String,
    /// What its failure was, where that decides what to do next.
    pub fault: Option<ProviderFault>,
    /// What a person can do about it, where the failure tells.
    pub remedy: Option<Remedy>,
    /// Who answered.
    pub by: AnsweredBy,
}

/// The cause in a failure's words. The advice, where there is some, stands
/// after it.
pub(crate) fn cause_of(reason: &str) -> &str {
    reason.split("; ").next().unwrap_or_default()
}

impl StoodIn {
    /// Whether this says nothing new to somebody who was last told `before`
    /// of the same provider. How long it is still left alone changes with
    /// every request.
    #[must_use]
    pub fn is_known_from(&self, before: &Self) -> bool {
        let left_alone = matches!(self.fault, Some(ProviderFault::LeftAlone(_)));
        self.instead_of == before.instead_of
            && self.by.provider == before.by.provider
            && (left_alone || self.reason == before.reason)
    }
}

/// Something changed about where requests are going, or which model serves
/// them.
///
/// Broadcast on the broker, so anything that subscribes sees it: the
/// telemetry actor counts them, and
/// [`ActonAIBuilder::on_failover_event`](crate::facade::ActonAIBuilder::on_failover_event)
/// hands them to a caller's closure.
///
/// A deliberately separate enum from
/// [`SystemEvent`](crate::messages::SystemEvent): these four all describe
/// routing decisions an operator is on the hook for, and a subscriber that
/// wants them should not have to filter lifecycle noise out of the same
/// stream.
#[acton_message]
#[derive(PartialEq, Eq)]
pub enum FailoverEvent {
    /// A provider failed enough times in a row to be tripped open. Requests
    /// to it are refused until the cooldown elapses.
    CircuitOpened {
        /// Configured name of the provider whose circuit tripped.
        provider: String,
        /// How many consecutive failures tripped it.
        consecutive_failures: u32,
        /// How long it stays open, in seconds.
        cooldown_secs: u64,
    },
    /// Requests go to the provider again: a half-open probe succeeded, or the
    /// next model of a line-up begins without the failures of those before.
    CircuitClosed {
        /// Configured name of the provider.
        provider: String,
    },
    /// The prompt loop gave up on one provider for this round and moved to
    /// the next candidate in the chain.
    FailedOver {
        /// The provider that was abandoned for this round.
        from: String,
        /// The provider the round was re-dispatched to.
        to: String,
    },
    /// A rate-limited provider served a request from its fallback model
    /// rather than queueing it.
    ModelDegraded {
        /// Configured name of the provider that degraded.
        provider: String,
        /// The model that would ordinarily have served.
        from_model: String,
        /// The model that actually served.
        to_model: String,
        /// How long the API asked us to wait, in seconds.
        retry_after_secs: u64,
    },
}

impl FailoverEvent {
    /// A short, stable label for this variant.
    ///
    /// A fixed vocabulary rather than a rendered message, because it becomes
    /// a metric attribute — see
    /// `record_failover_event`.
    ///
    /// ```rust
    /// use acton_ai::prelude::FailoverEvent;
    ///
    /// let event = FailoverEvent::FailedOver {
    ///     from: "claude".to_string(),
    ///     to: "local".to_string(),
    /// };
    ///
    /// assert_eq!(event.kind(), "failed_over");
    /// // The provider an alert is about is the one that gave up the round,
    /// // not the one that picked it up.
    /// assert_eq!(event.provider(), "claude");
    /// ```
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::CircuitOpened { .. } => "circuit_opened",
            Self::CircuitClosed { .. } => "circuit_closed",
            Self::FailedOver { .. } => "failed_over",
            Self::ModelDegraded { .. } => "model_degraded",
        }
    }

    /// The provider this event is about.
    ///
    /// For [`FailedOver`](Self::FailedOver) that is the provider being left
    /// behind: it is the one whose failure caused the event.
    #[must_use]
    pub fn provider(&self) -> &str {
        match self {
            Self::CircuitOpened { provider, .. }
            | Self::CircuitClosed { provider }
            | Self::ModelDegraded { provider, .. } => provider,
            Self::FailedOver { from, .. } => from,
        }
    }
}

impl std::fmt::Display for FailoverEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CircuitOpened {
                provider,
                consecutive_failures,
                cooldown_secs,
            } => write!(
                f,
                "circuit opened for provider '{provider}' after {consecutive_failures} \
                 consecutive failures; refusing requests for {cooldown_secs}s"
            ),
            Self::CircuitClosed { provider } => write!(
                f,
                "circuit closed for provider '{provider}'; its probe request succeeded"
            ),
            Self::FailedOver { from, to } => {
                write!(f, "failed over from provider '{from}' to '{to}'")
            }
            Self::ModelDegraded {
                provider,
                from_model,
                to_model,
                retry_after_secs,
            } => write!(
                f,
                "provider '{provider}' is rate limited for {retry_after_secs}s; serving from \
                 '{to_model}' instead of '{from_model}'"
            ),
        }
    }
}

/// A caller-supplied [`FailoverEvent`] handler.
///
/// Wrapped because `#[acton_actor]` derives `Debug` on the model that holds
/// it, and a boxed closure has none of its own.
#[derive(Clone, Default)]
pub(crate) struct FailoverCallback(
    pub(crate) Option<std::sync::Arc<dyn Fn(FailoverEvent) + Send + Sync>>,
);

impl std::fmt::Debug for FailoverCallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("FailoverCallback")
            .field(&self.0.is_some())
            .finish()
    }
}

/// Runs a caller's callback for every [`FailoverEvent`] on the broker.
///
/// A whole actor for one closure buys the caller something they cannot get
/// otherwise: broker events are delivered to actors, and the callback has to
/// live somewhere a subscription can reach.
#[acton_actor]
pub(crate) struct FailoverEventListener {
    callback: FailoverCallback,
}

impl FailoverEventListener {
    /// Spawns the listener, subscribed to [`FailoverEvent`] **on the
    /// builder**.
    ///
    /// Register before the first request so even an immediate failover
    /// reaches the listener.
    pub(crate) async fn spawn(
        runtime: &mut ActorRuntime,
        callback: std::sync::Arc<dyn Fn(FailoverEvent) + Send + Sync>,
    ) -> ActorHandle {
        let mut builder =
            runtime.new_actor_with_name::<FailoverEventListener>("failover_listener".to_string());

        builder.model.callback = FailoverCallback(Some(callback));

        // `act_on`, not `mutate_on`: the callback reads the event and touches
        // no state. It is caller code running on the actor's thread, so it
        // must be cheap and must not block.
        builder.act_on::<FailoverEvent>(|actor, envelope| {
            if let Some(ref callback) = actor.model.callback.0 {
                callback(envelope.message().clone());
            }
            Reply::ready()
        });

        builder.handle().subscribe::<FailoverEvent>().await;

        builder.start().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cause_of_a_failure_is_told_without_the_advice() {
        let refused = "the API key was refused; check the key this provider is configured with";
        assert_eq!(cause_of(refused), "the API key was refused");
        assert_eq!(cause_of("the network failed"), "the network failed");
    }

    #[test]
    fn health_reports_the_state_the_breaker_is_in() {
        let now = Instant::now();

        assert_eq!(
            ProviderHealth::from_state(BreakerState::default(), now),
            ProviderHealth::Closed {
                consecutive_failures: 0
            }
        );
        assert_eq!(
            ProviderHealth::from_state(
                BreakerState::Open {
                    until: now + Duration::from_secs(10)
                },
                now
            ),
            ProviderHealth::Open {
                remaining: Duration::from_secs(10)
            }
        );
        assert_eq!(
            ProviderHealth::from_state(BreakerState::Open { until: now }, now),
            ProviderHealth::HalfOpen
        );
    }

    #[test]
    fn only_an_open_circuit_reports_itself_open() {
        let now = Instant::now();

        assert!(ProviderHealth::from_state(
            BreakerState::Open {
                until: now + Duration::from_secs(1)
            },
            now
        )
        .is_open());
        assert!(
            !ProviderHealth::from_state(BreakerState::Open { until: now }, now).is_open(),
            "half-open admits the probe, so it must not read as refusing"
        );
        assert!(!ProviderHealth::from_state(BreakerState::default(), now).is_open());
    }

    #[test]
    fn health_renders_what_it_means() {
        assert_eq!(
            ProviderHealth::Closed {
                consecutive_failures: 0
            }
            .to_string(),
            "healthy"
        );
        assert!(ProviderHealth::Closed {
            consecutive_failures: 3
        }
        .to_string()
        .contains('3'));
        assert!(ProviderHealth::Open {
            remaining: Duration::from_secs(12)
        }
        .to_string()
        .contains("12"));
        assert!(ProviderHealth::HalfOpen.to_string().contains("half-open"));
    }

    #[test]
    fn every_event_reports_a_kind_and_the_provider_it_is_about() {
        let opened = FailoverEvent::CircuitOpened {
            provider: "claude".to_string(),
            consecutive_failures: 5,
            cooldown_secs: 30,
        };
        assert_eq!(opened.kind(), "circuit_opened");
        assert_eq!(opened.provider(), "claude");

        let closed = FailoverEvent::CircuitClosed {
            provider: "claude".to_string(),
        };
        assert_eq!(closed.kind(), "circuit_closed");
        assert_eq!(closed.provider(), "claude");

        let failed_over = FailoverEvent::FailedOver {
            from: "claude".to_string(),
            to: "backup".to_string(),
        };
        assert_eq!(failed_over.kind(), "failed_over");
        assert_eq!(
            failed_over.provider(),
            "claude",
            "the event is about the provider that failed, not the one that rescued it"
        );

        let degraded = FailoverEvent::ModelDegraded {
            provider: "claude".to_string(),
            from_model: "opus".to_string(),
            to_model: "haiku".to_string(),
            retry_after_secs: 7,
        };
        assert_eq!(degraded.kind(), "model_degraded");
        assert_eq!(degraded.provider(), "claude");
    }

    #[test]
    fn events_render_the_whole_story() {
        let opened = FailoverEvent::CircuitOpened {
            provider: "claude".to_string(),
            consecutive_failures: 5,
            cooldown_secs: 30,
        }
        .to_string();
        assert!(opened.contains("claude"), "{opened}");
        assert!(opened.contains('5'), "{opened}");
        assert!(opened.contains("30s"), "{opened}");

        let degraded = FailoverEvent::ModelDegraded {
            provider: "claude".to_string(),
            from_model: "opus".to_string(),
            to_model: "haiku".to_string(),
            retry_after_secs: 7,
        }
        .to_string();
        assert!(degraded.contains("opus"), "{degraded}");
        assert!(
            degraded.contains("haiku"),
            "nobody should learn from a bill that opus became haiku: {degraded}"
        );

        let failed_over = FailoverEvent::FailedOver {
            from: "claude".to_string(),
            to: "backup".to_string(),
        }
        .to_string();
        assert!(failed_over.contains("claude"), "{failed_over}");
        assert!(failed_over.contains("backup"), "{failed_over}");

        assert!(FailoverEvent::CircuitClosed {
            provider: "claude".to_string()
        }
        .to_string()
        .contains("claude"));
    }
}
