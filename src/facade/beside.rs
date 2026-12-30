//! A runtime that works beside another one of the same process.
//!
//! Tools, their folder and their sandbox belong to a runtime, so an
//! application that works in several folders at once has a runtime for each.
//! What a person set for all of their work must not count once for each of
//! them: the spend cap, a provider's rate limit, its circuit breaker, the
//! sign-in and the audit trail are there once. One runtime has them, and the
//! others are launched [`beside`](ActonAIBuilder::beside) it.
//!
//! Nothing is copied. Each of these belongs to an actor of the first
//! runtime, and the others are given its handle.

use super::registry::LendOutages;
use super::{ActonAI, ActonAIBuilder, CheckpointRuntime, SharedSpend};
use crate::accounting::actor::{CountModel, ModelCounted};
use crate::audit::AuditConfig;
use crate::error::ActonAIError;
use crate::llm::outages::ShareOutages;
use acton_reactive::prelude::*;

/// What a runtime takes from the one it works beside when it starts its own
/// actors, which a builder has no setting for.
#[derive(Default)]
pub(super) struct Taken {
    /// The writer of the trail, and the settings it was started with.
    pub(super) audit: Option<(ActorHandle, AuditConfig)>,
    pub(super) checkpoint: Option<CheckpointRuntime>,
}

impl ActonAIBuilder {
    /// Launches a runtime that works beside `other`, as one application.
    ///
    /// For an application that needs several runtimes at once, such as one
    /// for each folder it works in, since tools, their folder and their
    /// sandbox belong to a runtime. Launch one runtime that lasts as long as
    /// the application, and each of the others beside it from the same
    /// configuration. Then these are there once for all of them:
    ///
    /// - **The books and the budget**, as with [`spend_on`](Self::spend_on),
    ///   and the prices. A provider that `other` does not have is counted
    ///   there too. The launch fails if a cap in dollars would not see what
    ///   it spends.
    /// - **Rate limits.** `requests_per_minute` is what a provider allows a
    ///   key, however many runtimes use it.
    /// - **Circuit breakers.** When a provider fails too often in a row, all
    ///   of the runtimes leave it alone. That it opened or closed is
    ///   broadcast by the runtime that keeps the books.
    /// - **The ChatGPT sign-in**, when `other` has one.
    /// - **The audit trail and the checkpoint store**, when `other` has
    ///   them. Turns that an earlier process left behind are settled once,
    ///   by `other`.
    ///
    /// The introspection socket stays `other`'s, and telemetry goes where
    /// `other`'s goes. What `other` lacks is set up here as usual, and so is
    /// everything set on this builder in code: an [`audit`](Self::audit) of
    /// its own keeps a trail of its own. Only a [`budget`](Self::budget) set
    /// here fails the launch when `other` keeps books, since the cap is
    /// `other`'s then and this one would hold nothing.
    ///
    /// Settings that are changed while the runtimes run are each runtime's
    /// own.
    ///
    /// The cap holds for requests that several of the runtimes send at the
    /// same moment as it does for one runtime's own. With a
    /// [ledger](crate::accounting::Budget::ledger) the most a request can
    /// cost is set aside before it is sent, so together they are not let
    /// past the cap. Without one, a request is refused once the cap is
    /// reached, and those on their way by then are let finish.
    ///
    /// `other` must outlive this runtime. Shutting this one down leaves
    /// everything it shares open. When `other` is shut down first, nobody
    /// counts any more. Where a cap holds, or the configuration can set one,
    /// this one's next request then fails before it is sent, also in a turn
    /// that is going. So does one that needs `other`'s sign-in. A request on
    /// its way by then ends as usual, and a ledger is charged the most it
    /// could cost.
    ///
    /// ```rust,ignore
    /// let config = acton_ai::config::load()?;
    /// // No tools: it holds what the others share.
    /// let home = ActonAI::builder()
    ///     .apply_config(config.clone())?
    ///     .launch()
    ///     .await?;
    /// let site = ActonAI::builder()
    ///     .apply_config(config.clone())?
    ///     .workspace("/srv/checkouts/site")
    ///     .with_builtins()
    ///     .beside(&home)
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn beside(mut self, other: &ActonAI) -> Self {
        self.beside = Some(other.clone());
        self
    }

    /// Takes from `other` what both have once. What was set on this builder
    /// in code stays as it is.
    pub(super) async fn take_from(&mut self, other: &ActonAI) -> Result<Taken, ActonAIError> {
        if other.is_shutdown() {
            return Err(has_stopped("it was shut down"));
        }
        if self.shared_spend.is_none() {
            self.shared_spend = SharedSpend::of(other);
            if self.shared_spend.is_some() {
                if self.budget.is_some() {
                    return Err(ActonAIError::configuration(
                        "budget",
                        "a runtime launched beside another one spends on that one's budget, so \
                         a budget of its own would not hold: set it on the other one",
                    ));
                }
                self.price_as_in(other);
                self.count_on_the_books_of(other).await?;
            }
        }
        if self.shared_limits.is_none() {
            self.shared_limits = Some(other.inner.registry.clone());
        }
        if self.share_outages.is_none() {
            let lent = other.inner.registry.ask(LendOutages).await;
            let lent = lent.map_err(|error| has_stopped(&error.to_string()))?;
            self.share_outages = Some(ShareOutages::With(lent.0));
        }
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        if self.chatgpt_service.is_none() {
            self.chatgpt_service = other.chatgpt().cloned();
        }
        if other.inner.introspection.is_some() {
            self.introspection_file = None;
        }
        #[cfg(feature = "otel")]
        if self.telemetry.is_none() && other.inner.telemetry.is_some() {
            self.telemetry_file = None;
            self.telemetry = Some(super::TelemetrySetup::Globals);
        }
        Ok(Taken {
            audit: other
                .audit()
                .filter(|_| self.audit.is_none())
                .map(|(log, config)| (log.clone(), config.clone())),
            checkpoint: (other.inner.checkpoint.as_ref())
                .filter(|_| self.checkpoint.is_none())
                .cloned(),
        })
    }

    /// Gives each provider that `other` has the price in force there, or
    /// none where `other` has none: that is what its requests are counted
    /// at.
    fn price_as_in(&mut self, other: &ActonAI) {
        let prices = other.pricing();
        for name in other.provider_names() {
            if !self.providers.contains_key(&name) {
                continue;
            }
            if let Some(price) = prices.get(&name) {
                self.pricing.insert(name, *price);
            } else {
                self.pricing.remove(&name);
            }
        }
    }

    /// Has `other`'s accountant count the providers that `other` does not
    /// have, or says which one it can't.
    async fn count_on_the_books_of(&self, other: &ActonAI) -> Result<(), ActonAIError> {
        let Some(shared) = &self.shared_spend else {
            return Ok(());
        };
        let known: std::collections::HashSet<String> = other.provider_names().collect();
        let mut new: Vec<_> = self
            .providers
            .iter()
            .filter(|(name, _)| !known.contains(name.as_str()))
            .collect();
        // In one order, so that a launch that fails says the same each time.
        new.sort_unstable_by_key(|(name, _)| *name);
        for (name, config) in new {
            let count = CountModel {
                name: name.clone(),
                entry: self.services.get(name).unwrap_or(name).clone(),
                price: self.pricing.get(name).copied(),
                on_sign_in: config.provider_type.is_chatgpt_plan(),
                output_limit: u64::from(config.max_tokens),
            };
            let counted: ModelCounted = (shared.accountant.ask(count).await)
                .map_err(|error| has_stopped(&error.to_string()))?;
            if let Some(why) = counted.refused {
                return Err(ActonAIError::configuration(
                    format!("providers.{name}"),
                    why,
                ));
            }
        }
        Ok(())
    }
}

fn has_stopped(why: &str) -> ActonAIError {
    ActonAIError::launch_failed(format!(
        "the runtime this one is launched beside does not answer: {why}"
    ))
}
