//! A runtime that works beside another one of the same process.
//!
//! Tools, their folder and their sandbox belong to a runtime, so an
//! application that works in several folders at once has a runtime for each.
//! What a person set for all of their work must not count once for each of
//! them: the settings, the spend cap, a provider's rate limit, its circuit
//! breaker, the sign-in and the audit trail are there once. One runtime has
//! them, and the others are launched [`beside`](ActonAIBuilder::beside) it.
//!
//! Nothing is copied. Each of these belongs to an actor of the first
//! runtime, and the others are given its handle.

use super::registry::LendOutages;
use super::{ActonAI, ActonAIBuilder, CheckpointRuntime, SharedSpend};
use crate::accounting::actor::{CountModel, ModelCounted, PriceOf};
use crate::accounting::prices;
use crate::accounting::PricingTable;
use crate::audit::AuditConfig;
use crate::config::keeper::{mode_in, ConfigNow, Join, Joined, Kept, ReadConfig};
use crate::config::ApprovalMode;
use crate::error::ActonAIError;
use crate::llm::outages::ShareOutages;
use crate::types::AllowanceId;
use acton_reactive::prelude::*;
use std::sync::Arc;

/// What a runtime takes from the one it works beside when it starts its own
/// actors, which a builder has no setting for.
#[derive(Default)]
pub(super) struct Taken {
    /// The writer of the trail, and the settings it was started with.
    pub(super) audit: Option<(ActorHandle, AuditConfig)>,
    pub(super) checkpoint: Option<CheckpointRuntime>,
    /// The keeper of the settings, which this runtime goes by as well.
    pub(super) settings: Option<ActorHandle>,
    /// Whether those settings name the approval mode `deny`. The desk hears
    /// of the mode when it runs. What is settled before that needs to know.
    pub(super) refuses: bool,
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
    /// - **The settings.** One that is changed through any of the runtimes is
    ///   changed for all of them, and [`ConfigChanged`] is broadcast in each.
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
    /// What was changed in `other` since the configuration was read counts
    /// here from the launch on. Where the two configurations differ, `other`'s
    /// value is the one in force. A provider that only this one has is added
    /// to the settings, and stays there when this runtime is shut down. What
    /// code sets on this builder stays as it is, and a setting that a runtime
    /// takes only when it starts is the one it was launched with.
    ///
    /// The approval mode is the exception: a launch never loosens one. This
    /// runtime rules by the stricter of its own, from its configuration or
    /// from code, and the one in the settings. Its own counts for no other
    /// runtime, also where the settings name none. A mode that a person sets
    /// later, through any of the runtimes, is the mode of all of them, also
    /// of one that has its mode from code. Their word is asked for if it
    /// loosens any. What the settings list is the shared one:
    /// [`Approvals::mode`](crate::approval::desk::Approvals::mode) says which
    /// one a runtime rules by.
    ///
    /// The cap holds for requests that several of the runtimes send at the
    /// same moment as it does for one runtime's own: one is refused with
    /// [`OthersOnTheirWay`](crate::error::ActonAIErrorKind::OthersOnTheirWay)
    /// while those of the others together with it could cross the cap. A
    /// runtime that is shut down gives back the room its requests took.
    ///
    /// `other` must outlive this runtime. Shutting this one down leaves
    /// everything it shares open. When `other` is shut down first, nobody
    /// counts any more, and settings can be neither read nor changed. Where a
    /// cap holds, or the configuration can set one, this one's next request
    /// then fails before it is sent, also in a turn that is going. So does one
    /// that needs `other`'s sign-in. A request on its way by then ends as
    /// usual, and a ledger is charged the most it could cost.
    ///
    /// ```rust,ignore
    /// let config = acton_ai::config::load()?;
    /// // No tools: it holds what the others share.
    /// let home = ActonAI::builder()
    ///     .safe_start(config.clone(), SafeStart::to_share())?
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
    ///
    /// [`ConfigChanged`]: crate::config::ConfigChanged
    #[must_use]
    pub fn beside(mut self, other: &ActonAI) -> Self {
        self.beside = Some(other.clone());
        self
    }

    /// Has every request of this runtime count under `allowances` too: it
    /// works for a part of the work alone. The accountant of the runtime it is
    /// launched [`beside`](Self::beside) has them open. The smallest part
    /// comes first.
    pub(crate) fn working_for(mut self, allowances: Vec<AllowanceId>) -> Self {
        self.works_for = allowances;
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
            if let Some(shared) = &mut self.shared_spend {
                let above = shared.allowances.iter().cloned();
                shared.allowances = self.works_for.drain(..).chain(above).collect();
                if self.budget.is_some() {
                    return Err(ActonAIError::configuration(
                        "budget",
                        "a runtime launched beside another one spends on that one's budget, so \
                         a budget of its own would not hold: set it on the other one",
                    ));
                }
                let own = self.price_as_in(other);
                self.count_on_the_books_of(other, &own).await?;
                // The prices that move are the ones that move there.
                let own = (other.inner.own_prices.as_ref()).map(|_| own);
                if let Some(shared) = &mut self.shared_spend {
                    shared.own_prices = own;
                }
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
        let settings = other.inner.config_keeper.clone();
        let now: ConfigNow =
            (settings.ask(ReadConfig).await).map_err(|error| has_stopped(&error.to_string()))?;
        Ok(Taken {
            refuses: mode_in(&now.config) == Some(ApprovalMode::Deny),
            audit: other
                .audit()
                .filter(|_| self.audit.is_none())
                .map(|(log, config)| (log.clone(), config.clone())),
            checkpoint: (other.inner.checkpoint.as_ref())
                .filter(|_| self.checkpoint.is_none())
                .cloned(),
            settings: Some(settings),
        })
    }

    /// Gives each provider that `other` has the price in force there, or
    /// none where `other` has none: that is what its requests are counted
    /// at. Returns the prices that no configuration moves: the ones set in
    /// code there, and here for a provider that only this runtime has.
    fn price_as_in(&mut self, other: &ActonAI) -> PricingTable {
        let known: Vec<String> = other.provider_names().collect();
        let new = self.providers.keys().filter(|name| !known.contains(name));
        let config = self.config_kept.shown.clone().expanded();
        let mut own = prices::of_program(&self.pricing, &config, new);
        let there = other.pricing();
        for name in known {
            if !self.providers.contains_key(&name) {
                continue;
            }
            let set_in_code = other.inner.own_prices.as_ref();
            if let Some(price) = set_in_code.and_then(|own| own.get(&name)) {
                own.insert(name.clone(), *price);
            }
            if let Some(price) = there.get(&name) {
                self.pricing.insert(name, *price);
            } else {
                self.pricing.remove(&name);
            }
        }
        own
    }

    /// Has `other`'s accountant count the providers that `other` does not
    /// have, or says which one it can't. `own` holds the prices that were
    /// set in code.
    async fn count_on_the_books_of(
        &self,
        other: &ActonAI,
        own: &PricingTable,
    ) -> Result<(), ActonAIError> {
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
                price: match own.get(name) {
                    Some(price) => PriceOf::Program(*price),
                    None => PriceOf::Beside(self.pricing.get(name).copied()),
                },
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

/// Has a runtime go by the settings `keeper` keeps, from the ones it was
/// launched with, which `kept` holds.
pub(super) async fn go_by(
    keeper: &ActorHandle,
    broker: BrokerRef,
    kept: Kept,
) -> Result<(), ActonAIError> {
    let join = Join {
        broker,
        kept: Arc::new(kept),
    };
    let joined: Joined =
        (keeper.ask(join).await).map_err(|error| has_stopped(&error.to_string()))?;
    match joined.refused {
        Some(why) => Err(ActonAIError::configuration("settings", why)),
        None => Ok(()),
    }
}

fn has_stopped(why: &str) -> ActonAIError {
    ActonAIError::launch_failed(format!(
        "the runtime this one is launched beside does not answer: {why}"
    ))
}
