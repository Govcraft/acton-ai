//! What parts of the work may use, such as a project and each of its tasks.
//!
//! The [`CostAccountant`](super::CostAccountant) keeps them beside the caps
//! on everything, so one actor decides about a request once, whatever it
//! counts under, and a price that changes counts for all of them.
//!
//! A runtime that works for one is told so when it is built. Each of its
//! requests then counts under it, and so does whatever the runtime spends
//! beside its turns, such as a summary.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use acton_reactive::prelude::*;
use tokio::sync::watch;

use super::actor::SpendCarried;
use super::budget::{BudgetDecision, CheckBudget, ReserveBudget, RoomTaken, Spend};
use super::ledger::SpendHold;
use super::pricing::PricingTable;
use super::Allowance;
use crate::messages::UsageReport;
use crate::types::AllowanceId;

/// What a request counts under beside the caps on everything.
#[derive(Clone, Debug, Default)]
pub(crate) struct Under {
    /// The allowances, the smallest part of the work first.
    pub(crate) allowances: Arc<[AllowanceId]>,
    /// Whether its provider is on this machine, and so costs nothing where
    /// it has no price.
    pub(crate) is_here: bool,
}

/// Asks the accountant to count for a part of the work from now on.
#[acton_message]
pub(crate) struct OpenAllowance {
    /// What a person calls that part.
    pub(crate) name: String,
    pub(crate) may_use: Allowance,
    /// What it used before.
    pub(crate) before: SpendCarried,
}

/// Reply to [`OpenAllowance`].
#[acton_message]
pub(crate) struct AllowanceOpened {
    pub(crate) id: AllowanceId,
    /// What it used, as it is at each moment.
    pub(crate) used: watch::Receiver<Used>,
}

impl Request for OpenAllowance {
    type Response = AllowanceOpened;
}

/// Tells the accountant that a part of the work may use something else.
#[acton_message]
pub(crate) struct ChangeAllowance {
    pub(crate) id: AllowanceId,
    /// Counts up with each one that is sent. One that arrives after a later
    /// one is left aside.
    pub(crate) nth: u64,
    pub(crate) may_use: Allowance,
    /// What was used before, or elsewhere. `None` leaves that as it is.
    pub(crate) before: Option<SpendCarried>,
}

/// Asks the accountant to count no longer for a part of the work. Whatever
/// worked for it has stopped by then.
#[acton_message]
pub(crate) struct CloseAllowance {
    pub(crate) id: AllowanceId,
}

/// Reply to [`CloseAllowance`]. `None` when there was no such allowance.
#[acton_message]
pub(crate) struct AllowanceEnded {
    pub(crate) used: Option<Used>,
}

impl Request for CloseAllowance {
    type Response = AllowanceEnded;
}

/// A [`UsageReport`] of a runtime that works under allowances.
#[acton_message]
pub(crate) struct ReportUnder {
    pub(crate) report: UsageReport,
    pub(crate) allowances: Arc<[AllowanceId]>,
}

/// A [`CheckBudget`] of a runtime that can work under allowances.
#[acton_message]
pub(crate) struct CheckUnder(pub(crate) CheckBudget, pub(crate) Under);

impl Request for CheckUnder {
    type Response = BudgetDecision;
}

/// A [`ReserveBudget`] of a runtime that can work under allowances.
#[acton_message]
pub(crate) struct ReserveUnder(pub(crate) ReserveBudget, pub(crate) Under);

impl Request for ReserveUnder {
    type Response = BudgetDecision;
}

/// What a part of the work used.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Used {
    /// What it used since it was opened, by provider.
    pub(crate) here: SpendCarried,
    /// What all of it costs, in micro-USD, as far as there are prices.
    pub(crate) microusd: u64,
    /// The tokens of all of it.
    pub(crate) tokens: u64,
    /// Whether some of it has no price.
    pub(crate) is_unpriced: bool,
    /// Whether some of it is an estimate.
    pub(crate) is_estimated: bool,
}

#[derive(Clone, Debug)]
struct Open {
    name: String,
    /// The last [`ChangeAllowance`] that counted.
    nth: u64,
    may_use: Allowance,
    before: SpendCarried,
    here: SpendCarried,
    /// The most that each of its requests on their way can cost, by key.
    on_their_way: BTreeMap<String, SpendHold>,
    used: watch::Sender<Used>,
}

impl Open {
    fn spend(&self, pricing: &PricingTable) -> Spend {
        spend_of([&self.before, &self.here], pricing)
    }
}

fn spend_of<'a>(used: impl IntoIterator<Item = &'a SpendCarried>, pricing: &PricingTable) -> Spend {
    let used = used.into_iter().flat_map(|used| &used.providers);
    Spend::from_usage(pricing, used.map(|(name, usage)| (name.as_str(), *usage)))
}

impl Used {
    /// What `carried` comes to at these prices.
    pub(crate) fn of(carried: &SpendCarried, pricing: &PricingTable) -> Self {
        Self::from(&spend_of([carried], pricing), carried.estimated)
    }

    fn from(spend: &Spend, is_estimated: bool) -> Self {
        Self {
            here: SpendCarried::default(),
            microusd: spend.total_microusd(),
            tokens: spend.total_tokens(),
            is_unpriced: !spend.unpriced().is_empty(),
            is_estimated,
        }
    }
}

/// Every allowance the accountant counts for.
#[derive(Clone, Debug, Default)]
pub(super) struct Allowances(HashMap<AllowanceId, Open>);

impl Allowances {
    pub(super) fn open(&mut self, new: &OpenAllowance, pricing: &PricingTable) -> AllowanceOpened {
        let id = AllowanceId::new();
        let (feed, used) = watch::channel(Used::default());
        let open = Open {
            name: new.name.clone(),
            nth: 0,
            may_use: new.may_use,
            before: new.before.clone(),
            here: SpendCarried::default(),
            on_their_way: BTreeMap::new(),
            used: feed,
        };
        self.0.insert(id.clone(), open);
        self.publish(pricing);
        AllowanceOpened { id, used }
    }

    pub(super) fn change(&mut self, to: &ChangeAllowance) {
        let Some(open) = self.0.get_mut(&to.id) else {
            return tracing::debug!(id = %to.id, "an allowance changed after it was closed");
        };
        if to.nth <= open.nth {
            return;
        }
        open.nth = to.nth;
        open.may_use = to.may_use;
        if let Some(before) = &to.before {
            open.before.clone_from(before);
        }
    }

    pub(super) fn close(&mut self, id: &AllowanceId) -> Option<Used> {
        self.0.remove(id).map(|open| open.used.borrow().clone())
    }

    /// Counts what a request used under each of `allowances`.
    pub(super) fn count(&mut self, report: &UsageReport, allowances: &[AllowanceId]) {
        for id in allowances {
            let Some(open) = self.0.get_mut(id) else {
                tracing::warn!(%id, "a request was reported after its allowance was closed");
                continue;
            };
            let provider = report.provider.clone();
            *open.here.providers.entry(provider).or_default() += report.usage;
            open.here.estimated |= report.estimated;
        }
    }

    /// Forgets a request that is over.
    pub(super) fn over(&mut self, key: &str) {
        for open in self.0.values_mut() {
            open.on_their_way.remove(key);
        }
    }

    /// Notes the most that a request can cost, which may go out.
    pub(super) fn set_aside(&mut self, hold: &SpendHold, under: &Under) {
        for id in &*under.allowances {
            if let Some(open) = self.0.get_mut(id) {
                open.on_their_way.insert(hold.key.clone(), hold.clone());
            }
        }
    }

    /// Whether what a request to `provider` counts under is used up.
    pub(super) fn check(
        &self,
        provider: &str,
        under: &Under,
        pricing: &PricingTable,
    ) -> BudgetDecision {
        for id in &*under.allowances {
            let Some(open) = self.0.get(id) else {
                return BudgetDecision::AllowanceClosed;
            };
            let is_blind = open.may_use.needs_prices() && pricing.get(provider).is_none();
            if is_blind && !under.is_here {
                return BudgetDecision::AllowanceNeedsPrice {
                    allowance: open.name.clone(),
                    provider: provider.to_string(),
                };
            }
            if open.may_use.is_unlimited() {
                continue;
            }
            if let Some(reached) = open.may_use.reached(&open.name, &open.spend(pricing)) {
                return reached;
            }
        }
        BudgetDecision::Allowed
    }

    /// The first limit that `hold` could cross beside the requests on their
    /// way and those `ahead` of it in the queue.
    pub(super) fn room_taken(
        &self,
        hold: &SpendHold,
        under: &Under,
        ahead: &[(&SpendHold, &Under)],
        pricing: &PricingTable,
    ) -> Option<RoomTaken> {
        let open = under.allowances.iter();
        let mut open = open.filter_map(|id| Some((id, self.0.get(id)?)));
        open.find_map(|(id, open)| {
            if open.may_use.is_unlimited() {
                return None;
            }
            let ahead = ahead.iter();
            let ahead = ahead.filter(|(_, under)| under.allowances.contains(id));
            let others = open
                .on_their_way
                .values()
                .chain(ahead.map(|(hold, _)| *hold));
            let spend = open.spend(pricing);
            open.may_use.room_taken(&open.name, &spend, others, hold)
        })
    }

    /// Says what each used, where that is different now.
    pub(super) fn publish(&self, pricing: &PricingTable) {
        for open in self.0.values() {
            let is_estimated = open.before.estimated || open.here.estimated;
            let used = Used {
                here: open.here.clone(),
                ..Used::from(&open.spend(pricing), is_estimated)
            };
            open.used.send_if_modified(|was| {
                let is_new = *was != used;
                *was = used;
                is_new
            });
        }
    }
}
