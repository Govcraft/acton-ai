//! What one part of the work may use, beside the caps on all of it.

use serde::{Deserialize, Serialize};

use crate::budget::{sum_of, BudgetDecision, Spend};
use crate::ledger::SpendHold;
use crate::room::{CapOn, RoomTaken};

/// What a part of the work may use, such as one task among several, whichever
/// providers it uses.
///
/// Whoever does the work counts what each part used. Everything still counts
/// under the caps of a [`Budget`](crate::Budget) too.
///
/// ```rust
/// use acton_inference_accounting::{Allowance, PricingTable, Spend, Usage};
///
/// let used = |tokens| Usage { input_tokens: tokens, ..Usage::default() };
/// let task = Allowance { microusd: None, tokens: Some(1_000) };
///
/// let spend = Spend::from_usage(&PricingTable::new(), [("local", used(400))]);
/// assert!(task.reached("the task", &spend).is_none());
/// let spend = Spend::from_usage(&PricingTable::new(), [("local", used(1_200))]);
/// assert!(task.reached("the task", &spend).is_some());
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Allowance {
    /// The most it may cost, in micro-USD. `None` for no limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub microusd: Option<u64>,
    /// The most tokens it may use, counted as
    /// [`counted_tokens`](crate::counted_tokens) does. `None` for no limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<u64>,
}

impl Allowance {
    /// Whether there is no limit at all.
    #[must_use]
    pub const fn is_unlimited(&self) -> bool {
        self.microusd.is_none() && self.tokens.is_none()
    }

    /// Whether nothing stops a provider whose usage has no price: there is a
    /// limit in dollars alone.
    #[must_use]
    pub const fn needs_prices(&self) -> bool {
        self.microusd.is_some() && self.tokens.is_none()
    }

    /// Why the next request may not go out, when `spend` has used it up.
    /// `name` is what a person calls the part of the work.
    #[must_use]
    pub fn reached(&self, name: &str, spend: &Spend) -> Option<BudgetDecision> {
        let of = |(cap, limit, spent)| BudgetDecision::AllowanceSpent { cap, limit, spent };
        let mut limits = self.limits(name, spend).into_iter().flatten();
        limits.find(|(_, limit, spent)| spent >= limit).map(of)
    }

    /// The limit that `request` could cross because of others that are
    /// `on_their_way` under the same allowance. See
    /// [`room_taken`](crate::room_taken), which is the same for a budget.
    pub fn room_taken<'a, I>(
        &self,
        name: &str,
        spend: &Spend,
        on_their_way: I,
        request: &SpendHold,
    ) -> Option<RoomTaken>
    where
        I: IntoIterator<Item = &'a SpendHold>,
        I::IntoIter: Clone,
    {
        let others = on_their_way.into_iter();
        let others = others.filter(|other| other.key != request.key);
        let limits = self.limits(name, spend).into_iter().flatten();
        let mut taken = limits.map(|(cap, limit, spent)| {
            let most = match cap {
                CapOn::AllowanceTokens(_) => |hold: &SpendHold| hold.bound_tokens,
                _ => |hold: &SpendHold| hold.bound_microusd,
            };
            RoomTaken {
                cap,
                limit,
                spent,
                on_their_way: others.clone().map(most).fold(0, u64::saturating_add),
                request: most(request),
            }
        });
        taken.find(RoomTaken::is_so)
    }

    /// Each limit there is, with what is spent of it.
    fn limits(&self, name: &str, spend: &Spend) -> [Option<(CapOn, u64, u64)>; 2] {
        let dollars = |limit| {
            let cap = CapOn::AllowanceDollars(name.to_string());
            (cap, limit, spend.total_microusd())
        };
        let tokens = |limit| {
            let cap = CapOn::AllowanceTokens(name.to_string());
            (cap, limit, spend.total_tokens())
        };
        [self.microusd.map(dollars), self.tokens.map(tokens)]
    }
}

impl Spend {
    /// Tokens counted across every provider, priced or not.
    #[must_use]
    pub fn total_tokens(&self) -> u64 {
        sum_of(&self.tokens, |_| true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelPricing, PricingTable, Usage};

    fn hold(key: &str, bound_microusd: u64, bound_tokens: u64) -> SpendHold {
        SpendHold {
            key: key.to_string(),
            provider: key.to_string(),
            model: String::new(),
            bound_microusd,
            bound_tokens,
            placed_at_ms: 0,
        }
    }

    /// A million tokens of a provider that costs a dollar for that, and as
    /// many of one without a price.
    fn spend() -> Spend {
        let mut pricing = PricingTable::new();
        pricing.insert(
            "paid".to_string(),
            ModelPricing::from_dollars_per_mtok(1.0, 1.0),
        );
        let used = Usage {
            input_tokens: 1_000_000,
            ..Usage::default()
        };
        Spend::from_usage(&pricing, [("paid", used), ("local", used)])
    }

    #[test]
    fn it_counts_every_provider_and_both_limits() {
        let allowed = |microusd, tokens| Allowance { microusd, tokens };
        let reached = |allowance: Allowance| allowance.reached("task", &spend());
        assert_eq!(reached(allowed(None, None)), None);
        assert_eq!(reached(allowed(Some(1_000_001), Some(2_000_001))), None);
        assert_eq!(
            reached(allowed(Some(1_000_000), None)),
            Some(BudgetDecision::AllowanceSpent {
                cap: CapOn::AllowanceDollars("task".to_string()),
                limit: 1_000_000,
                spent: 1_000_000,
            })
        );
        assert_eq!(
            reached(allowed(Some(9_000_000), Some(2_000_000))),
            Some(BudgetDecision::AllowanceSpent {
                cap: CapOn::AllowanceTokens("task".to_string()),
                limit: 2_000_000,
                spent: 2_000_000,
            })
        );
    }

    #[test]
    fn only_others_take_the_room() {
        let allowance = Allowance {
            microusd: Some(1_500_000),
            tokens: Some(2_000_100),
        };
        let taken = |others: &[SpendHold], one: &SpendHold| {
            allowance.room_taken("task", &spend(), others, one)
        };
        let (large, small) = (hold("large", 900_000, 90), hold("small", 0, 20));
        assert_eq!(taken(&[], &large), None, "it is alone");
        assert_eq!(taken(std::slice::from_ref(&large), &large), None);
        let dollars = taken(&[hold("one", 1, 0)], &large).expect("no room");
        assert_eq!(dollars.cap, CapOn::AllowanceDollars("task".to_string()));
        let tokens = taken(&[large], &small).expect("no room");
        assert_eq!(tokens.cap, CapOn::AllowanceTokens("task".to_string()));
        assert_eq!((tokens.spent, tokens.on_their_way), (2_000_000, 90));
    }
}
