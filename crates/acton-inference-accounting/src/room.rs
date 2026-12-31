//! Whether a request fits under the caps beside others that are still on
//! their way.
//!
//! What a request costs is known when it has ended. Until then the most it
//! can cost is held against the caps, so that several requests sent at the
//! same moment do not each see the same room as free.

use crate::budget::{BudgetConfig, BudgetScope, Spend};
use crate::ledger::SpendHold;

/// The cap a figure is about, which also says what it is counted in.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CapOn {
    /// A cap in dollars. Its figures are in micro-USD.
    Dollars(BudgetScope),
    /// A cap in tokens on this provider.
    Tokens(String),
    /// The cap of this name, in tokens, that several providers share.
    SharedTokens(String),
    /// The limit in dollars of the [`Allowance`](crate::Allowance) of this
    /// name. Its figures are in micro-USD.
    AllowanceDollars(String),
    /// The limit in tokens of the [`Allowance`](crate::Allowance) of this
    /// name.
    AllowanceTokens(String),
}

/// Why a request does not fit beside others: they could use up what is left
/// under a cap before it is known what they cost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoomTaken {
    /// The cap it does not fit under.
    pub cap: CapOn,
    /// The cap itself.
    pub limit: u64,
    /// What is spent under it so far.
    pub spent: u64,
    /// The most that the requests on their way can use of it.
    pub on_their_way: u64,
    /// The most that this request can use of it.
    pub request: u64,
}

impl RoomTaken {
    /// Whether the others are the reason that the request could cross the
    /// cap. One that is alone is never refused for its own size, and one that
    /// costs nothing under the cap is never refused for theirs.
    pub(crate) fn is_so(&self) -> bool {
        let most = self
            .spent
            .saturating_add(self.on_their_way)
            .saturating_add(self.request);
        self.on_their_way > 0 && self.request > 0 && most > self.limit
    }
}

/// The first cap that `request` could cross because of the requests in
/// `on_their_way`, or `None` when it may go out.
///
/// Pure, and only about the others: whether a cap is reached already is for
/// [`decide`](crate::decide) to say, which this follows in the order of the
/// caps. `request` itself may be among `on_their_way` and does not count
/// against itself.
///
/// ```rust
/// use acton_inference_accounting::{room_taken, Budget, Spend, SpendHold};
///
/// let hold = |key: &str| SpendHold {
///     key: key.to_string(),
///     provider: "claude".to_string(),
///     model: "sonnet".to_string(),
///     bound_microusd: 700_000,
///     bound_tokens: 50_000,
///     placed_at_ms: 0,
/// };
/// let caps = Budget::usd(1.00).to_config().unwrap();
/// let (first, second) = (hold("first"), hold("second"));
///
/// assert!(room_taken(&caps, &Spend::default(), [], &first).is_none());
/// let taken = room_taken(&caps, &Spend::default(), [&first], &second).unwrap();
/// assert_eq!(taken.on_their_way, 700_000);
/// ```
pub fn room_taken<'a, I>(
    config: &BudgetConfig,
    spend: &Spend,
    on_their_way: I,
    request: &SpendHold,
) -> Option<RoomTaken>
where
    I: IntoIterator<Item = &'a SpendHold>,
    I::IntoIter: Clone,
{
    let others = on_their_way
        .into_iter()
        .filter(|other| other.key != request.key);
    let held = |most: fn(&SpendHold) -> u64, counts: &dyn Fn(&str) -> bool| {
        others
            .clone()
            .filter(|other| counts(&other.provider))
            .map(most)
            .fold(0, u64::saturating_add)
    };
    let dollars = |hold: &SpendHold| hold.bound_microusd;
    let tokens = |hold: &SpendHold| hold.bound_tokens;

    let on_tokens = config
        .token_caps_on(&request.provider)
        .map(|(name, limit)| RoomTaken {
            cap: CapOn::Tokens(name.to_string()),
            limit,
            spent: spend.tokens_against(config, name),
            on_their_way: held(tokens, &|provider| config.counts(name, provider)),
            request: request.bound_tokens,
        });
    let on_shared = config
        .shared_token_caps()
        .filter(|(_, cap)| config.shares(cap, &request.provider))
        .map(|(name, cap)| RoomTaken {
            cap: CapOn::SharedTokens(name.to_string()),
            limit: cap.limit_tokens(),
            spent: spend.tokens_under(config, cap),
            on_their_way: held(tokens, &|provider| config.shares(cap, provider)),
            request: request.bound_tokens,
        });
    let on_dollars = config
        .dollar_caps_on(&request.provider)
        .map(|(name, limit)| RoomTaken {
            cap: CapOn::Dollars(BudgetScope::Provider(name.to_string())),
            limit,
            spent: spend.microusd_against(config, name),
            on_their_way: held(dollars, &|provider| config.counts(name, provider)),
            request: request.bound_microusd,
        });
    let on_total = config.total_microusd().map(|limit| RoomTaken {
        cap: CapOn::Dollars(BudgetScope::Total),
        limit,
        spent: spend.total_microusd(),
        on_their_way: held(dollars, &|_| true),
        request: request.bound_microusd,
    });
    on_tokens
        .chain(on_shared)
        .chain(on_dollars)
        .chain(on_total)
        .find(RoomTaken::is_so)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Budget, PricingTable};
    use acton_llm::Usage;

    fn hold(key: &str, provider: &str, bound_microusd: u64, bound_tokens: u64) -> SpendHold {
        SpendHold {
            key: key.to_string(),
            provider: provider.to_string(),
            model: "m".to_string(),
            bound_microusd,
            bound_tokens,
            placed_at_ms: 0,
        }
    }

    fn caps(budget: Budget) -> BudgetConfig {
        budget.to_config().expect("a valid budget")
    }

    /// What was spent, as (provider, tokens), at no price.
    fn used(tokens: &[(&str, u64)]) -> Spend {
        let usage = tokens.iter().map(|(name, input_tokens)| {
            let usage = Usage {
                input_tokens: *input_tokens,
                ..Usage::default()
            };
            (*name, usage)
        });
        Spend::from_usage(&PricingTable::new(), usage)
    }

    #[test]
    fn a_request_that_is_alone_may_be_larger_than_the_cap() {
        let caps = caps(Budget::usd(0.01).provider_tokens("claude", 10));
        let one = hold("one", "claude", 5_000_000, 90_000);
        assert_eq!(room_taken(&caps, &used(&[]), [], &one), None);
        assert_eq!(
            room_taken(&caps, &used(&[]), [&one], &one),
            None,
            "it does not count against itself"
        );
    }

    #[test]
    fn two_that_fit_together_may_both_go() {
        let caps = caps(Budget::usd(1.00));
        let (one, two) = (hold("1", "a", 500_000, 0), hold("2", "b", 500_000, 0));
        assert_eq!(room_taken(&caps, &used(&[]), [&one], &two), None);
        let three = hold("3", "a", 1, 0);
        assert_eq!(
            room_taken(&caps, &used(&[]), [&one, &two], &three),
            Some(RoomTaken {
                cap: CapOn::Dollars(BudgetScope::Total),
                limit: 1_000_000,
                spent: 0,
                on_their_way: 1_000_000,
                request: 1,
            })
        );
    }

    #[test]
    fn a_provider_s_cap_counts_only_what_goes_to_it() {
        let caps = caps(Budget::for_provider("a", 1.00));
        let (to_a, to_b) = (hold("1", "a", 900_000, 0), hold("2", "b", 900_000, 0));
        let next = |provider| hold("3", provider, 900_000, 0);
        assert_eq!(room_taken(&caps, &used(&[]), [&to_b], &next("a")), None);
        assert_eq!(room_taken(&caps, &used(&[]), [&to_a], &next("b")), None);
        let taken = room_taken(&caps, &used(&[]), [&to_a, &to_b], &next("a")).expect("no room");
        assert_eq!(
            taken.cap,
            CapOn::Dollars(BudgetScope::Provider("a".to_string()))
        );
        assert_eq!(taken.on_their_way, 900_000);
    }

    #[test]
    fn a_further_model_counts_under_its_provider_s_cap() {
        let service = ("a-small".to_string(), "a".to_string());
        let caps = caps(Budget::for_provider_tokens("a", 100)).with_services([service]);
        let (small, main) = (hold("1", "a-small", 0, 60), hold("2", "a", 0, 60));
        let taken = room_taken(&caps, &used(&[("a-small", 5)]), [&small], &main).expect("no room");
        assert_eq!(
            taken,
            RoomTaken {
                cap: CapOn::Tokens("a".to_string()),
                limit: 100,
                spent: 5,
                on_their_way: 60,
                request: 60,
            }
        );
    }

    #[test]
    fn a_shared_cap_counts_everyone_who_shares_it() {
        let sharing = ["plan".to_string(), "plan-2".to_string()];
        let caps = caps(Budget::for_shared_tokens("sign-in", sharing, 100));
        let (one, two) = (hold("1", "plan", 0, 60), hold("2", "plan-2", 0, 60));
        let taken = room_taken(&caps, &used(&[]), [&one], &two).expect("no room");
        assert_eq!(taken.cap, CapOn::SharedTokens("sign-in".to_string()));
        let other = hold("3", "claude", 0, 60);
        assert_eq!(room_taken(&caps, &used(&[]), [&one], &other), None);
    }

    #[test]
    fn a_request_without_a_price_is_not_refused_for_what_others_cost() {
        let caps = caps(Budget::usd(1.00).allow_unpriced());
        let (paid, local) = (hold("1", "a", 2_000_000, 0), hold("2", "local", 0, 500));
        assert_eq!(room_taken(&caps, &used(&[]), [&paid], &local), None);
        assert_eq!(room_taken(&caps, &used(&[]), [&local], &paid), None);
    }
}
