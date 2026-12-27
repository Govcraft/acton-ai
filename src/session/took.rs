//! What an answer took: the receipt its row is shown and saved with.
//!
//! The figures are the runtime's own. Tokens are what the provider reported,
//! dollars are what the setup's prices make of them, and where the caps stand
//! is what the accountant has counted, which is what it refuses the next
//! request by. Nothing is added up here.

use super::note::{AnsweredBy, Bill, Cost, Dollars, Receipt, Sent, TokenCap};
use crate::accounting::{UsageSnapshot, CHATGPT_SIGN_IN};
use crate::clock::EventTime;
use crate::facade::ActonAI;
use crate::messages::Usage;
use std::time::Duration;

/// How long an answer took. A clock that was set back meanwhile makes it
/// nothing.
pub(super) fn between(asked: EventTime, ended: EventTime) -> Duration {
    (ended.as_utc() - asked.as_utc())
        .to_std()
        .unwrap_or_default()
}

/// The receipt of an answer that used this much, before anybody was asked
/// where the caps stand.
pub(super) fn receipt(
    ai: &ActonAI,
    by: Option<&AnsweredBy>,
    usage: &Usage,
    elapsed: Duration,
) -> Receipt {
    Receipt {
        elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
        // What a prompt cache served, and what was written into one, are
        // counted apart from the rest of what was sent.
        input_tokens: usage
            .input_tokens
            .saturating_add(usage.cache_read_tokens)
            .saturating_add(usage.cache_creation_tokens),
        cached_tokens: usage.cache_read_tokens,
        output_tokens: usage.output_tokens,
        cap: None,
        bill: Bill::of(by.map_or(Cost::NotShown, |by| cost(ai, by, usage)), None),
    }
}

/// What the answer cost at the prices in force.
///
/// Where the setup names others to try when a provider cannot answer,
/// nothing is said: whose prices count is then not known here.
fn cost(ai: &ActonAI, by: &AnsweredBy, usage: &Usage) -> Cost {
    if ai.provider_failover(&by.provider).is_some() {
        return Cost::NotShown;
    }
    let priced = ai.pricing().cost_for(&by.provider, usage);
    match (priced, &by.place) {
        // A usage of nothing at all means that none was reported.
        (Some(_), _) if usage.is_empty() => Cost::NotReported,
        (Some(cost), _) => Cost::Micros(cost.total_microusd),
        (None, Sent::Host(_)) => Cost::NoPrice,
        (None, _) => Cost::NotShown,
    }
}

/// The same receipt, with where the caps stand that hold for the provider
/// that answered.
pub(super) fn against(
    receipt: Receipt,
    by: Option<&AnsweredBy>,
    counted: &UsageSnapshot,
) -> Receipt {
    let Some(by) = by else { return receipt };
    Receipt {
        cap: token_cap(by, counted),
        bill: Bill::of(receipt.bill.cost, dollars(by, counted)),
        ..receipt
    }
}

/// The cap in tokens that refuses the provider first.
fn token_cap(by: &AnsweredBy, counted: &UsageSnapshot) -> Option<TokenCap> {
    let budget = counted.budget.as_ref()?;
    let own = budget.nearest_token_cap(&by.provider).map(|nearest| {
        let cap = TokenCap::exact(nearest.status.spent_tokens, nearest.status.limit_tokens);
        // A cap that counts others as well is as exact as all of them are.
        let guessed = if nearest.counts_others {
            counted.estimated_requests > 0
        } else {
            let provider = counted.providers.get(nearest.provider);
            provider.is_some_and(|provider| provider.estimated_requests > 0)
        };
        let cap = if guessed || counted.carried.estimated {
            cap.about()
        } else {
            cap
        };
        if nearest.counts_others {
            cap.of_the_whole_provider()
        } else {
            cap
        }
    });
    let sign_in = budget
        .shared_tokens
        .get(CHATGPT_SIGN_IN)
        .filter(|_| by.place == Sent::ChatGptPlan)
        .map(|status| {
            let cap = TokenCap::exact(status.spent_tokens, status.limit_tokens);
            let cap = cap.of_the_whole_sign_in();
            if counted.estimated_requests > 0 || counted.carried.estimated {
                cap.about()
            } else {
                cap
            }
        });
    own.into_iter().chain(sign_in).min_by_key(|cap| cap.left())
}

/// The dollars against the cap that refuses the provider first.
fn dollars(by: &AnsweredBy, counted: &UsageSnapshot) -> Option<Dollars> {
    let spend = counted.spend_on(&by.provider)?;
    let mut dollars = Dollars::exact(spend.spent_microusd, spend.cap_microusd);
    if spend.estimated {
        dollars = dollars.about();
    }
    if spend.unpriced {
        dollars = dollars.partly();
    }
    if spend.one_provider {
        dollars = dollars.of_one_provider();
    }
    Some(dollars)
}
