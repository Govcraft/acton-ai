//! What an answer took: the receipt its row is shown and saved with.
//!
//! The figures are the runtime's own. Tokens are what the provider reported,
//! dollars are what the setup's prices make of them, and where the caps stand
//! is what the accountant has counted, which is what it refuses the next
//! request by. Only where another provider may have answered are the costs of
//! a turn's requests added up here, from its record.

use super::note::{AnsweredBy, Bill, Cost, Dollars, Receipt, Sent, TokenCap};
use crate::accounting::{UsageSnapshot, CHATGPT_SIGN_IN};
use crate::clock::EventTime;
use crate::facade::ActonAI;
use crate::messages::Usage;
use crate::record::RoundRecord;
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
/// [`from_the_record`] knows it.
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

/// The same receipt, with what `requests` cost where the setup names others to
/// try when the provider cannot answer. They are those of the turn's record,
/// each priced at the rates of the provider it went to.
pub(super) fn from_the_record(
    ai: &ActonAI,
    receipt: Receipt,
    by: Option<&AnsweredBy>,
    requests: &[RoundRecord],
) -> Receipt {
    if by.is_none_or(|by| ai.provider_failover(&by.provider).is_none()) {
        return receipt;
    }
    let cost = cost_of(requests, |provider| {
        if ai.is_priced(provider) {
            return Paid::Priced;
        }
        match ai.provider_info(provider).as_ref().map(AnsweredBy::of) {
            Some(by) if matches!(by.place, Sent::Host(_)) => Paid::Unpriced,
            _ => Paid::NotByTheToken,
        }
    });
    Receipt {
        bill: Bill::of(cost, receipt.bill.spend),
        ..receipt
    }
}

/// How a provider's answers are paid for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Paid {
    /// At a price the setup gives.
    Priced,
    /// At a price the setup does not give.
    Unpriced,
    /// Not by the token, or nobody knows: a model on this machine, on a plan
    /// or in the application.
    NotByTheToken,
}

/// What these requests cost together. There is no figure when the cost of
/// any of them is not known.
///
/// What an agent asked for the turn is left out, as it is from the tokens of
/// the receipt. A request that failed and reported no usage is passed over:
/// nothing is known of what it cost, if it cost anything.
fn cost_of(requests: &[RoundRecord], paid: impl Fn(&str) -> Paid) -> Cost {
    let counted: Vec<_> = requests
        .iter()
        .filter(|request| request.delegated_by.is_none())
        .filter(|request| request.error.is_none() || !request.usage.is_empty())
        .collect();
    let any = |how| counted.iter().any(|request| paid(&request.provider) == how);
    if any(Paid::Unpriced) {
        return Cost::NoPrice;
    }
    if counted.is_empty() || any(Paid::NotByTheToken) {
        return Cost::NotShown;
    }
    if counted.iter().any(|request| request.usage.is_empty()) {
        return Cost::NotReported;
    }
    // One whose provider got its price only afterwards has no cost.
    counted
        .iter()
        .map(|request| Some(request.cost.as_ref()?.total_microusd))
        .try_fold(0_u64, |sum, cost| Some(sum.saturating_add(cost?)))
        .map_or(Cost::NotShown, Cost::Micros)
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A request to `provider` that used so many tokens and cost that much.
    fn request(provider: &str, tokens: u64, cost: Option<u64>) -> RoundRecord {
        let cost = cost.map(|cost| {
            json!({
                "input_microusd": cost, "output_microusd": 0, "cache_read_microusd": 0,
                "cache_creation_microusd": 0, "total_microusd": cost,
            })
        });
        let request = json!({
            "index": 0, "turn_id": "turn", "correlation_id": "corr", "provider": provider,
            "model": "m", "dispatch": 0, "started_at": "", "duration_ms": 0,
            "messages_carried": 0, "messages_added": [], "tools": [], "tool_choice": null,
            "text": "", "tool_calls": [], "stop_reason": null, "cost": cost, "error": null,
            "usage": {
                "input_tokens": tokens, "output_tokens": 0, "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
            },
        });
        serde_json::from_value(request).expect("a request")
    }

    fn failed(request: RoundRecord) -> RoundRecord {
        RoundRecord {
            error: Some("the server is down".to_string()),
            ..request
        }
    }

    fn cost(requests: &[RoundRecord]) -> Cost {
        cost_of(requests, |provider| match provider {
            "here" => Paid::NotByTheToken,
            "unpriced" => Paid::Unpriced,
            _ => Paid::Priced,
        })
    }

    #[test]
    fn requests_to_several_providers_cost_what_each_cost() {
        let agents = RoundRecord {
            delegated_by: Some("turn".to_string()),
            ..request("unpriced", 9, None)
        };
        let requests = [
            failed(request("a", 0, None)),
            failed(request("a", 5, Some(20))),
            request("b", 10, Some(300)),
            request("a", 10, Some(4_000)),
            agents,
        ];
        assert_eq!(cost(&requests), Cost::Micros(4_320));
    }

    #[test]
    fn there_is_no_figure_when_a_part_is_not_known() {
        let known = request("a", 10, Some(300));
        let with = |other| cost(&[known.clone(), other]);
        assert_eq!(with(request("unpriced", 10, None)), Cost::NoPrice);
        assert_eq!(with(request("here", 10, None)), Cost::NotShown);
        assert_eq!(with(request("b", 0, None)), Cost::NotReported);
        assert_eq!(with(request("b", 10, None)), Cost::NotShown);
        assert_eq!(cost(&[]), Cost::NotShown);
        assert_eq!(cost(&[failed(request("a", 0, None))]), Cost::NotShown);
    }
}
