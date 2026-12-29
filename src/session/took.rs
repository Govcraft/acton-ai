//! What an answer took: the receipt its row is shown and saved with.
//!
//! The figures are the runtime's own. Tokens are what the provider reported,
//! dollars are what the setup's prices make of them, and where the caps stand
//! is what the accountant has counted, which is what it refuses the next
//! request by. A turn that is on record is added up here from its requests:
//! only the record tells which provider took each, and which are an agent's.

use super::note::{
    Agents, AnsweredBy, Bill, Consent, Cost, Dollars, Receipt, Sent, Share, TokenCap, Tool,
};
use crate::accounting::{UsageSnapshot, CHATGPT_SIGN_IN};
use crate::clock::EventTime;
use crate::conversation::Conversation;
use crate::facade::ActonAI;
use crate::messages::Usage;
use crate::record::RoundRecord;
use crate::stream::CollectedResponse;
use std::sync::Arc;
use std::time::Duration;

/// How long an answer took. A clock that was set back meanwhile makes it
/// nothing.
pub(super) fn between(asked: EventTime, ended: EventTime) -> Duration {
    (ended.as_utc() - asked.as_utc())
        .to_std()
        .unwrap_or_default()
}

fn millis(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
}

/// The receipt of an answer that used this much, before anybody was asked
/// where the caps stand.
pub(super) fn receipt(
    ai: &ActonAI,
    by: Option<&AnsweredBy>,
    response: &CollectedResponse,
    elapsed: Duration,
) -> Receipt {
    let usage = &response.usage;
    let incomplete = response.unreported > 0;
    Receipt {
        elapsed_ms: millis(elapsed),
        input_tokens: sent(usage),
        cached_tokens: usage.cache_read_tokens,
        output_tokens: usage.output_tokens,
        incomplete,
        cap: None,
        bill: by.map_or_else(Bill::default, |by| bill(ai, by, usage, incomplete)),
        agents: Agents::NotSaid,
    }
}

/// What the answer cost at the prices in force. It is a least when requests
/// used more than `usage` says.
///
/// Where the setup names others to try when a provider cannot answer,
/// nothing is said: whose prices count is then not known here.
/// [`from_the_record`] knows it.
fn bill(ai: &ActonAI, by: &AnsweredBy, usage: &Usage, incomplete: bool) -> Bill {
    if ai.provider_failover(&by.provider).is_some() {
        return Bill::default();
    }
    let priced = ai.pricing().cost_for(&by.provider, usage);
    let cost = match (&priced, &by.place) {
        // A usage of nothing at all means that none was reported.
        (Some(_), _) if usage.is_empty() || incomplete => Cost::NotReported,
        (Some(cost), _) => Cost::Micros(cost.total_microusd),
        (None, Sent::Host(_)) => Cost::NoPrice,
        (None, _) => Cost::NotShown,
    };
    let known = priced.filter(|_| !usage.is_empty());
    Bill::of(cost, None).at_least(known.map(|cost| cost.total_microusd))
}

/// Says whether agents had a part that is not in the figures, unless the
/// turn's record said it already. A call the person or the setup refused
/// reached no agent.
pub(super) fn without_a_record(
    receipt: &mut Receipt,
    calls: &[Arc<Tool>],
    conversation: &Conversation,
) {
    if !receipt.agents.is_not_said() {
        return;
    }
    let ran = |call: &&Arc<Tool>| call.refused.is_none() && call.consent != Consent::Declined;
    let mut ran = calls.iter().filter(ran);
    receipt.agents = if ran.any(|call| conversation.hands_to_an_agent(&call.name)) {
        Agents::LeftOut
    } else {
        Agents::NoneWorked
    };
}

/// The same receipt with the figures of the turn's record, which knows of each
/// request who took it, at which prices, and whether an agent sent it.
///
/// An agent can be cut short with a request on its way, as when its time is
/// up. Nobody knows what that request used then, so the agents' part is left
/// out whole. An agent asks nothing more once its call is over, and the turn's
/// answer came after that, so the record has all that agents asked.
pub(super) fn from_the_record(ai: &ActonAI, receipt: Receipt, requests: &[RoundRecord]) -> Receipt {
    figures(receipt, requests, |provider| {
        if ai.is_priced(provider) {
            return Paid::Priced;
        }
        match ai.provider_info(provider).as_ref().map(AnsweredBy::of) {
            Some(by) if matches!(by.place, Sent::Host(_)) => Paid::Unpriced,
            _ => Paid::NotByTheToken,
        }
    })
}

/// The receipt of a turn that failed or was stopped, from its record. `None`
/// when it used no tokens that anybody knows of.
pub(super) fn of_a_broken_turn(
    ai: &ActonAI,
    elapsed: Duration,
    requests: &[RoundRecord],
) -> Option<Receipt> {
    let receipt = Receipt {
        elapsed_ms: millis(elapsed),
        ..Receipt::default()
    };
    let receipt = from_the_record(ai, receipt, requests);
    let used = receipt.input_tokens > 0 || receipt.output_tokens > 0 || receipt.incomplete;
    used.then_some(receipt)
}

fn figures(receipt: Receipt, requests: &[RoundRecord], paid: impl Fn(&str) -> Paid) -> Receipt {
    // Of agents that agents called, too.
    let (of_agents, own): (Vec<_>, Vec<_>) = requests
        .iter()
        .partition(|request| request.delegated_by.is_some());
    if own.is_empty() {
        return receipt;
    }
    let is_known = |request: &&RoundRecord| request.stop_reason.is_some();
    let (counted, agents) = if of_agents.is_empty() {
        (own, Agents::NoneWorked)
    } else if of_agents.iter().all(is_known) {
        let (input_tokens, cached_tokens, output_tokens) = tokens(&of_agents);
        let share = Share {
            input_tokens,
            cached_tokens,
            output_tokens,
            cost: cost_of(&of_agents, &paid),
        };
        (requests.iter().collect(), Agents::Counted(share))
    } else {
        (own, Agents::LeftOut)
    };
    let (input_tokens, cached_tokens, output_tokens) = tokens(&counted);
    Receipt {
        input_tokens,
        cached_tokens,
        output_tokens,
        incomplete: counted.iter().any(|request| request.is_unreported()),
        bill: Bill::of(cost_of(&counted, &paid), receipt.bill.spend)
            .at_least(known_cost_of(&counted)),
        agents,
        ..receipt
    }
}

/// What these requests sent, how much of that a cache served, and what the
/// models wrote.
fn tokens(requests: &[&RoundRecord]) -> (u64, u64, u64) {
    let mut usage = Usage::default();
    for request in requests {
        usage += request.usage;
    }
    (sent(&usage), usage.cache_read_tokens, usage.output_tokens)
}

/// What was sent. What a prompt cache served, and what was written into one,
/// are counted apart from the rest of it.
fn sent(usage: &Usage) -> u64 {
    usage
        .input_tokens
        .saturating_add(usage.cache_read_tokens)
        .saturating_add(usage.cache_creation_tokens)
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
/// A request that failed and reported no usage is passed over, since it cost
/// nothing. One that broke off is not, since nobody knows what it cost, nor is
/// one that failed only for a call that did not parse: it was answered.
fn cost_of(requests: &[&RoundRecord], paid: impl Fn(&str) -> Paid) -> Cost {
    let counted: Vec<_> = requests
        .iter()
        .filter(|request| {
            request.error.is_none() || request.is_unreported() || !request.usage.is_empty()
        })
        .collect();
    let any = |how| counted.iter().any(|request| paid(&request.provider) == how);
    if any(Paid::Unpriced) {
        return Cost::NoPrice;
    }
    if counted.is_empty() || any(Paid::NotByTheToken) {
        return Cost::NotShown;
    }
    if counted.iter().any(|request| request.is_unreported()) {
        return Cost::NotReported;
    }
    // One whose provider got its price only afterwards has no cost.
    counted
        .iter()
        .map(|request| Some(request.cost.as_ref()?.total_microusd))
        .try_fold(0_u64, |sum, cost| Some(sum.saturating_add(cost?)))
        .map_or(Cost::NotShown, Cost::Micros)
}

/// What those of these requests cost whose cost is known. `None` when that is
/// known of none.
fn known_cost_of(requests: &[&RoundRecord]) -> Option<u64> {
    let known = requests.iter().filter_map(|request| request.cost.as_ref());
    known
        .map(|cost| cost.total_microusd)
        .reduce(u64::saturating_add)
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
        bill: Bill::of(receipt.bill.cost, dollars(by, counted)).at_least(receipt.bill.at_least),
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
            "text": "", "tool_calls": [], "stop_reason": "end_turn", "cost": cost, "error": null,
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

    fn of_an_agent(by: &str, request: RoundRecord) -> RoundRecord {
        RoundRecord {
            delegated_by: Some(by.to_string()),
            ..request
        }
    }

    fn took(requests: &[RoundRecord]) -> Receipt {
        figures(Receipt::default(), requests, |provider| match provider {
            "here" => Paid::NotByTheToken,
            "unpriced" => Paid::Unpriced,
            _ => Paid::Priced,
        })
    }

    fn cost(requests: &[RoundRecord]) -> Cost {
        took(requests).bill.cost
    }

    #[test]
    fn requests_to_several_providers_cost_what_each_cost() {
        let requests = [
            failed(request("a", 0, None)),
            failed(request("a", 5, Some(20))),
            request("b", 10, Some(300)),
            request("a", 10, Some(4_000)),
        ];
        let took = took(&requests);
        assert_eq!(took.bill.cost, Cost::Micros(4_320));
        assert_eq!((took.input_tokens, took.agents), (25, Agents::NoneWorked));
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
        // It failed because it broke off, and may be charged for.
        let broke_off = |provider| RoundRecord {
            usage_incomplete: true,
            ..failed(request(provider, 0, None))
        };
        assert_eq!(with(broke_off("a")), Cost::NotReported);
        assert_eq!(with(broke_off("here")), Cost::NotShown);
    }

    #[test]
    fn a_cost_that_is_known_in_part_is_a_least() {
        let known = [request("a", 10, Some(300)), request("a", 5, Some(20))];
        let [first, second] = known.clone();
        let partly = took(&[first, second, request("b", 0, None)]);
        assert_eq!(partly.bill.cost, Cost::NotReported);
        assert_eq!(partly.bill.at_least, Some(320));
        assert!(partly.incomplete && !took(&known).incomplete);
        assert_eq!(took(&known).bill.at_least, None, "all of it is known");
        let nothing = took(&[request("b", 0, None)]);
        assert_eq!(nothing.bill.at_least, None);
        let unpriced = [known[0].clone(), request("unpriced", 10, None)];
        assert_eq!(took(&unpriced).bill.at_least, None);
    }

    #[test]
    fn what_agents_used_is_in_the_figures_with_the_agents_they_called() {
        let own = request("a", 10, Some(300));
        let scout = of_an_agent("turn", request("b", 20, Some(50)));
        let below = of_an_agent("scout", request("b", 30, Some(7)));
        let whole = took(&[own.clone(), scout.clone(), below]);
        assert_eq!(whole.input_tokens, 60);
        assert_eq!(whole.bill.cost, Cost::Micros(357));
        let Agents::Counted(share) = whole.agents else {
            panic!("a share: {whole:?}");
        };
        assert_eq!((share.input_tokens, share.cost), (50, Cost::Micros(57)));

        // One without a price leaves no smaller figure behind.
        let unpriced = of_an_agent("turn", request("unpriced", 5, None));
        let no_price = took(&[own, scout, unpriced]);
        assert_eq!(no_price.bill.cost, Cost::NoPrice);
        assert_eq!(no_price.input_tokens, 35);
    }

    #[test]
    fn an_agent_that_was_cut_short_is_left_out_whole() {
        let own = request("a", 10, Some(300));
        let done = of_an_agent("turn", request("b", 20, Some(50)));
        let on_its_way = RoundRecord {
            stop_reason: None,
            ..of_an_agent("turn", request("b", 0, None))
        };
        let took = took(&[own, done, on_its_way]);
        assert_eq!((took.input_tokens, took.agents), (10, Agents::LeftOut));
        assert_eq!(took.bill.cost, Cost::Micros(300));
    }
}
