//! What one turn took, read from its record.
//!
//! [`TurnReceipt`] is plain data for a front end to show under a turn or
//! on a page of its own: which model answered, who let each tool call run,
//! the tokens, the cost, the setup and the web pages the turn drew on. All
//! of it comes from the turn's [`RunRecord`], so it says what the record
//! says and nothing else. How it is worded is the front end's.

use std::collections::BTreeMap;

use crate::accounting::PlanUse;
use crate::approval::desk::DecidedBy;
use crate::messages::Usage;
use crate::policy::Decider;
use crate::record::{RunRecord, Setup, ToolCallRecord, ToolDecision};
use crate::tools::Source;
use crate::types::TurnId;

/// What one turn took.
///
/// ```
/// use acton_ai::record::{RunRecord, TurnReceipt};
/// use acton_ai::types::TurnId;
///
/// fn cost(turn: &TurnId, record: &RunRecord) -> String {
///     let receipt = TurnReceipt::of(turn, record);
///     match receipt.cost_microusd {
///         Some(cost) => format!("{cost} millionths of a dollar"),
///         None => format!("{} tokens out", receipt.usage.output_tokens),
///     }
/// }
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TurnReceipt {
    /// The turn.
    pub turn: TurnId,
    /// How many requests it made to a model.
    pub requests: usize,
    /// How long it took, in milliseconds.
    pub duration_ms: u64,
    /// The model and provider behind each request, each pair once, in the
    /// order they first answered. A request that never reached a model
    /// names none.
    pub answered_by: Vec<AnsweredBy>,
    /// The tool calls the model asked for, in order.
    pub calls: Vec<DecidedCall>,
    /// The tokens of all requests together.
    pub usage: Usage,
    /// What the turn cost in millionths of a dollar. `None` when a provider
    /// that answered has no price, so a cost is never shown as less than it
    /// was.
    pub cost_microusd: Option<u64>,
    /// The setup of each provider the turn asked: the one first asked, then
    /// any that took over.
    pub setups: Vec<Setup>,
    /// The web pages the turn drew on, and how far each was read.
    pub sources: Vec<Source>,
}

/// A model and the provider it answered from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct AnsweredBy {
    /// The model, by the name the provider was asked for.
    pub model: String,
    /// The provider, by its configured name.
    pub provider: String,
}

/// One tool call of a turn, as far as who decided it goes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct DecidedCall {
    /// The provider's id for the call.
    pub id: String,
    /// The tool the model named.
    pub name: String,
    /// Whether the call ran.
    pub ran: bool,
    /// Who made that decision. `None` when the record does not say, as the
    /// record of an older version may not.
    pub decided_by: Option<DecidedBy>,
    /// The step of the tool policy it was made at, which tells one rule
    /// from another. `None` for a name this version does not know.
    pub decider: Option<Decider>,
}

impl DecidedCall {
    /// What a record says of one call.
    fn of(call: &ToolCallRecord) -> Self {
        let decider = Decider::named(&call.decided_by);
        Self {
            id: call.id.clone(),
            name: call.name.clone(),
            ran: call.decision == ToolDecision::Approved,
            decided_by: call.answered.or_else(|| decider.and_then(by_rule)),
            decider,
        }
    }
}

/// [`DecidedBy::Rule`] for a step of the policy that asks nobody.
pub(crate) const fn by_rule(decider: Decider) -> Option<DecidedBy> {
    match decider {
        Decider::Rules
        | Decider::Allowlist
        | Decider::Denylist
        | Decider::PerTurnCap
        | Decider::AuditGuard => Some(DecidedBy::Rule),
        Decider::NoPolicy | Decider::Callback | Decider::Settlement => None,
    }
}

impl TurnReceipt {
    /// Reads a turn's receipt from its record.
    #[must_use]
    pub fn of(turn: &TurnId, record: &RunRecord) -> Self {
        let mut answered_by: Vec<AnsweredBy> = Vec::new();
        for round in &record.rounds {
            let pair = AnsweredBy {
                model: round.model.clone(),
                provider: round.provider.clone(),
            };
            if !pair.model.is_empty() && !answered_by.contains(&pair) {
                answered_by.push(pair);
            }
        }
        Self {
            turn: turn.clone(),
            requests: record.rounds.len(),
            duration_ms: record.duration_ms,
            answered_by,
            calls: record.tool_calls.iter().map(DecidedCall::of).collect(),
            usage: record.usage,
            cost_microusd: record.cost.map(|cost| cost.total_microusd),
            setups: Setup::of_record(record),
            sources: crate::tools::sources_recorded(&record.tool_calls),
        }
    }

    /// The receipt of a turn nothing is known of but its id.
    pub(crate) fn empty(turn: &TurnId) -> Self {
        Self {
            turn: turn.clone(),
            requests: 0,
            duration_ms: 0,
            answered_by: Vec::new(),
            calls: Vec::new(),
            usage: Usage::default(),
            cost_microusd: None,
            setups: Vec::new(),
            sources: Vec::new(),
        }
    }

    /// The plan that answered this turn, when every provider that answered
    /// is one of `plans`. `None` for a turn that another provider had a
    /// part in: its cost is then a matter of prices.
    ///
    /// `plans` is what
    /// [`UsageSnapshot::plan_use`](crate::accounting::UsageSnapshot::plan_use)
    /// gives. When several plans answered, this is the first.
    #[must_use]
    pub fn on_plan(&self, plans: &BTreeMap<String, PlanUse>) -> Option<PlanUse> {
        let mut answered = self.answered_by.iter().map(|by| &by.provider);
        let first = plans.get(answered.next()?)?;
        answered
            .all(|provider| plans.contains_key(provider))
            .then_some(*first)
    }
}
