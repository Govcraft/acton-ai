//! What one turn took, read from its record.
//!
//! [`TurnReceipt`] is plain data for a front end to show under a turn or
//! on a page of its own: which model answered, who let each tool call run,
//! the tokens, the cost, the setup and the web pages the turn drew on. All
//! of it comes from the turn's [`RunRecord`], so it says what the record
//! says and nothing else. How it is worded is the front end's.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::accounting::PlanUse;
use crate::agents::RanAs;
use crate::approval::desk::DecidedBy;
use crate::messages::Usage;
use crate::policy::Decider;
use crate::record::{RoundRecord, RunRecord, Setup, ToolCallRecord, ToolDecision};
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
    /// order they first answered. One whose requests all failed is not among
    /// them, unless nobody answered: these are then who was asked. A request
    /// that never reached a model names none.
    pub answered_by: Vec<AnsweredBy>,
    /// The tool calls the model asked for, in order.
    pub calls: Vec<DecidedCall>,
    /// The tokens of all requests together.
    pub usage: Usage,
    /// What the turn cost in millionths of a dollar. `None` when a provider
    /// that answered has no price or the tokens of a request are not known in
    /// full, so a cost is never shown as less than it was.
    pub cost_microusd: Option<u64>,
    /// What the requests cost whose cost is known, in millionths of a dollar.
    /// The turn cost at least this. `None` when that is known of none.
    pub at_least_microusd: Option<u64>,
    /// How many requests used more tokens than their providers reported, as
    /// far as anybody can tell: those that reported none though they did not
    /// fail, and those that broke off or were stopped before the answer was
    /// complete.
    pub unreported: usize,
    /// The setup of each provider the turn asked: the one first asked, then
    /// any that took over.
    pub setups: Vec<Setup>,
    /// The agent the turn ran as. `None` for a chat that runs as nobody in
    /// particular, and for a record from before it was kept.
    pub agent: Option<RanAs>,
    /// The web pages the turn drew on, and how far each was read.
    pub sources: Vec<Source>,
}

/// A model and the provider it answered from.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AnsweredBy {
    /// The model, by the name the provider was asked for.
    pub model: String,
    /// The provider, by its configured name.
    pub provider: String,
}

impl AnsweredBy {
    /// Who answered the requests of the run's own turn, each once, in the
    /// order they first did. A provider that failed or refused is not among
    /// them, nor who answered an agent that was delegated to.
    pub(crate) fn all_in(record: &RunRecord) -> Vec<Self> {
        let mut all: Vec<Self> = Vec::new();
        let rounds = record.rounds.iter();
        let answered = rounds.filter(|it| it.stop_reason.is_some() && it.error.is_none());
        for round in answered.filter(|it| it.delegated_by.is_none()) {
            let by = Self {
                model: round.model.clone(),
                provider: round.provider.clone(),
            };
            if !all.contains(&by) {
                all.push(by);
            }
        }
        all
    }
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

    /// Whether the call ran, and on whose word. It puts what the approval
    /// desk said and what the tool policy said into one answer.
    #[must_use]
    pub const fn verdict(&self) -> Verdict {
        use DecidedBy::{
            Declined, Listed, Mode, OwnFolder, Person, PersonAlways, PlanFirst, Program, ReadOnly,
            TooLong, Unanswered,
        };
        match (self.decided_by, self.ran) {
            (Some(Person), true) => Verdict::AllowedByPerson,
            (Some(PersonAlways), true) => Verdict::AllowedAlways,
            (Some(Listed), true) => Verdict::AllowedByAllowlist,
            (Some(ReadOnly | Mode | OwnFolder | Program), true) => Verdict::AllowedUnasked,
            (Some(Declined), false) => Verdict::RefusedByPerson,
            (Some(Unanswered), false) => Verdict::RefusedUnanswered,
            (Some(Mode), false) => Verdict::RefusedByMode,
            (Some(TooLong), false) => Verdict::RefusedTooLong,
            (Some(PlanFirst), false) => Verdict::RefusedBeforeThePlan,
            _ => self.by_the_policy(),
        }
    }

    /// The same, from the step of the tool policy that decided.
    const fn by_the_policy(&self) -> Verdict {
        match (self.decider, self.ran) {
            (Some(Decider::Rules), true) => Verdict::AllowedByRules,
            (Some(Decider::Allowlist), true) => Verdict::AllowedByAllowlist,
            (Some(Decider::NoPolicy), true) => Verdict::AllowedWithoutPolicy,
            (Some(Decider::Callback), true) => Verdict::AllowedUnasked,
            (Some(Decider::Settlement), true) => Verdict::SettledAfterRestart,
            (_, true) => Verdict::Allowed,
            (Some(Decider::Rules), false) => Verdict::RefusedByRules,
            (Some(Decider::Allowlist), false) => Verdict::RefusedNotListed,
            (Some(Decider::Denylist), false) => Verdict::RefusedByDenylist,
            (Some(Decider::PerTurnCap), false) => Verdict::RefusedOverLimit,
            (Some(Decider::AuditGuard), false) => Verdict::RefusedUnaudited,
            (_, false) => Verdict::Refused,
        }
    }
}

/// Whether a tool call ran, and on whose word: [`DecidedCall::verdict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Verdict {
    /// The person said yes to the call.
    AllowedByPerson,
    /// The person said "always" to the tool earlier.
    AllowedAlways,
    /// The tool was allowed in writing, by an allowlist or for the run.
    AllowedByAllowlist,
    /// A rule of the tool policy let it run.
    AllowedByRules,
    /// Nobody had to be asked.
    AllowedUnasked,
    /// It ran in a runtime that has no tool policy.
    AllowedWithoutPolicy,
    /// It had begun before a restart, and was settled after it.
    SettledAfterRestart,
    /// It ran, and the record does not say on whose word.
    Allowed,
    /// The person said no to the call.
    RefusedByPerson,
    /// Somebody had to be asked, and nobody answered.
    RefusedUnanswered,
    /// The approval mode refused it.
    RefusedByMode,
    /// It was too long for a person to read before a yes.
    RefusedTooLong,
    /// It would have changed something before the person had read the plan
    /// they asked for.
    RefusedBeforeThePlan,
    /// A rule of the tool policy refused it.
    RefusedByRules,
    /// There is an allowlist, and the tool is not on it.
    RefusedNotListed,
    /// The tool is on the denylist.
    RefusedByDenylist,
    /// The turn had made as many calls as it may.
    RefusedOverLimit,
    /// The audit log could not be written, and nothing runs unlogged.
    RefusedUnaudited,
    /// It did not run, and the record does not say why.
    Refused,
}

impl Verdict {
    /// Whether the call ran.
    #[must_use]
    pub const fn ran(self) -> bool {
        matches!(
            self,
            Self::AllowedByPerson
                | Self::AllowedAlways
                | Self::AllowedByAllowlist
                | Self::AllowedByRules
                | Self::AllowedUnasked
                | Self::AllowedWithoutPolicy
                | Self::SettledAfterRestart
                | Self::Allowed
        )
    }
}

/// The tools of a turn that ran, or did not, on the same word:
/// [`TurnReceipt::decisions`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecidedAlike {
    /// Whether they ran, and on whose word.
    pub verdict: Verdict,
    /// Each tool once with how often it was called, in the order of their
    /// first calls.
    pub tools: Vec<(String, usize)>,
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
        let failed = |round: &&RoundRecord| round.error.is_some();
        let nobody_answered = record.rounds.iter().all(|round| failed(&round));
        let rounds = record.rounds.iter();
        for round in rounds.filter(|round| nobody_answered || !failed(round)) {
            let pair = AnsweredBy {
                model: round.model.clone(),
                provider: round.provider.clone(),
            };
            if !pair.model.is_empty() && !answered_by.contains(&pair) {
                answered_by.push(pair);
            }
        }
        let rounds = record.rounds.iter();
        let known = rounds.clone().filter_map(|round| round.cost);
        let known = known.map(|cost| cost.total_microusd);
        Self {
            turn: turn.clone(),
            requests: record.rounds.len(),
            duration_ms: record.duration_ms,
            answered_by,
            calls: record.tool_calls.iter().map(DecidedCall::of).collect(),
            usage: record.usage,
            cost_microusd: record.cost.map(|cost| cost.total_microusd),
            at_least_microusd: known.reduce(u64::saturating_add),
            unreported: rounds.filter(|round| round.is_unreported()).count(),
            setups: Setup::of_record(record),
            agent: RanAs::of_meta(&record.meta),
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
            at_least_microusd: None,
            unreported: 0,
            setups: Vec::new(),
            agent: None,
            sources: Vec::new(),
        }
    }

    /// The tools the turn called, grouped by whether they ran and on whose
    /// word, in the order each group's first call was made.
    #[must_use]
    pub fn decisions(&self) -> Vec<DecidedAlike> {
        let mut groups: Vec<DecidedAlike> = Vec::new();
        for call in &self.calls {
            let verdict = call.verdict();
            let at = groups.iter().position(|group| group.verdict == verdict);
            let at = at.unwrap_or_else(|| {
                let tools = Vec::new();
                groups.push(DecidedAlike { verdict, tools });
                groups.len() - 1
            });
            let tools = &mut groups[at].tools;
            match tools.iter_mut().find(|(name, _)| *name == call.name) {
                Some((_, times)) => *times += 1,
                None => tools.push((call.name.clone(), 1)),
            }
        }
        groups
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_are_grouped_by_whether_they_ran_and_on_whose_word() {
        let turn = TurnId::new();
        let mut receipt = TurnReceipt::empty(&turn);
        let calls = [
            ("read_file", true, Some(DecidedBy::ReadOnly), None),
            ("bash", true, Some(DecidedBy::Person), None),
            ("glob", true, None, Some(Decider::Callback)),
            ("bash", false, Some(DecidedBy::TooLong), None),
            ("read_file", true, Some(DecidedBy::ReadOnly), None),
            (
                "bash",
                false,
                Some(DecidedBy::Rule),
                Some(Decider::Denylist),
            ),
            // What does not go together is not made up.
            ("bash", false, Some(DecidedBy::Person), None),
        ];
        receipt.calls = calls
            .map(|(name, ran, decided_by, decider)| DecidedCall {
                id: String::new(),
                name: name.to_string(),
                ran,
                decided_by,
                decider,
            })
            .to_vec();
        let groups = receipt.decisions();
        let said: Vec<_> = groups
            .iter()
            .map(|group| {
                let tools = group.tools.iter().map(|(name, times)| (&name[..], *times));
                (group.verdict, tools.collect::<Vec<_>>())
            })
            .collect();
        assert_eq!(
            said,
            [
                (Verdict::AllowedUnasked, vec![("read_file", 2), ("glob", 1)]),
                (Verdict::AllowedByPerson, vec![("bash", 1)]),
                (Verdict::RefusedTooLong, vec![("bash", 1)]),
                (Verdict::RefusedByDenylist, vec![("bash", 1)]),
                (Verdict::Refused, vec![("bash", 1)]),
            ]
        );
        assert!(Verdict::AllowedUnasked.ran() && !Verdict::RefusedTooLong.ran());
    }
}
