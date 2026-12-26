//! What a ChatGPT plan has used, which has no price and is counted in
//! tokens.

use std::collections::BTreeMap;

use super::UsageSnapshot;

/// What one provider that is a ChatGPT plan has used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlanUse {
    /// The tokens it has used: what its cap counts when it has one, which
    /// can be more than this runtime's own, and else what this runtime used.
    pub used_tokens: u64,
    /// The person's cap on it, in tokens, when they set one.
    pub cap_tokens: Option<u64>,
}

impl PlanUse {
    /// Whether the cap is used up, so that the next request is refused.
    #[must_use]
    pub fn at_cap(self) -> bool {
        self.cap_tokens.is_some_and(|cap| self.used_tokens >= cap)
    }
}

impl UsageSnapshot {
    /// What each of the providers named in `plans` has used, by its name.
    ///
    /// The names are the providers that are a ChatGPT plan, for which
    /// [`ActonAI::uses_chatgpt_plan`](crate::facade::ActonAI::uses_chatgpt_plan)
    /// is true. One that was not asked yet is listed with nothing used.
    #[must_use]
    pub fn plan_use<'a>(
        &self,
        plans: impl IntoIterator<Item = &'a str>,
    ) -> BTreeMap<String, PlanUse> {
        plans
            .into_iter()
            .map(|name| {
                let capped = self
                    .budget
                    .as_ref()
                    .and_then(|budget| budget.provider_tokens.get(name));
                let used = match capped {
                    Some(standing) => standing.spent_tokens,
                    None => self.provider(name).map_or(0, |provider| {
                        acton_inference_accounting::counted_tokens(&provider.usage)
                    }),
                };
                let plan = PlanUse {
                    used_tokens: used,
                    cap_tokens: capped.map(|standing| standing.limit_tokens),
                };
                (name.to_string(), plan)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::Usage;

    #[test]
    fn what_a_plan_used_is_what_its_cap_counts_or_else_what_this_chat_used() {
        use crate::accounting::{BudgetStatus, ProviderUsage, TokenStatus};

        let mut usage = UsageSnapshot {
            totals: Usage::default(),
            requests: 2,
            cost: None,
            providers: BTreeMap::new(),
            budget: None,
            estimated_requests: 0,
            carried: crate::accounting::SpendCarried::default(),
            counted_microusd: 0,
            unpriced: Vec::new(),
        };
        usage.providers.insert(
            "plan".to_string(),
            ProviderUsage {
                usage: Usage {
                    input_tokens: 900,
                    output_tokens: 100,
                    cache_read_tokens: 50,
                    ..Usage::default()
                },
                requests: 2,
                ..ProviderUsage::default()
            },
        );

        // No cap: every token this chat's requests reported.
        let plans = usage.plan_use(["plan", "unused"]);
        assert_eq!(
            plans["plan"],
            PlanUse {
                used_tokens: 1_050,
                cap_tokens: None
            }
        );
        assert_eq!(
            plans["unused"],
            PlanUse {
                used_tokens: 0,
                cap_tokens: None
            }
        );
        // A provider that is no plan is not in it, whatever it used.
        assert_eq!(plans.len(), 2);

        // A cap that outlives the process has counted more than this chat.
        let mut budget = BudgetStatus::default();
        budget.provider_tokens.insert(
            "plan".to_string(),
            TokenStatus {
                limit_tokens: 2_000_000,
                spent_tokens: 700_000,
            },
        );
        usage.budget = Some(budget);
        assert_eq!(
            usage.plan_use(["plan"])["plan"],
            PlanUse {
                used_tokens: 700_000,
                cap_tokens: Some(2_000_000)
            }
        );
    }
}
