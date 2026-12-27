//! What a ChatGPT plan has used, which has no price and is counted in
//! tokens.

use std::collections::BTreeMap;

use super::{TokenStatus, TokensCapped, UsageSnapshot, CHATGPT_SIGN_IN};

/// What one provider that is a ChatGPT plan has used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlanUse {
    /// The tokens it has used: what its cap counts when it has one, which
    /// can be more than this runtime's own, and else what this runtime used.
    pub used_tokens: u64,
    /// The person's cap on it, in tokens, when they set one.
    pub cap_tokens: Option<u64>,
    /// Whether that cap is the one on the whole ChatGPT sign-in. The tokens
    /// used are then those of every provider on it.
    pub shared: bool,
    /// Whether that cap is on a provider with further models. The tokens
    /// used are then those of all its models.
    pub whole_provider: bool,
}

impl PlanUse {
    fn against(cap: &TokenStatus, shared: bool) -> Self {
        Self {
            used_tokens: cap.spent_tokens,
            cap_tokens: Some(cap.limit_tokens),
            shared,
            whole_provider: false,
        }
    }

    fn on_provider(cap: &TokensCapped<'_>) -> Self {
        Self {
            whole_provider: cap.counts_others,
            ..Self::against(&cap.status, false)
        }
    }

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
    ///
    /// A provider can be held by a token cap of its own and by the one on
    /// the whole sign-in. It is listed against the one with the least left,
    /// which is the one that refuses first.
    #[must_use]
    pub fn plan_use<'a>(
        &self,
        plans: impl IntoIterator<Item = &'a str>,
    ) -> BTreeMap<String, PlanUse> {
        let shared = self.sign_in_cap();
        plans
            .into_iter()
            .map(|name| {
                let own = self
                    .budget
                    .as_ref()
                    .and_then(|budget| budget.nearest_token_cap(name));
                let plan = match (own, shared) {
                    (Some(own), Some(shared))
                        if own.status.remaining_tokens() <= shared.remaining_tokens() =>
                    {
                        PlanUse::on_provider(&own)
                    }
                    (_, Some(shared)) => PlanUse::against(shared, true),
                    (Some(own), None) => PlanUse::on_provider(&own),
                    (None, None) => PlanUse {
                        used_tokens: self.tokens_of(name),
                        cap_tokens: None,
                        shared: false,
                        whole_provider: false,
                    },
                };
                (name.to_string(), plan)
            })
            .collect()
    }

    /// What the providers named in `plans` used together, against the cap
    /// on the ChatGPT sign-in when there is one.
    ///
    /// `plans` is as for [`plan_use`](Self::plan_use).
    #[must_use]
    pub fn sign_in_use<'a>(&self, plans: impl IntoIterator<Item = &'a str>) -> PlanUse {
        match self.sign_in_cap() {
            Some(standing) => PlanUse::against(standing, true),
            None => PlanUse {
                used_tokens: plans
                    .into_iter()
                    .fold(0, |sum, name| sum.saturating_add(self.tokens_of(name))),
                cap_tokens: None,
                shared: true,
                whole_provider: false,
            },
        }
    }

    /// Where the sign-in stands against its cap, when it has one.
    fn sign_in_cap(&self) -> Option<&TokenStatus> {
        self.budget.as_ref()?.shared_tokens.get(CHATGPT_SIGN_IN)
    }

    /// The tokens this runtime used on the provider `name`.
    fn tokens_of(&self, name: &str) -> u64 {
        self.provider(name).map_or(0, |provider| {
            acton_inference_accounting::counted_tokens(&provider.usage)
        })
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
                cap_tokens: None,
                shared: false,
                whole_provider: false,
            }
        );
        assert_eq!(
            plans["unused"],
            PlanUse {
                used_tokens: 0,
                cap_tokens: None,
                shared: false,
                whole_provider: false,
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
                cap_tokens: Some(2_000_000),
                shared: false,
                whole_provider: false,
            }
        );

        // Beside it, the cap on the whole sign-in counts the other plans
        // too, and each is shown against what it reaches first.
        let budget = usage.budget.as_mut().expect("set above");
        budget.shared_tokens.insert(
            CHATGPT_SIGN_IN.to_string(),
            TokenStatus {
                limit_tokens: 3_000_000,
                spent_tokens: 1_900_000,
            },
        );
        let whole = PlanUse {
            used_tokens: 1_900_000,
            cap_tokens: Some(3_000_000),
            shared: true,
            whole_provider: false,
        };
        let plans = usage.plan_use(["plan", "unused"]);
        assert_eq!((plans["plan"], plans["unused"]), (whole, whole));
        assert_eq!(usage.sign_in_use(["plan", "unused"]), whole);
        let budget = usage.budget.as_mut().expect("set above");
        budget
            .provider_tokens
            .get_mut("plan")
            .expect("set above")
            .limit_tokens = 1_000_000;
        assert!(!usage.plan_use(["plan"])["plan"].shared);

        // Without a cap it is what all of them used here.
        usage.budget = None;
        assert_eq!(usage.sign_in_use(["plan", "unused"]).used_tokens, 1_050);
    }
}
