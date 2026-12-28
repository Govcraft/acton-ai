//! What an answer cost and where a provider's caps stood when it had
//! ended, as they are kept with its turn.
//!
//! The figures are the engine's. A provider with no price has no cost here,
//! and that is never kept as zero.

use serde::{Deserialize, Serialize};

/// Tokens against the cap that holds for them, as the engine last counted
/// them: one provider's, or those of everything on the ChatGPT sign-in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokenCap {
    /// The tokens counted so far: what was sent, cached or not, and what
    /// the model wrote.
    pub used: u64,
    /// The cap. The engine refuses the next request it holds for once the
    /// count has reached it.
    pub cap: u64,
    /// Whether part of the count is the engine's estimate, because the
    /// provider reported no usage for a request. It is shown as "about".
    /// A count that is exact is written as it always was, without this.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimated: bool,
    /// Whether it is the one cap over every provider on the ChatGPT sign-in,
    /// `[budget] chatgpt_tokens`, and the count that of all of them. Without
    /// this it is the answering provider's own.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub whole_sign_in: bool,
    /// Whether it is the cap on a provider that has further models, and the
    /// count that of all of them.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub whole_provider: bool,
}

impl TokenCap {
    /// A count the provider reported itself, against its cap.
    #[must_use]
    pub const fn exact(used: u64, cap: u64) -> Self {
        Self {
            used,
            cap,
            estimated: false,
            whole_sign_in: false,
            whole_provider: false,
        }
    }

    /// The same count, part of it the engine's estimate.
    #[must_use]
    pub const fn about(self) -> Self {
        Self {
            estimated: true,
            ..self
        }
    }

    /// The same figures, as those of everything on the ChatGPT sign-in.
    #[must_use]
    pub const fn of_the_whole_sign_in(self) -> Self {
        Self {
            whole_sign_in: true,
            ..self
        }
    }

    /// The same figures, as those of a provider with all its models.
    #[must_use]
    pub const fn of_the_whole_provider(self) -> Self {
        Self {
            whole_provider: true,
            ..self
        }
    }

    /// How many tokens are left before the cap is reached.
    #[must_use]
    pub const fn left(self) -> u64 {
        self.cap.saturating_sub(self.used)
    }

    /// Whether the cap is reached, so that the next request is refused.
    #[must_use]
    pub const fn reached(self) -> bool {
        self.used >= self.cap
    }
}

/// What an answer cost, as the engine priced it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Cost {
    /// Nothing is said about dollars: the model runs on this machine, on
    /// a plan or in the application. So it is where another provider may have
    /// answered in its place and the turn has no record that tells.
    #[default]
    NotShown,
    /// The answer came from a service the setup gives no price for, so
    /// what it cost is not known. It is not zero.
    NoPrice,
    /// The setup gives a price, and the provider did not say what the
    /// answer used, so there is nothing to price. It is not zero.
    NotReported,
    /// What the setup's prices make of the tokens the answer took, in
    /// millionths of a dollar.
    Micros(u64),
}

impl Cost {
    /// Whether there is nothing to say.
    #[must_use]
    pub const fn is_not_shown(&self) -> bool {
        matches!(self, Self::NotShown)
    }
}

/// What was spent so far, as the engine counts it, in millionths of a
/// dollar, and the setup's spend cap when it has one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Dollars {
    /// Spent so far.
    pub spent: u64,
    /// The cap. The engine refuses the next request once it is reached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap: Option<u64>,
    /// Whether part of the figure is the engine's estimate, because a
    /// provider reported no usage for a request. It is shown as "about".
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimated: bool,
    /// Whether tokens were counted that have no price in the setup, as
    /// those of a model on this machine or on a plan, and so add nothing
    /// to the figure.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub partial: bool,
    /// Whether it is a cap on the provider that answered, and what was
    /// spent there. Without this it is the setup's cap on everything.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub one_provider: bool,
}

impl Dollars {
    /// A figure the engine counted from what the providers reported, all
    /// of it priced.
    #[must_use]
    pub const fn exact(spent: u64, cap: Option<u64>) -> Self {
        Self {
            spent,
            cap,
            estimated: false,
            partial: false,
            one_provider: false,
        }
    }

    /// The same figure, as one that is partly the engine's estimate.
    #[must_use]
    pub const fn about(self) -> Self {
        Self {
            estimated: true,
            ..self
        }
    }

    /// The same figures, as those of the provider that answered.
    #[must_use]
    pub const fn of_one_provider(self) -> Self {
        Self {
            one_provider: true,
            ..self
        }
    }

    /// The same figure, as one that models without a price add nothing to.
    #[must_use]
    pub const fn partly(self) -> Self {
        Self {
            partial: true,
            ..self
        }
    }

    /// Whether the cap is reached, so that the next request is refused.
    #[must_use]
    pub fn reached(self) -> bool {
        self.cap.is_some_and(|cap| self.spent >= cap)
    }
}

/// What an answer cost and, where the setup caps what may be spent, where
/// that stood when the turn had ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Bill {
    /// What the answer cost.
    #[serde(default, skip_serializing_if = "Cost::is_not_shown")]
    pub cost: Cost,
    /// Where the dollars stood against the setup's spend cap. `None` for
    /// a setup with no such cap: a total with no cap to hold it against
    /// is not put on every answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spend: Option<Dollars>,
    /// What the answer cost at least, in millionths of a dollar: the
    /// requests whose cost is known, where the provider did not say what
    /// another one used. `None` when the cost is known or none of it is, and
    /// for a turn saved before this was kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_least: Option<u64>,
}

impl Bill {
    /// Whether it says nothing.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.cost.is_not_shown() && self.spend.is_none()
    }

    /// The bill of an answer that cost `cost`, with where the count
    /// `stands` when that is against a cap.
    #[must_use]
    pub fn of(cost: Cost, stands: Option<Dollars>) -> Self {
        Self {
            cost,
            spend: stands.filter(|stands| stands.cap.is_some()),
            at_least: None,
        }
    }

    /// The same bill, of an answer that cost at least `known`. A cost that
    /// is known stands without it.
    #[must_use]
    pub const fn at_least(self, known: Option<u64>) -> Self {
        let at_least = match self.cost {
            Cost::NotReported => known,
            _ => None,
        };
        Self { at_least, ..self }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spend_cap_is_reached_at_the_cap_and_past_it() {
        let stands = |spent, cap| Dollars::exact(spent, cap);
        assert!(!stands(4_999_999, Some(5_000_000)).reached());
        assert!(stands(5_000_000, Some(5_000_000)).reached());
        assert!(stands(5_010_000, Some(5_000_000)).reached());
        // Without a cap there is nothing to reach.
        assert!(!stands(5_010_000, None).reached());
    }

    #[test]
    fn a_total_goes_on_a_bill_only_against_a_cap() {
        let stands = |cap| Dollars::exact(420_000, cap);
        let capped = Bill::of(Cost::Micros(42_100), Some(stands(Some(5_000_000))));
        assert_eq!(capped.spend, Some(stands(Some(5_000_000))));
        assert_eq!(capped.cost, Cost::Micros(42_100));
        // A total with no cap to hold it against is not on every answer.
        assert_eq!(
            Bill::of(Cost::Micros(42_100), Some(stands(None))).spend,
            None
        );
        assert!(Bill::of(Cost::NotShown, Some(stands(None))).is_empty());
        assert!(!Bill::of(Cost::NoPrice, None).is_empty());
    }

    #[test]
    fn a_cap_knows_what_is_left_and_when_it_is_reached() {
        let fresh = TokenCap::exact(0, 1_000);
        let partly = TokenCap::exact(250, 1_000);
        let spent = TokenCap::exact(1_000, 1_000);
        // One request can take the count past the cap.
        let past = TokenCap::exact(1_400, 1_000);

        assert_eq!(fresh.left(), 1_000);
        assert_eq!(partly.left(), 750);
        assert_eq!(spent.left(), 0);
        assert_eq!(past.left(), 0);
        assert!(!fresh.reached());
        assert!(!partly.reached());
        assert!(spent.reached());
        assert!(past.reached());
    }

    #[test]
    fn a_cap_saved_before_estimates_were_told_apart_reads_as_exact() {
        let saved: TokenCap = serde_json::from_str(r#"{"used":412300,"cap":2000000}"#)
            .expect("a cap as an earlier version saved it");
        assert_eq!(saved, TokenCap::exact(412_300, 2_000_000));
        // And an exact count is still written that way.
        assert_eq!(
            serde_json::to_string(&saved).expect("a cap as text"),
            r#"{"used":412300,"cap":2000000}"#
        );
        let about = serde_json::to_string(&saved.about()).expect("a cap as text");
        assert_eq!(about, r#"{"used":412300,"cap":2000000,"estimated":true}"#);
        assert_eq!(
            serde_json::from_str::<TokenCap>(&about).expect("a cap read back"),
            saved.about()
        );
    }

    #[test]
    fn a_cap_over_the_whole_sign_in_says_so_and_an_older_version_reads_past_it() {
        /// A cap as a version before this one knew it.
        #[derive(Debug, PartialEq, Deserialize)]
        struct Before {
            used: u64,
            cap: u64,
        }
        let shared = TokenCap::exact(412_300, 2_000_000).of_the_whole_sign_in();
        let saved = serde_json::to_string(&shared).expect("a cap as text");

        assert_eq!(
            serde_json::from_str::<TokenCap>(&saved).expect("a cap read back"),
            shared
        );
        let before = Before {
            used: 412_300,
            cap: 2_000_000,
        };
        assert_eq!(
            serde_json::from_str::<Before>(&saved).expect("a cap read before"),
            before
        );
    }
}
