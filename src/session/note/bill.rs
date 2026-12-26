//! What an answer cost and where a provider's caps stood when it had
//! ended, as they are kept with its turn.
//!
//! The figures are the engine's. A provider with no price has no cost here,
//! and that is never kept as zero.

use serde::{Deserialize, Serialize};

/// One provider's tokens against its cap, as the engine last counted them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokenCap {
    /// The tokens counted so far: what was sent, cached or not, and what
    /// the model wrote.
    pub used: u64,
    /// The cap. The engine refuses the provider's next request once the
    /// count has reached it.
    pub cap: u64,
    /// Whether part of the count is the engine's estimate, because the
    /// provider reported no usage for a request. It is shown as "about".
    /// A count that is exact is written as it always was, without this.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimated: bool,
}

impl TokenCap {
    /// A count the provider reported itself, against its cap.
    #[must_use]
    pub const fn exact(used: u64, cap: u64) -> Self {
        Self {
            used,
            cap,
            estimated: false,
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
    /// a plan or in the application, or another provider may have answered
    /// in its place.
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
        }
    }
}
