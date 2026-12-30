//! Spending caps: the types an operator configures, and the pure decisions
//! the accountant makes from them.
//!
//! # A cap is a circuit breaker, not an exact meter
//!
//! Enforcement is **pre-flight**: before every provider dispatch the prompt
//! loop asks the accountant whether the next request may go out, and a `Denied`
//! answer becomes an
//! [`ActonAIErrorKind::BudgetExceeded`](crate::error::ActonAIErrorKind::BudgetExceeded).
//! A request already in flight when the ceiling is crossed still completes.
//! Nothing here can cancel spending that has already happened; it can only
//! refuse the next call.
//!
//! What a request costs is known when it has ended. So that several at once
//! don't cross a cap together, one is refused with
//! [`BudgetDecision::OthersOnTheirWay`] while others are in flight that could
//! use up the rest together with it. One that is alone is not refused for its
//! size, so the worst-case overshoot is a single request.
//!
//! # Money is an integer
//!
//! Caps are compared in the same integer micro-USD the rest of
//! [`accounting`](crate::accounting) computes in, priced by the same
//! [`PricingTable`](crate::accounting::PricingTable) at the same snapshot time.
//! Dollars (`f64`) exist only where a human types them — the builder and the
//! `[budget]` TOML section — and are converted exactly once by
//! [`crate::accounting::dollars_to_microusd`].
//!
//! # Unpriced usage fails closed
//!
//! A budget over a provider whose tokens cannot be priced is not a budget: the
//! ceiling would never be reached no matter how much was spent. So a
//! configured provider with no `[providers.<name>.pricing]` is a **launch
//! error** while a budget is set, and usage the accountant cannot price at
//! runtime **denies** the next request. [`Budget::allow_unpriced`] opts out,
//! counting unpriced usage as `$0` — an explicit acceptance of a blind spot.

use crate::error::ActonAIError;
pub(crate) use acton_inference_accounting::budget::{
    counted_tokens, crossings, decide, status, Spend,
};
pub(crate) use acton_inference_accounting::room_taken;
use acton_inference_accounting::Budget as SpendingBudget;
pub use acton_inference_accounting::{
    BudgetConfig, BudgetDecision, BudgetEvent, BudgetScope, BudgetStatus, CapOn, DollarCap,
    RoomTaken, ScopeStatus, SharedTokenCap, TokenStatus, TokensCapped, DEFAULT_WARN_AT_PERCENT,
};
use acton_reactive::prelude::*;
use std::path::{Path, PathBuf};

/// The name of the cap set with [`Budget::chatgpt_tokens`], under which
/// [`BudgetStatus::shared_tokens`] reports it and a [`BudgetEvent`] names it.
pub const CHATGPT_SIGN_IN: &str = "ChatGPT sign-in";

/// A spending ceiling, in dollars, as a caller writes it.
///
/// There is no way to build an empty `Budget`: every constructor installs a
/// cap, so "a budget that limits nothing" is unrepresentable rather than
/// something to discover at launch.
///
/// ```rust
/// use acton_ai::prelude::Budget;
///
/// // Process-wide cap, warn at 80%, refuse at the cap.
/// let simple = Budget::usd(5.00);
///
/// // Total plus per-provider caps, warning earlier.
/// let detailed = Budget::usd(5.00)
///     .provider("claude", 2.00)
///     .provider("local", 0.50)
///     .warn_at_percent(50);
///
/// // Per-provider caps only, with no process-wide ceiling.
/// let per_provider = Budget::for_provider("claude", 2.00);
/// # let _ = (simple, detailed, per_provider);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Budget {
    caps: SpendingBudget,
    /// The file spending is kept in, when it should survive a restart.
    ledger: Option<PathBuf>,
}

impl Budget {
    /// A process-wide cap of `dollars`, across every provider.
    ///
    /// ```rust
    /// use acton_ai::prelude::Budget;
    ///
    /// let budget = Budget::usd(5.00);
    /// assert_eq!(budget.to_config().unwrap().total_microusd(), Some(5_000_000));
    /// ```
    #[must_use]
    pub fn usd(dollars: f64) -> Self {
        Self {
            caps: SpendingBudget::usd(dollars),
            ledger: None,
        }
    }

    /// A cap on one provider counted in tokens, with no dollar ceiling.
    ///
    /// For a provider whose usage has no price, such as a ChatGPT plan. See
    /// [`Budget::provider_tokens`].
    ///
    /// ```rust
    /// use acton_ai::prelude::Budget;
    ///
    /// let budget = Budget::for_provider_tokens("chatgpt", 2_000_000);
    /// assert_eq!(
    ///     budget.to_config().unwrap().provider_token_limit("chatgpt"),
    ///     Some(2_000_000)
    /// );
    /// ```
    #[must_use]
    pub fn for_provider_tokens(name: impl Into<String>, tokens: u64) -> Self {
        Self {
            caps: SpendingBudget::for_provider_tokens(name, tokens),
            ledger: None,
        }
    }

    /// Caps one provider at `tokens`, counted from the usage it reports:
    /// input, cached input and output together.
    ///
    /// This is the cap for a provider with no price, where a dollar cap
    /// would never be reached. The dollar caps keep covering the priced
    /// providers only, and the token-capped provider no longer needs
    /// [`allow_unpriced`](Self::allow_unpriced).
    ///
    /// What OpenAI charges a ChatGPT plan for is not something this cap
    /// sees: it counts tokens, and a plan has limits of its own.
    #[must_use]
    pub fn provider_tokens(self, name: impl Into<String>, tokens: u64) -> Self {
        Self {
            caps: self.caps.provider_tokens(name, tokens),
            ledger: self.ledger,
        }
    }

    /// A cap in tokens on every provider that uses the ChatGPT sign-in, with
    /// no other ceiling. See [`Budget::chatgpt_tokens`].
    ///
    /// ```rust
    /// use acton_ai::prelude::Budget;
    ///
    /// assert!(Budget::for_chatgpt_tokens(2_000_000).to_config().is_ok());
    /// ```
    #[must_use]
    pub fn for_chatgpt_tokens(tokens: u64) -> Self {
        Self {
            caps: SpendingBudget::for_shared_tokens(CHATGPT_SIGN_IN, [], tokens),
            ledger: None,
        }
    }

    /// Caps what all the providers that use the ChatGPT sign-in use
    /// together at `tokens`, counted as [`Budget::provider_tokens`] counts
    /// them.
    ///
    /// They draw on one plan, so a cap on each would let them use the sum.
    /// The runtime works out which providers they are when it launches, and
    /// a launch without one is refused. A provider can have a token cap of
    /// its own as well, and is refused when either is spent.
    ///
    /// The cap counts what this runtime uses, and what its
    /// [`ledger`](Self::ledger) holds when it keeps one. Use of the plan
    /// anywhere else is not seen.
    #[must_use]
    pub fn chatgpt_tokens(self, tokens: u64) -> Self {
        Self {
            caps: self.caps.shared_tokens(CHATGPT_SIGN_IN, [], tokens),
            ledger: self.ledger,
        }
    }

    /// A cap on one provider, with no process-wide ceiling.
    ///
    /// Use this — rather than a `Budget::new()` that limits nothing — when
    /// only individual providers need bounding.
    ///
    /// ```rust
    /// use acton_ai::prelude::Budget;
    ///
    /// let budget = Budget::for_provider("claude", 2.00).provider("local", 0.25);
    /// let config = budget.to_config().unwrap();
    ///
    /// assert_eq!(config.total_microusd(), None);
    /// assert_eq!(config.provider_limit("claude"), Some(2_000_000));
    /// ```
    #[must_use]
    pub fn for_provider(name: impl Into<String>, dollars: f64) -> Self {
        Self {
            caps: SpendingBudget::for_provider(name, dollars),
            ledger: None,
        }
    }

    /// Sets (or replaces) the process-wide cap.
    ///
    /// ```rust
    /// use acton_ai::prelude::Budget;
    ///
    /// let budget = Budget::for_provider("claude", 2.00).total_usd(5.00);
    /// assert_eq!(budget.to_config().unwrap().total_microusd(), Some(5_000_000));
    /// ```
    #[must_use]
    pub fn total_usd(self, dollars: f64) -> Self {
        Self {
            caps: self.caps.total_usd(dollars),
            ledger: self.ledger,
        }
    }

    /// Adds a cap on one configured provider. Repeatable; the last value for
    /// a given name wins.
    ///
    /// The name is the **configured provider name** — the key under
    /// `[providers.<name>]`, or whatever was passed to
    /// [`provider_named`](crate::facade::ActonAIBuilder::provider_named) —
    /// not a vendor or model name. A cap naming a provider that was never
    /// configured fails the launch rather than sitting there unenforced.
    ///
    /// ```rust
    /// use acton_ai::prelude::Budget;
    ///
    /// let budget = Budget::usd(5.00).provider("claude", 2.00);
    /// assert_eq!(
    ///     budget.to_config().unwrap().provider_limit("claude"),
    ///     Some(2_000_000)
    /// );
    /// ```
    #[must_use]
    pub fn provider(self, name: impl Into<String>, dollars: f64) -> Self {
        Self {
            caps: self.caps.provider(name, dollars),
            ledger: self.ledger,
        }
    }

    /// Warns once per scope when spending crosses this percentage of a cap.
    ///
    /// Defaults to [`DEFAULT_WARN_AT_PERCENT`]. `0` disables warnings without
    /// disabling enforcement.
    ///
    /// ```rust
    /// use acton_ai::prelude::Budget;
    ///
    /// let quiet = Budget::usd(5.00).warn_at_percent(0);
    /// assert_eq!(quiet.to_config().unwrap().warn_at_percent(), 0);
    /// ```
    #[must_use]
    pub fn warn_at_percent(self, percent: u8) -> Self {
        Self {
            caps: self.caps.warn_at_percent(percent),
            ledger: self.ledger,
        }
    }

    /// Counts usage that cannot be priced as `$0` instead of refusing it.
    ///
    /// Without this, a budget alongside a provider that has no configured
    /// pricing is a launch error, because such a budget could never be
    /// reached. Setting it is an explicit statement that the blind spot is
    /// acceptable — a local model with genuinely no marginal cost is the case
    /// it exists for.
    ///
    /// ```rust
    /// use acton_ai::prelude::Budget;
    ///
    /// let budget = Budget::usd(5.00).allow_unpriced();
    /// assert!(budget.to_config().unwrap().allow_unpriced());
    /// ```
    #[must_use]
    pub fn allow_unpriced(self) -> Self {
        Self {
            caps: self.caps.allow_unpriced(),
            ledger: self.ledger,
        }
    }

    /// Keeps spending in a file at `path`, so the cap survives a restart.
    ///
    /// Without this, spending is counted in memory and a new process starts
    /// from zero. With it, every request is written to the file as it is
    /// recorded, and a process that starts later counts what is already
    /// there. The file is created when it does not exist.
    ///
    /// With a ledger, a request is also refused before it could cross the
    /// cap. Before a request is sent, an estimate of the most it can cost is
    /// set aside: its estimated input plus the provider's whole `max_tokens`
    /// of output. A request whose estimate does not fit is refused, even when
    /// the room is only taken by other requests in flight. With
    /// [`wait_for_room`](crate::prompt::PromptBuilder::wait_for_room) it
    /// waits for those, and is refused when it does not fit on its own.
    /// A large `max_tokens` therefore makes every estimate large; set it to
    /// what you expect to need.
    ///
    /// The estimate is one token for every three bytes of the request. It is
    /// not a guarantee: unusual text can run to more tokens, and settings
    /// passed through `extra_body` that raise the output limit or ask for
    /// several answers are not seen. A request that costs more than was set
    /// aside is charged what it cost.
    ///
    /// A request that was sent and did not finish cleanly, because it was
    /// cancelled, its connection failed, or it reported no usage, is charged
    /// the whole amount set aside, since what the provider billed is not
    /// known. A request the provider refused costs nothing.
    ///
    /// The cap then covers everything in the file. It does not reset on its
    /// own: to start a new period, point at a new file. One process uses
    /// a file at a time: a second one that names the same file fails to
    /// launch while the first is running.
    ///
    /// If the file cannot be opened the launch fails. If a write to it
    /// fails later, no further requests are sent.
    ///
    /// ```rust
    /// use acton_ai::prelude::Budget;
    ///
    /// let budget = Budget::usd(5.00).ledger("spend.db");
    /// assert_eq!(budget.ledger_path().unwrap().to_str(), Some("spend.db"));
    /// ```
    #[must_use]
    pub fn ledger(mut self, path: impl Into<PathBuf>) -> Self {
        self.ledger = Some(path.into());
        self
    }

    /// The file spending is kept in, if [`ledger`](Self::ledger) was called.
    #[must_use]
    pub fn ledger_path(&self) -> Option<&Path> {
        self.ledger.as_deref()
    }

    /// Validates the caps and converts dollars into integer micro-USD.
    ///
    /// This is the one place budget dollars cross from floating point to
    /// integer; every comparison downstream is integer.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when a cap is negative or not finite,
    /// when the warning threshold exceeds 100, or when no cap is set at all.
    ///
    /// ```rust
    /// use acton_ai::prelude::Budget;
    ///
    /// assert!(Budget::usd(5.00).to_config().is_ok());
    /// assert!(Budget::usd(f64::NAN).to_config().is_err());
    /// assert!(Budget::usd(5.00).warn_at_percent(120).to_config().is_err());
    /// ```
    pub fn to_config(&self) -> Result<BudgetConfig, ActonAIError> {
        self.caps
            .to_config()
            .map_err(|error| ActonAIError::configuration(error.field, error.reason))
    }
}

/// Asks the accountant whether one more request to `provider` may go out.
///
/// Sent by the prompt loop before every provider dispatch when a budget is
/// configured. Low-level callers that send
/// [`LLMRequest`](crate::messages::LLMRequest) straight to a provider actor
/// bypass the loop, and therefore this check; they can ask the accountant
/// themselves.
///
/// ```rust,ignore
/// let decision = accountant.ask(CheckBudget::for_provider("claude")).await?;
/// ```
#[acton_message]
pub struct CheckBudget {
    /// The configured provider name the next request would go to.
    pub provider: String,
}

impl CheckBudget {
    /// Asks about one configured provider by name.
    #[must_use]
    pub fn for_provider(provider: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
        }
    }
}

impl Request for CheckBudget {
    type Response = BudgetDecision;
}

/// Asks the accountant whether a request may go out, and to count the most it
/// can cost against the requests after it until it has ended.
///
/// Sent by the prompt loop for every dispatch, after [`CheckBudget`], and
/// for the summaries it requests when it compacts a conversation. With a
/// ledger, the answer arrives once the hold is on disk, and a request is
/// refused with [`BudgetDecision::WouldExceed`] when its estimated worst
/// case does not fit under a cap. That is so even if it would fit once the
/// others in flight finish. A prompt that
/// [waits for room](crate::prompt::PromptBuilder::wait_for_room) asks in
/// another way.
///
/// Without a ledger a request is refused as with [`CheckBudget`], and with
/// [`BudgetDecision::OthersOnTheirWay`] when others in flight together with
/// it could cross a cap. One that is alone is not refused for its size.
///
/// A request that was allowed counts as in flight until the provider reports
/// that it is [settled](crate::messages::RoundSettled). Whoever asks for one
/// that is then not sent to a provider must send a [`ReleaseBudget`], or its
/// room stays taken.
#[acton_message]
pub struct ReserveBudget {
    /// The configured provider name the request would go to.
    pub provider: String,
    /// The model it would go to.
    pub model: String,
    /// Identifies the request: its correlation id. The usage report with the
    /// same id settles the hold.
    pub key: String,
    /// An estimate of the request's input tokens.
    pub input_tokens: u64,
}

impl Request for ReserveBudget {
    type Response = BudgetDecision;
}

/// Tells the accountant that a request it allowed never reached a provider,
/// so nothing will report back for it.
///
/// The prompt loop sends it when a caller leaves between the reservation and
/// the dispatch. Once a request has reached a provider, the provider's
/// [`RoundSettled`](crate::messages::RoundSettled) settles the hold instead.
/// Sending this for a hold that is already settled does nothing.
#[acton_message]
pub struct ReleaseBudget {
    /// The key the hold was placed under.
    pub key: String,
}
