//! Token and cost accounting.
//!
//! Providers broadcast a [`UsageReport`](crate::messages::UsageReport) after
//! every request. When usage tracking is on — it is by default — the facade
//! spawns one [`CostAccountant`] subscribed to that broadcast, and
//! [`ActonAI::usage`](crate::facade::ActonAI::usage) asks it for a snapshot.
//!
//! Nothing holds a handle to the accountant except the facade: providers
//! publish to the broker and are indifferent to whether anyone is listening,
//! which is what lets the toggle be nothing more than "spawn it, or don't".
//!
//! ```rust,ignore
//! let ai = ActonAI::builder()
//!     .app_name("my-app")
//!     .ollama("qwen2.5:7b")
//!     .launch()
//!     .await?;
//!
//! ai.prompt("Hello!").collect().await?;
//!
//! let usage = ai.usage().await?;
//! println!("{} tokens over {} requests",
//!          usage.totals.total_tokens(), usage.requests);
//! ```
//!
//! # Cost
//!
//! Costs need a pricing table, which is configured per provider — there is no
//! bundled price list, because shipping vendor prices means shipping silently
//! wrong ones the day they change. Absent pricing yields `None`, never
//! `$0.00`. See [`pricing`] for the money representation.
//!
//! # Budgets
//!
//! A [`Budget`] turns those tallies into enforcement. Set one and every
//! provider dispatch is preceded by a [`CheckBudget`] ask; once a cap is
//! reached the prompt fails with
//! [`ActonAIErrorKind::BudgetExceeded`](crate::error::ActonAIErrorKind::BudgetExceeded)
//! instead of spending more.
//!
//! ```rust,ignore
//! let ai = ActonAI::builder()
//!     .anthropic_from_env()
//!     .budget_usd(5.00)
//!     .launch()
//!     .await?;
//! ```
//!
//! Two limits are worth stating plainly:
//!
//! - **A cap is a circuit breaker, not an exact meter.** The check is
//!   pre-flight, so a request that is alone on its way when the ceiling is
//!   crossed still completes. One beside others is refused when together
//!   they could cross it, so the worst-case overshoot is one request. With a
//!   [`Budget::ledger`] that one is refused as well.
//! - **Only the prompt loop is guarded.** Low-level callers that send an
//!   [`LLMRequest`](crate::messages::LLMRequest) straight to a provider actor
//!   bypass the check entirely. They can ask the accountant themselves with
//!   [`CheckBudget`]; nothing in the provider enforces it for them.
//!
//! See [`budget`] for the fail-closed rules around unpriced usage.

pub(crate) mod actor;
pub(crate) mod allowances;
pub mod budget;
mod journal;
mod plan;
pub(crate) mod prices;
pub(crate) mod unpriced;
pub use acton_inference_accounting::ledger;
pub use acton_inference_accounting::pricing;
pub use acton_inference_accounting::Allowance;

pub(crate) use actor::{
    stop_in_order, stop_relay, Books, BudgetEventListener, DurableLedger, Follows, ReserveIfRoom,
    ReserveInTurn, SpendRelay, BUDGET_EVENTS,
};
pub use actor::{
    CostAccountant, GetUsage, ModelUsage, ProviderUsage, SpendCarried, SpendSoFar, UsageSnapshot,
};
pub use budget::{
    Budget, BudgetConfig, BudgetDecision, BudgetEvent, BudgetScope, BudgetStatus, CapOn,
    CheckBudget, DollarCap, ReleaseBudget, ReserveBudget, RoomTaken, ScopeStatus, SharedTokenCap,
    TokenStatus, TokensCapped, CHATGPT_SIGN_IN, DEFAULT_WARN_AT_PERCENT,
};
pub(crate) use journal::SpendJournal;
pub use plan::PlanUse;
pub use pricing::{
    dollars_per_mtok_to_microusd, dollars_to_microusd, CostBreakdown, ModelPricing, PricingTable,
};
pub use unpriced::WithoutPrice;
