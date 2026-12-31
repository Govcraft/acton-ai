#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod allowance;
pub mod budget;
pub mod ledger;
pub mod pricing;
mod room;

pub use acton_llm::Usage;
pub use allowance::Allowance;
pub use budget::{
    counted_tokens, crossings, decide, status, Budget, BudgetConfig, BudgetDecision, BudgetError,
    BudgetEvent, BudgetScope, BudgetStatus, DollarCap, ScopeStatus, SharedTokenCap, Spend,
    TokenStatus, TokensCapped, DEFAULT_WARN_AT_PERCENT,
};
pub use ledger::{LedgerError, SpendHold, SpendLedger, SpendRecord};
pub use pricing::{
    dollars_per_mtok_to_microusd, dollars_to_microusd, microusd_to_usd, CostBreakdown,
    ModelPricing, PricingTable, Usd,
};
pub use room::{room_taken, CapOn, RoomTaken};
