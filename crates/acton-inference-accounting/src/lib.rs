#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod budget;
pub mod pricing;

pub use acton_llm::Usage;
pub use budget::{
    crossings, decide, status, Budget, BudgetConfig, BudgetDecision, BudgetError, BudgetEvent,
    BudgetScope, BudgetStatus, ScopeStatus, Spend, DEFAULT_WARN_AT_PERCENT,
};
pub use pricing::{
    dollars_per_mtok_to_microusd, dollars_to_microusd, microusd_to_usd, CostBreakdown,
    ModelPricing, PricingTable,
};
