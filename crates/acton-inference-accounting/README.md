# acton-inference-accounting

Price model usage and check spending limits with deterministic functions.
The library uses integer micro-USD for comparisons and the shared `acton-llm`
usage type. It requires no network client, database or actor runtime.

```rust
use acton_inference_accounting::{Budget, BudgetDecision, ModelPricing, PricingTable, Spend, Usage, decide};

let mut prices = PricingTable::new();
prices.insert("local", ModelPricing::from_dollars_per_mtok(2.0, 8.0));
let cap = Budget::usd(1.0).to_config()?;
let reports = [("local", Usage { input_tokens: 500_000, ..Usage::default() })];
let spend = Spend::from_usage(&prices, reports);
assert_eq!(spend.total_microusd(), 1_000_000);
assert!(matches!(decide(&cap, &spend, "local"), BudgetDecision::Denied { .. }));
# Ok::<(), acton_inference_accounting::BudgetError>(())
```

The caller stores the tallies and checks the budget before dispatch. A missing
rate for nonzero usage blocks new requests unless you opt into `allow_unpriced`.
Use `crossings` to detect threshold events between two snapshots and `status`
to report remaining headroom. Checks do not reserve funds for in-flight requests.
