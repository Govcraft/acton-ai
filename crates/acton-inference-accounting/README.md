# acton-inference-accounting

Price model usage and check spending limits with deterministic functions.
The library uses integer micro-USD for comparisons and the shared `acton-llm`
usage type. It requires no network client, database or actor runtime.

Version 0.4 shares `Usage` with `acton-llm` 0.4. Update both dependencies
together when passing provider usage into the accounting library.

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

Version 0.2 uses `acton-llm` 0.2's `Usage` type. When upgrading a struct
literal, add `reasoning_tokens: 0` or use `..Usage::default()`. Existing
serialized reports default this field to zero. A provider that reports
800 output tokens including 300 reasoning tokens incurs the price of
800 output tokens. Pass the provider's totals directly to `Spend::from_usage`.

The caller stores the tallies and checks the budget before dispatch. A missing
rate for nonzero usage blocks new requests unless you opt into `allow_unpriced`.
Use `crossings` to detect threshold events between two snapshots and `status`
to report remaining headroom. Checks do not reserve funds for in-flight requests.

## Spending that survives a restart

`SpendLedger` keeps spending as a double-entry ledger built on
[beankeeper](https://crates.io/crates/beankeeper). Each request is a
`SpendRecord`, posted as a debit to its provider's expense account and a
credit to what is owed to providers. A record posted twice under the same key
is counted once. The ledger reads no clock and writes no file: store the
records yourself and rebuild with `SpendLedger::replay`.

```rust
use acton_inference_accounting::{Budget, BudgetDecision, SpendLedger, SpendRecord, Usage, decide};

let stored = vec![SpendRecord {
    key: "request-1".to_owned(),
    provider: "local".to_owned(),
    model: "qwen".to_owned(),
    usage: Usage::default(),
    cost_microusd: Some(1_000_000),
    posted_at_ms: 1_798_156_800_000,
    unsettled_hold: false,
    charged_tokens: None,
}];

let ledger = SpendLedger::replay(&stored)?;
let cap = Budget::usd(1.0).to_config()?;
assert!(matches!(decide(&cap, &ledger.spend(), "local"), BudgetDecision::Denied { .. }));
# Ok::<(), Box<dyn std::error::Error>>(())
```

The minimum Rust version is 1.91.
