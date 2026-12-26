### Added

- A budget can cap a provider in tokens: `[budget.provider_tokens]` in the config file, `Budget::provider_tokens` and `Budget::for_provider_tokens` in Rust. This is the cap for a provider with no price, such as a ChatGPT plan. It counts input, cached input and output from the usage the provider reports, warns at `warn_at_percent`, and refuses the next request with `ActonAIErrorKind::TokenCapReached` once it is reached. With a ledger file the count survives a restart and a request's worst case is set aside before it is sent (`TokenCapWouldBeExceeded`). `usage().budget` reports the standing under `provider_tokens`, and `on_budget_event` receives `BudgetEvent::TokenThresholdCrossed` and `BudgetEvent::TokensExceeded`.

- `acton-ai login chatgpt` sets the plan up for use. At a terminal it asks which model on the plan to use and adds the provider to the config file, and asks whether to use it when no provider is named if others are configured. `--model <MODEL>` and `--make-default` do the same without a question, `--no-setup` signs in only, and `--json` reports what was written under `provider`. The file gets a type and a model, never a token.

### Changed

- A dollar budget beside a ChatGPT plan with no token cap still does not launch, and the message now says to add a token cap and shows the lines to write. A provider with a token cap no longer needs prices or `allow_unpriced` beside a dollar cap.
- `acton-inference-accounting`: `BudgetDecision` gains `TokensSpent` and `TokensWouldExceed`, `SpendRecord` gains `charged_tokens`, `SpendHold` gains `bound_tokens` and `BudgetStatus` gains `provider_tokens`. Code that matches every decision or builds these records by hand needs the new arms and fields.
- A budget's ledger file moves to layout 2 when it is opened, which adds two columns and keeps every row. A build from before this change refuses a layout 2 file.
