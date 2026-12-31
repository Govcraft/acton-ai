//! Check a provider request against a snapshot of priced usage. The caller
//! supplies the snapshot and makes the dispatch decision. In-flight requests
//! can still finish after a threshold is reached.

use crate::pricing::{dollars_to_microusd, microusd_to_usd, PricingTable, Usd};
use crate::room::{CapOn, RoomTaken};
use acton_llm::Usage;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// The warning threshold applied when none is configured, as a percentage of
/// the cap.
pub const DEFAULT_WARN_AT_PERCENT: u8 = 80;

/// Renders micro-USD as dollars, for messages. Lossy; display only.
pub fn usd(microusd: u64) -> f64 {
    microusd_to_usd(microusd)
}

// =============================================================================
// Scope
// =============================================================================

/// Which ceiling a decision or event is about.
///
/// ```rust
/// use acton_inference_accounting::BudgetScope;
///
/// assert_eq!(BudgetScope::Total.to_string(), "total");
/// assert_eq!(
///     BudgetScope::Provider("claude".to_string()).to_string(),
///     "provider `claude`"
/// );
/// ```
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BudgetScope {
    /// The process-wide cap, across every provider.
    Total,
    /// The cap on one configured provider, named as it is in config.
    Provider(String),
    /// A cap that several providers share, by the name it was given.
    Shared(String),
}

impl fmt::Display for BudgetScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Total => write!(f, "total"),
            Self::Provider(name) => write!(f, "provider `{name}`"),
            Self::Shared(name) => f.write_str(name),
        }
    }
}

// =============================================================================
// Budget — the fluent, user-facing builder
// =============================================================================

/// An invalid spending limit or warning threshold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetError {
    /// Configuration field that failed validation.
    pub field: String,
    /// Reason the value was rejected.
    pub reason: String,
}

impl BudgetError {
    fn configuration(field: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            reason: reason.into(),
        }
    }
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.field, self.reason)
    }
}

impl std::error::Error for BudgetError {}

/// A spending ceiling, in dollars, as a caller writes it.
///
/// There is no way to build an empty `Budget`: every constructor installs a
/// cap, so "a budget that limits nothing" is unrepresentable rather than
/// something to discover at launch.
///
/// ```rust
/// use acton_inference_accounting::Budget;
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
    total_usd: Option<f64>,
    providers: BTreeMap<String, f64>,
    /// Caps counted in tokens, for providers whose usage has no price.
    provider_tokens: BTreeMap<String, u64>,
    /// Caps counted in tokens that several providers share, by name.
    shared_tokens: BTreeMap<String, SharedTokenCap>,
    warn_at_percent: u8,
    allow_unpriced: bool,
}

/// A cap in tokens on what several providers use together.
///
/// For providers that draw on one allowance, such as those on one
/// subscription. See [`Budget::shared_tokens`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedTokenCap {
    providers: BTreeSet<String>,
    limit_tokens: u64,
}

impl SharedTokenCap {
    /// The providers whose tokens count against it, in name order.
    pub fn providers(&self) -> impl Iterator<Item = &str> {
        self.providers.iter().map(String::as_str)
    }

    /// Whether what `provider` uses counts against it.
    #[must_use]
    pub fn covers(&self, provider: &str) -> bool {
        self.providers.contains(provider)
    }

    /// The cap, in tokens.
    #[must_use]
    pub fn limit_tokens(&self) -> u64 {
        self.limit_tokens
    }
}

impl Budget {
    /// A process-wide cap of `dollars`, across every provider.
    ///
    /// ```rust
    /// use acton_inference_accounting::Budget;
    ///
    /// let budget = Budget::usd(5.00);
    /// assert_eq!(budget.to_config().unwrap().total_microusd(), Some(5_000_000));
    /// ```
    #[must_use]
    pub fn usd(dollars: f64) -> Self {
        Self {
            total_usd: Some(dollars),
            providers: BTreeMap::new(),
            provider_tokens: BTreeMap::new(),
            shared_tokens: BTreeMap::new(),
            warn_at_percent: DEFAULT_WARN_AT_PERCENT,
            allow_unpriced: false,
        }
    }

    /// A cap on one provider, with no process-wide ceiling.
    ///
    /// Use this — rather than a `Budget::new()` that limits nothing — when
    /// only individual providers need bounding.
    ///
    /// ```rust
    /// use acton_inference_accounting::Budget;
    ///
    /// let budget = Budget::for_provider("claude", 2.00).provider("local", 0.25);
    /// let config = budget.to_config().unwrap();
    ///
    /// assert_eq!(config.total_microusd(), None);
    /// assert_eq!(config.provider_limit("claude"), Some(2_000_000));
    /// ```
    #[must_use]
    pub fn for_provider(name: impl Into<String>, dollars: f64) -> Self {
        let mut providers = BTreeMap::new();
        providers.insert(name.into(), dollars);
        Self {
            total_usd: None,
            providers,
            provider_tokens: BTreeMap::new(),
            shared_tokens: BTreeMap::new(),
            warn_at_percent: DEFAULT_WARN_AT_PERCENT,
            allow_unpriced: false,
        }
    }

    /// A cap on one provider counted in tokens, with no dollar ceiling.
    ///
    /// For a provider whose usage has no price, such as a subscription plan.
    /// See [`Budget::provider_tokens`].
    #[must_use]
    pub fn for_provider_tokens(name: impl Into<String>, tokens: u64) -> Self {
        let mut provider_tokens = BTreeMap::new();
        provider_tokens.insert(name.into(), tokens);
        Self {
            total_usd: None,
            providers: BTreeMap::new(),
            provider_tokens,
            shared_tokens: BTreeMap::new(),
            warn_at_percent: DEFAULT_WARN_AT_PERCENT,
            allow_unpriced: false,
        }
    }

    /// Caps one provider at `tokens`, counted from the usage it reports:
    /// input, cached input and output together.
    ///
    /// This is the cap for a provider with no price, where a dollar cap
    /// would never be reached. Such a provider no longer counts as a blind
    /// spot, and the dollar caps keep covering the priced providers only.
    #[must_use]
    pub fn provider_tokens(mut self, name: impl Into<String>, tokens: u64) -> Self {
        self.provider_tokens.insert(name.into(), tokens);
        self
    }

    /// A cap in tokens that several providers share, with no other ceiling.
    /// See [`Budget::shared_tokens`].
    #[must_use]
    pub fn for_shared_tokens(
        name: impl Into<String>,
        providers: impl IntoIterator<Item = String>,
        tokens: u64,
    ) -> Self {
        Self {
            total_usd: None,
            providers: BTreeMap::new(),
            provider_tokens: BTreeMap::new(),
            shared_tokens: BTreeMap::new(),
            warn_at_percent: DEFAULT_WARN_AT_PERCENT,
            allow_unpriced: false,
        }
        .shared_tokens(name, providers, tokens)
    }

    /// Caps what `providers` use together at `tokens`, counted as
    /// [`Budget::provider_tokens`] counts them.
    ///
    /// The name is what a refusal and an event call the cap, so give it one
    /// that a person recognizes. A provider can have a cap of its own as
    /// well, and is refused when either is spent. Repeatable; the last cap
    /// for a given name wins.
    ///
    /// ```rust
    /// use acton_inference_accounting::Budget;
    ///
    /// let members = ["fast", "careful"].map(String::from);
    /// let budget = Budget::for_shared_tokens("my plan", members, 2_000_000);
    /// let config = budget.to_config().unwrap();
    ///
    /// assert!(config.is_token_capped("fast"));
    /// assert!(!config.is_token_capped("other"));
    /// ```
    #[must_use]
    pub fn shared_tokens(
        mut self,
        name: impl Into<String>,
        providers: impl IntoIterator<Item = String>,
        tokens: u64,
    ) -> Self {
        let cap = SharedTokenCap {
            providers: providers.into_iter().collect(),
            limit_tokens: tokens,
        };
        self.shared_tokens.insert(name.into(), cap);
        self
    }

    /// Sets (or replaces) the process-wide cap.
    ///
    /// ```rust
    /// use acton_inference_accounting::Budget;
    ///
    /// let budget = Budget::for_provider("claude", 2.00).total_usd(5.00);
    /// assert_eq!(budget.to_config().unwrap().total_microusd(), Some(5_000_000));
    /// ```
    #[must_use]
    pub fn total_usd(mut self, dollars: f64) -> Self {
        self.total_usd = Some(dollars);
        self
    }

    /// Adds a cap on one configured provider. Repeatable; the last value for
    /// a given name wins.
    ///
    /// Use the same name as the pricing table and the usage tallies.
    ///
    /// ```rust
    /// use acton_inference_accounting::Budget;
    ///
    /// let budget = Budget::usd(5.00).provider("claude", 2.00);
    /// assert_eq!(
    ///     budget.to_config().unwrap().provider_limit("claude"),
    ///     Some(2_000_000)
    /// );
    /// ```
    #[must_use]
    pub fn provider(mut self, name: impl Into<String>, dollars: f64) -> Self {
        self.providers.insert(name.into(), dollars);
        self
    }

    /// Warns once per scope when spending crosses this percentage of a cap.
    ///
    /// Defaults to [`DEFAULT_WARN_AT_PERCENT`]. `0` disables warnings without
    /// disabling enforcement.
    ///
    /// ```rust
    /// use acton_inference_accounting::Budget;
    ///
    /// let quiet = Budget::usd(5.00).warn_at_percent(0);
    /// assert_eq!(quiet.to_config().unwrap().warn_at_percent(), 0);
    /// ```
    #[must_use]
    pub fn warn_at_percent(mut self, percent: u8) -> Self {
        self.warn_at_percent = percent;
        self
    }

    /// Counts usage that cannot be priced as `$0` instead of refusing it.
    ///
    /// Use only when missing rates mean zero cost, such as a local model.
    ///
    /// ```rust
    /// use acton_inference_accounting::Budget;
    ///
    /// let budget = Budget::usd(5.00).allow_unpriced();
    /// assert!(budget.to_config().unwrap().allow_unpriced());
    /// ```
    #[must_use]
    pub fn allow_unpriced(mut self) -> Self {
        self.allow_unpriced = true;
        self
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
    /// use acton_inference_accounting::Budget;
    ///
    /// assert!(Budget::usd(5.00).to_config().is_ok());
    /// assert!(Budget::usd(f64::NAN).to_config().is_err());
    /// assert!(Budget::usd(5.00).warn_at_percent(120).to_config().is_err());
    /// ```
    pub fn to_config(&self) -> Result<BudgetConfig, BudgetError> {
        if self.warn_at_percent > 100 {
            return Err(BudgetError::configuration(
                "budget.warn_at_percent",
                format!(
                    "warning threshold {} is above 100%; pass a percentage of the cap (0 disables \
                     warnings)",
                    self.warn_at_percent
                ),
            ));
        }

        let total_microusd = match self.total_usd {
            Some(dollars) => Some(validated_microusd("budget.total_usd", dollars)?),
            None => None,
        };

        let mut providers = BTreeMap::new();
        for (name, dollars) in &self.providers {
            let field = format!("budget.providers.{name}");
            providers.insert(name.clone(), validated_microusd(&field, *dollars)?);
        }

        if total_microusd.is_none()
            && providers.is_empty()
            && self.provider_tokens.is_empty()
            && self.shared_tokens.is_empty()
        {
            return Err(BudgetError::configuration(
                "budget",
                "a budget with no cap limits nothing; set total_usd, or at least one \
                 per-provider cap",
            ));
        }

        Ok(BudgetConfig {
            total_microusd,
            providers,
            provider_tokens: self.provider_tokens.clone(),
            shared_tokens: self.shared_tokens.clone(),
            warn_at_percent: self.warn_at_percent,
            allow_unpriced: self.allow_unpriced,
            services: BTreeMap::new(),
        })
    }
}

/// Rejects a nonsensical dollar amount rather than clamping it.
///
/// [`dollars_to_microusd`] clamps negatives and NaN to `0`, which is right for
/// a price (free) and wrong for a cap: a `$0` ceiling refuses every request,
/// so a typo would silently produce a runtime that does nothing.
fn validated_microusd(field: &str, dollars: f64) -> Result<u64, BudgetError> {
    if !dollars.is_finite() {
        return Err(BudgetError::configuration(
            field,
            format!("{dollars} is not a finite dollar amount"),
        ));
    }
    if dollars < 0.0 {
        return Err(BudgetError::configuration(
            field,
            format!("a cap cannot be negative (got {dollars})"),
        ));
    }
    Ok(dollars_to_microusd(dollars))
}

// =============================================================================
// BudgetConfig — the validated, integer form the actor stores
// =============================================================================

/// A validated budget in integer micro-USD: what the accountant enforces.
///
/// Produced by [`Budget::to_config`] or by the `[budget]` section of a config
/// file. Construct it through those; the fields are deliberately private so a
/// cap cannot be assembled without passing validation.
///
/// ```rust
/// use acton_inference_accounting::Budget;
///
/// let config = Budget::usd(5.00).provider("claude", 2.00).to_config().unwrap();
///
/// assert_eq!(config.total_microusd(), Some(5_000_000));
/// assert_eq!(config.provider_limit("claude"), Some(2_000_000));
/// assert_eq!(config.provider_limit("nobody"), None);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetConfig {
    total_microusd: Option<u64>,
    providers: BTreeMap<String, u64>,
    provider_tokens: BTreeMap<String, u64>,
    shared_tokens: BTreeMap<String, SharedTokenCap>,
    warn_at_percent: u8,
    allow_unpriced: bool,
    /// The provider that others belong to, by their name. See
    /// [`Self::with_services`].
    services: BTreeMap<String, String>,
}

impl BudgetConfig {
    /// Says which providers belong to another one, each as its own name and
    /// the name of the one it belongs to. A cap on that one then counts
    /// them too, beside any cap of their own.
    ///
    /// For a service that is set up once and serves several models, each of
    /// which is a provider here. A provider that is no longer set up but has
    /// spent something is named as well, so that its spending goes on
    /// counting. Those named before stay, unless named again.
    ///
    /// ```rust
    /// use acton_inference_accounting::Budget;
    ///
    /// let config = Budget::for_provider("claude", 2.00)
    ///     .to_config()
    ///     .unwrap()
    ///     .with_services([("claude/opus".to_owned(), "claude".to_owned())]);
    ///
    /// assert!(config.counts("claude", "claude/opus"));
    /// assert!(!config.counts("claude", "claude/other"));
    /// ```
    #[must_use]
    pub fn with_services(mut self, services: impl IntoIterator<Item = (String, String)>) -> Self {
        self.services.extend(services);
        self
    }

    /// The provider that `provider` belongs to, which is itself unless
    /// [`with_services`](Self::with_services) said otherwise.
    #[must_use]
    pub fn service_of<'a>(&'a self, provider: &'a str) -> &'a str {
        self.services.get(provider).map_or(provider, String::as_str)
    }

    /// Whether a cap on `capped` counts what `provider` uses: it is that
    /// provider, or belongs to it.
    #[must_use]
    pub fn counts(&self, capped: &str, provider: &str) -> bool {
        capped == provider || capped == self.service_of(provider)
    }

    /// The names whose caps count what `provider` uses, the nearest first.
    fn capped_as<'a>(&'a self, provider: &'a str) -> impl Iterator<Item = &'a str> {
        let service = self.service_of(provider);
        std::iter::once(provider).chain((service != provider).then_some(service))
    }

    /// The caps in dollars that count what `provider` uses, each by the name
    /// it is on, the nearest first.
    pub fn dollar_caps_on<'a>(&'a self, provider: &'a str) -> impl Iterator<Item = (&'a str, u64)> {
        self.capped_as(provider)
            .filter_map(|name| Some((name, self.provider_limit(name)?)))
    }

    /// The caps in tokens that count what `provider` uses, each by the name
    /// it is on, the nearest first. Not those that several providers share
    /// under a name of the cap's own.
    pub fn token_caps_on<'a>(&'a self, provider: &'a str) -> impl Iterator<Item = (&'a str, u64)> {
        self.capped_as(provider)
            .filter_map(|name| Some((name, self.provider_token_limit(name)?)))
    }

    /// Whether the shared `cap` counts what `provider` uses: it names the
    /// provider, or the one it belongs to.
    #[must_use]
    pub fn shares(&self, cap: &SharedTokenCap, provider: &str) -> bool {
        self.capped_as(provider).any(|name| cap.covers(name))
    }

    /// The token cap on `provider`, if it has one.
    #[must_use]
    pub fn provider_token_limit(&self, provider: &str) -> Option<u64> {
        self.provider_tokens.get(provider).copied()
    }

    /// The providers that have a token cap, in name order.
    pub fn token_capped_providers(&self) -> impl Iterator<Item = &str> {
        self.provider_tokens.keys().map(String::as_str)
    }

    /// The caps in tokens that several providers share, by name.
    pub fn shared_token_caps(&self) -> impl Iterator<Item = (&str, &SharedTokenCap)> {
        self.shared_tokens
            .iter()
            .map(|(name, cap)| (name.as_str(), cap))
    }

    /// Whether a cap in tokens counts what `provider` uses, its own or one
    /// it shares.
    #[must_use]
    pub fn is_token_capped(&self, provider: &str) -> bool {
        self.token_caps_on(provider).next().is_some()
            || self
                .shared_tokens
                .values()
                .any(|cap| self.shares(cap, provider))
    }

    /// Says which providers share the cap called `name`, for a program that
    /// learns that after the cap was read. Nothing changes when no shared
    /// cap has that name.
    #[must_use]
    pub fn shared_by(mut self, name: &str, providers: impl IntoIterator<Item = String>) -> Self {
        if let Some(cap) = self.shared_tokens.get_mut(name) {
            cap.providers = providers.into_iter().collect();
        }
        self
    }

    /// Whether any cap is counted in dollars. Without one, no provider
    /// needs a price.
    #[must_use]
    pub fn has_dollar_cap(&self) -> bool {
        self.total_microusd.is_some() || !self.providers.is_empty()
    }

    /// The process-wide cap, when one is set.
    #[must_use]
    pub fn total_microusd(&self) -> Option<u64> {
        self.total_microusd
    }

    /// The cap on one configured provider, when one is set.
    #[must_use]
    pub fn provider_limit(&self, provider: &str) -> Option<u64> {
        self.providers.get(provider).copied()
    }

    /// Every provider name this budget caps, in sorted order.
    pub fn capped_providers(&self) -> impl Iterator<Item = &str> {
        self.providers.keys().map(String::as_str)
    }

    /// The warning threshold, as a percentage of each cap. `0` disables
    /// warnings.
    #[must_use]
    pub fn warn_at_percent(&self) -> u8 {
        self.warn_at_percent
    }

    /// Whether usage that cannot be priced counts as `$0` instead of refusing
    /// the next request.
    #[must_use]
    pub fn allow_unpriced(&self) -> bool {
        self.allow_unpriced
    }
}

// =============================================================================
// Spend — priced tallies, split by scope
// =============================================================================

/// What has been spent so far, priced and split by scope.
///
/// Build a new snapshot when usage or pricing changes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Spend {
    /// Priced spend across every provider that could be priced.
    total_microusd: u64,
    /// Priced spend per configured provider name.
    by_provider: BTreeMap<String, u64>,
    /// Providers that recorded usage no pricing could be found for, sorted.
    unpriced: Vec<String>,
    /// Tokens counted per provider, priced or not. See [`counted_tokens`].
    pub(crate) tokens: BTreeMap<String, u64>,
}

/// The tokens a report counts for against a token cap: input, cached input
/// read and written, and output. Reasoning is already part of the output.
#[must_use]
pub fn counted_tokens(usage: &Usage) -> u64 {
    usage
        .input_tokens
        .saturating_add(usage.cache_read_tokens)
        .saturating_add(usage.cache_creation_tokens)
        .saturating_add(usage.output_tokens)
}

impl Spend {
    /// Price a snapshot of usage. Combine reports by provider before rounding
    /// to whole micro-USD so that splitting one request never reduces its cost.
    #[must_use]
    pub fn from_usage<'a>(
        pricing: &PricingTable,
        reports: impl IntoIterator<Item = (&'a str, Usage)>,
    ) -> Self {
        let mut totals = BTreeMap::<&str, Usage>::new();
        for (name, usage) in reports {
            *totals.entry(name).or_default() += usage;
        }
        let mut spend = Self::default();
        for (name, usage) in totals {
            let tokens = counted_tokens(&usage);
            if tokens > 0 {
                spend.tokens.insert(name.to_owned(), tokens);
            }
            match pricing.cost_for(name, &usage) {
                Some(cost) => {
                    spend
                        .by_provider
                        .insert(name.to_owned(), cost.total_microusd);
                    spend.total_microusd = spend.total_microusd.saturating_add(cost.total_microusd);
                }
                None if !usage.is_empty() => spend.unpriced.push(name.to_owned()),
                None => {}
            }
        }
        spend
    }

    /// Builds a snapshot from amounts that are already priced, such as the
    /// balances of a [`SpendLedger`](crate::SpendLedger).
    ///
    /// Amounts for the same provider are added together.
    #[must_use]
    pub fn from_priced(
        priced: impl IntoIterator<Item = (String, u64)>,
        unpriced: impl IntoIterator<Item = String>,
    ) -> Self {
        let mut spend = Self::default();
        for (name, microusd) in priced {
            let slot = spend.by_provider.entry(name).or_default();
            *slot = slot.saturating_add(microusd);
            spend.total_microusd = spend.total_microusd.saturating_add(microusd);
        }
        spend.unpriced = unpriced.into_iter().collect();
        spend.unpriced.sort();
        spend.unpriced.dedup();
        spend
    }

    /// Sum of the priced usage across providers in micro-USD.
    #[must_use]
    pub fn total_microusd(&self) -> u64 {
        self.total_microusd
    }

    /// Providers with nonzero usage and missing rates, in name order.
    #[must_use]
    pub fn unpriced(&self) -> &[String] {
        &self.unpriced
    }

    #[must_use]
    /// Spend attributed to one provider, `0` when it has recorded nothing.
    pub fn for_provider(&self, provider: &str) -> u64 {
        self.by_provider.get(provider).copied().unwrap_or(0)
    }

    /// Adds the tokens counted per provider to a snapshot built from a
    /// ledger. Amounts for one provider add up.
    #[must_use]
    pub fn with_tokens(mut self, tokens: impl IntoIterator<Item = (String, u64)>) -> Self {
        for (name, count) in tokens {
            let slot = self.tokens.entry(name).or_default();
            *slot = slot.saturating_add(count);
        }
        self
    }

    /// Tokens counted for `provider`, or zero if it reported none.
    #[must_use]
    pub fn tokens_for(&self, provider: &str) -> u64 {
        self.tokens.get(provider).copied().unwrap_or(0)
    }

    /// Tokens counted for all the providers that share `cap`, one of
    /// `config`'s.
    #[must_use]
    pub fn tokens_under(&self, config: &BudgetConfig, cap: &SharedTokenCap) -> u64 {
        sum_of(&self.tokens, |name| config.shares(cap, name))
    }

    /// What a cap of `config` on `capped` counts, in micro-USD: that
    /// provider's spending and that of every provider belonging to it.
    #[must_use]
    pub fn microusd_against(&self, config: &BudgetConfig, capped: &str) -> u64 {
        sum_of(&self.by_provider, |name| config.counts(capped, name))
    }

    /// What a token cap of `config` on `capped` counts: that provider's
    /// tokens and those of every provider belonging to it.
    #[must_use]
    pub fn tokens_against(&self, config: &BudgetConfig, capped: &str) -> u64 {
        sum_of(&self.tokens, |name| config.counts(capped, name))
    }

    /// The providers whose unpriced usage no cap of `config` covers: those
    /// that no token cap counts, while a dollar cap exists to be blind to them.
    #[must_use]
    pub fn uncovered(&self, config: &BudgetConfig) -> Vec<String> {
        if !config.has_dollar_cap() {
            return Vec::new();
        }
        self.unpriced
            .iter()
            .filter(|name| !config.is_token_capped(name))
            .cloned()
            .collect()
    }
}

/// Adds up the amounts of the names that `counts` is true for.
pub(crate) fn sum_of(amounts: &BTreeMap<String, u64>, counts: impl Fn(&str) -> bool) -> u64 {
    amounts
        .iter()
        .filter(|(name, _)| counts(name))
        .fold(0, |sum, (_, amount)| sum.saturating_add(*amount))
}

// =============================================================================
// Decisions
// =============================================================================

/// Permission to dispatch the next request.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum BudgetDecision {
    /// Nothing is over its cap; the request may go out.
    Allowed,
    /// A cap has been reached. `spent_microusd` is the spend in the violated
    /// scope, not the grand total.
    Denied {
        /// Which ceiling was hit.
        scope: BudgetScope,
        /// The ceiling, in micro-USD.
        limit_microusd: u64,
        /// Spend in that scope, in micro-USD.
        spent_microusd: u64,
    },
    /// Usage exists that cannot be priced, so no cap can be trusted.
    ///
    /// Fail-closed belt and braces for reports from providers absent from
    /// config; the launch-time check catches the ordinary case. Silenced by
    /// [`Budget::allow_unpriced`].
    Unpriced {
        /// The providers whose usage could not be priced, sorted.
        providers: Vec<String>,
    },
    /// Nothing is over its cap yet, but this request could take it over.
    /// Returned when money is set aside per request; [`decide`] never
    /// returns it.
    WouldExceed {
        /// Which ceiling the request could cross.
        scope: BudgetScope,
        /// The ceiling, in micro-USD.
        limit_microusd: u64,
        /// What is spent in that scope plus what is set aside for requests
        /// in flight, in micro-USD.
        committed_microusd: u64,
        /// The most this request could cost, in micro-USD.
        request_microusd: u64,
    },
    /// A provider's token cap is spent.
    TokensSpent {
        /// The provider the cap is on.
        provider: String,
        /// The cap, in tokens.
        limit_tokens: u64,
        /// Tokens counted so far.
        spent_tokens: u64,
    },
    /// The request could take a provider past its token cap.
    TokensWouldExceed {
        /// The provider the cap is on.
        provider: String,
        /// The cap, in tokens.
        limit_tokens: u64,
        /// Tokens counted, plus those set aside for requests in flight.
        committed_tokens: u64,
        /// The most this request can use.
        request_tokens: u64,
    },
    /// A cap in tokens that the provider shares with others is spent.
    SharedTokensSpent {
        /// The name of the cap.
        cap: String,
        /// The cap, in tokens.
        limit_tokens: u64,
        /// Tokens counted so far, for all who share it.
        spent_tokens: u64,
    },
    /// The request could take the providers that share a cap in tokens past
    /// it.
    SharedTokensWouldExceed {
        /// The name of the cap.
        cap: String,
        /// The cap, in tokens.
        limit_tokens: u64,
        /// Tokens counted, plus those set aside for requests in flight, for
        /// all who share it.
        committed_tokens: u64,
        /// The most this request can use.
        request_tokens: u64,
    },
    /// Other requests are on their way and could use up what is left under
    /// a cap, so there may be no room for this one beside them. It would go
    /// out if it were alone. [`room_taken`](crate::room_taken) decides it,
    /// and [`decide`] never returns it.
    OthersOnTheirWay(RoomTaken),
    /// What the part of the work that the request belongs to may use is used
    /// up. See [`Allowance::reached`](crate::Allowance::reached).
    AllowanceSpent {
        /// Which limit, and what it is counted in.
        cap: CapOn,
        /// The limit.
        limit: u64,
        /// What is spent of it.
        spent: u64,
    },
    /// The part of the work that the request belongs to has a limit in
    /// dollars alone, which would not see what the provider costs.
    AllowanceNeedsPrice {
        /// What a person calls the part of the work.
        allowance: String,
        /// The provider without a price.
        provider: String,
    },
    /// The part of the work that the request belongs to is over, and nobody
    /// counts for it any more.
    AllowanceClosed,
    /// The budget keeps a ledger file and a write to it failed, so spend
    /// would be forgotten by the next process. [`decide`] never returns
    /// this; whoever owns the file does.
    LedgerUnavailable {
        /// Where the ledger file is.
        ledger: String,
        /// What went wrong.
        reason: String,
    },
}

/// Decides whether one more request to `provider` may go out.
///
/// Pure: every input is an argument. Precedence is most-specific-first — when
/// both a provider cap and the total cap are breached, the provider one is
/// reported, because that is the knob that has to change.
pub fn decide(config: &BudgetConfig, spend: &Spend, provider: &str) -> BudgetDecision {
    if !config.allow_unpriced {
        let providers = spend.uncovered(config);
        if !providers.is_empty() {
            return BudgetDecision::Unpriced { providers };
        }
    }

    for (name, limit) in config.token_caps_on(provider) {
        let spent = spend.tokens_against(config, name);
        if spent >= limit {
            return BudgetDecision::TokensSpent {
                provider: name.to_string(),
                limit_tokens: limit,
                spent_tokens: spent,
            };
        }
    }

    for (name, cap) in config.shared_token_caps() {
        let spent = spend.tokens_under(config, cap);
        if config.shares(cap, provider) && spent >= cap.limit_tokens() {
            return BudgetDecision::SharedTokensSpent {
                cap: name.to_string(),
                limit_tokens: cap.limit_tokens(),
                spent_tokens: spent,
            };
        }
    }

    for (name, limit) in config.dollar_caps_on(provider) {
        let spent = spend.microusd_against(config, name);
        if spent >= limit {
            return BudgetDecision::Denied {
                scope: BudgetScope::Provider(name.to_string()),
                limit_microusd: limit,
                spent_microusd: spent,
            };
        }
    }

    if let Some(limit) = config.total_microusd {
        if spend.total_microusd >= limit {
            return BudgetDecision::Denied {
                scope: BudgetScope::Total,
                limit_microusd: limit,
                spent_microusd: spend.total_microusd,
            };
        }
    }

    BudgetDecision::Allowed
}

// =============================================================================
// Events
// =============================================================================

/// Broadcast when spending crosses a threshold on the way up.
///
/// Each variant fires **once per scope**: crossings are computed from the
/// spend before and after each report is folded in, and spend only ever
/// grows, so a threshold can be crossed exactly once.
///
/// ```rust
/// use acton_inference_accounting::{BudgetEvent, BudgetScope};
///
/// let event = BudgetEvent::Exceeded {
///     scope: BudgetScope::Total,
///     limit_microusd: 5_000_000,
///     spent_microusd: 5_400_000,
/// };
///
/// assert!(event.to_string().contains("total"));
/// assert_eq!(event.scope(), &BudgetScope::Total);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum BudgetEvent {
    /// Spending crossed the configured warning threshold for a scope.
    ThresholdCrossed {
        /// Which ceiling the warning is about.
        scope: BudgetScope,
        /// Percentage of the cap now used, floored. Can exceed 100 when a
        /// single report jumps past both the warning and the cap.
        percent_used: u32,
        /// The ceiling, in micro-USD.
        limit_microusd: u64,
        /// Spend in that scope, in micro-USD.
        spent_microusd: u64,
    },
    /// Spending reached or passed a cap. Further requests in that scope are
    /// refused.
    Exceeded {
        /// Which ceiling was reached.
        scope: BudgetScope,
        /// The ceiling, in micro-USD.
        limit_microusd: u64,
        /// Spend in that scope, in micro-USD.
        spent_microusd: u64,
    },
    /// The tokens counted for a provider, or for those that share a cap,
    /// crossed the warning threshold of that token cap.
    TokenThresholdCrossed {
        /// Which cap the warning is about.
        scope: BudgetScope,
        /// Percentage of the cap now used, floored.
        percent_used: u32,
        /// The cap, in tokens.
        limit_tokens: u64,
        /// Tokens counted so far.
        spent_tokens: u64,
    },
    /// The tokens counted for a provider, or for those that share a cap,
    /// reached or passed that token cap. Further requests under it are
    /// refused.
    TokensExceeded {
        /// Which cap was reached.
        scope: BudgetScope,
        /// The cap, in tokens.
        limit_tokens: u64,
        /// Tokens counted so far.
        spent_tokens: u64,
    },
}

impl BudgetEvent {
    /// Which ceiling this event concerns.
    #[must_use]
    pub fn scope(&self) -> &BudgetScope {
        match self {
            Self::ThresholdCrossed { scope, .. }
            | Self::Exceeded { scope, .. }
            | Self::TokenThresholdCrossed { scope, .. }
            | Self::TokensExceeded { scope, .. } => scope,
        }
    }
}

impl fmt::Display for BudgetEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ThresholdCrossed {
                scope,
                percent_used,
                limit_microusd,
                spent_microusd,
            } => write!(
                f,
                "{scope} budget at {percent_used}%: {} of {}",
                Usd::from_microusd(*spent_microusd),
                Usd::from_microusd(*limit_microusd)
            ),
            Self::Exceeded {
                scope,
                limit_microusd,
                spent_microusd,
            } => write!(
                f,
                "{scope} budget exceeded: {} of {}",
                Usd::from_microusd(*spent_microusd),
                Usd::from_microusd(*limit_microusd)
            ),
            Self::TokenThresholdCrossed {
                scope,
                percent_used,
                limit_tokens,
                spent_tokens,
            } => write!(
                f,
                "{scope} token cap at {percent_used}%: {spent_tokens} of {limit_tokens} tokens"
            ),
            Self::TokensExceeded {
                scope,
                limit_tokens,
                spent_tokens,
            } => write!(
                f,
                "{scope} token cap reached: {spent_tokens} of {limit_tokens} tokens"
            ),
        }
    }
}

/// Percentage of `limit` that `spent` represents, floored.
///
/// A zero cap has no meaningful ratio: it reads as `0` while nothing has been
/// spent and `100` the moment anything has, which is what makes a `$0` budget
/// emit its crossing exactly once like any other.
fn percent_used(spent: u64, limit: u64) -> u32 {
    if limit == 0 {
        return u32::from(spent > 0) * 100;
    }
    let percent = u128::from(spent) * 100 / u128::from(limit);
    u32::try_from(percent).unwrap_or(u32::MAX)
}

/// Detects the thresholds crossed between two spend states.
///
/// Pure, and free of any "already fired" bookkeeping: spend is monotonic, so
/// asking "was it below and is it now at or above" answers "is this the
/// crossing" exactly once per scope, however many reports arrive afterwards.
pub fn crossings(config: &BudgetConfig, before: &Spend, after: &Spend) -> Vec<BudgetEvent> {
    let mut events = Vec::new();

    if let Some(limit) = config.total_microusd {
        scope_crossings(
            &BudgetScope::Total,
            limit,
            before.total_microusd,
            after.total_microusd,
            config.warn_at_percent,
            &mut events,
        );
    }

    for (name, limit) in &config.providers {
        scope_crossings(
            &BudgetScope::Provider(name.clone()),
            *limit,
            before.microusd_against(config, name),
            after.microusd_against(config, name),
            config.warn_at_percent,
            &mut events,
        );
    }

    for (name, limit) in &config.provider_tokens {
        token_crossings(
            BudgetScope::Provider(name.clone()),
            *limit,
            before.tokens_against(config, name),
            after.tokens_against(config, name),
            config.warn_at_percent,
            &mut events,
        );
    }

    for (name, cap) in &config.shared_tokens {
        token_crossings(
            BudgetScope::Shared(name.clone()),
            cap.limit_tokens,
            before.tokens_under(config, cap),
            after.tokens_under(config, cap),
            config.warn_at_percent,
            &mut events,
        );
    }

    events
}

/// Appends the events one token cap crossed between `before` and `after`.
fn token_crossings(
    scope: BudgetScope,
    limit: u64,
    before: u64,
    after: u64,
    warn_at_percent: u8,
    events: &mut Vec<BudgetEvent>,
) {
    let before_percent = percent_used(before, limit);
    let after_percent = percent_used(after, limit);

    let warn = u32::from(warn_at_percent);
    if warn > 0 && before_percent < warn && after_percent >= warn {
        events.push(BudgetEvent::TokenThresholdCrossed {
            scope: scope.clone(),
            percent_used: after_percent,
            limit_tokens: limit,
            spent_tokens: after,
        });
    }

    if before_percent < 100 && after_percent >= 100 {
        events.push(BudgetEvent::TokensExceeded {
            scope,
            limit_tokens: limit,
            spent_tokens: after,
        });
    }
}

/// Appends the events one scope crossed between `before` and `after`.
fn scope_crossings(
    scope: &BudgetScope,
    limit: u64,
    before: u64,
    after: u64,
    warn_at_percent: u8,
    events: &mut Vec<BudgetEvent>,
) {
    let before_percent = percent_used(before, limit);
    let after_percent = percent_used(after, limit);

    let warn = u32::from(warn_at_percent);
    if warn > 0 && before_percent < warn && after_percent >= warn {
        events.push(BudgetEvent::ThresholdCrossed {
            scope: scope.clone(),
            percent_used: after_percent,
            limit_microusd: limit,
            spent_microusd: after,
        });
    }

    if before_percent < 100 && after_percent >= 100 {
        events.push(BudgetEvent::Exceeded {
            scope: scope.clone(),
            limit_microusd: limit,
            spent_microusd: after,
        });
    }
}

// =============================================================================
// Status
// =============================================================================

/// How much of one cap has been used.
///
/// ```rust
/// use acton_inference_accounting::ScopeStatus;
///
/// let status = ScopeStatus {
///     limit_microusd: 5_000_000,
///     spent_microusd: 1_250_000,
/// };
///
/// assert_eq!(status.percent_used(), 25);
/// assert_eq!(status.remaining_microusd(), 3_750_000);
/// assert!((status.remaining_usd() - 3.75).abs() < 1e-9);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeStatus {
    /// The ceiling, in micro-USD.
    pub limit_microusd: u64,
    /// Spend against it, in micro-USD.
    pub spent_microusd: u64,
}

impl ScopeStatus {
    /// Headroom left, saturating at zero once the cap is passed.
    #[must_use]
    pub fn remaining_microusd(&self) -> u64 {
        self.limit_microusd.saturating_sub(self.spent_microusd)
    }

    /// Percentage of the cap used, floored. Can exceed 100.
    #[must_use]
    pub fn percent_used(&self) -> u32 {
        percent_used(self.spent_microusd, self.limit_microusd)
    }

    /// Whether the cap has been reached, and further requests refused.
    #[must_use]
    pub fn is_exceeded(&self) -> bool {
        self.spent_microusd >= self.limit_microusd
    }

    /// The ceiling in dollars, for display.
    #[must_use]
    pub fn limit_usd(&self) -> f64 {
        microusd_to_usd(self.limit_microusd)
    }

    /// Spend in dollars, for display.
    #[must_use]
    pub fn spent_usd(&self) -> f64 {
        microusd_to_usd(self.spent_microusd)
    }

    /// Headroom in dollars, for display.
    #[must_use]
    pub fn remaining_usd(&self) -> f64 {
        microusd_to_usd(self.remaining_microusd())
    }
}

/// Where one provider, or all that share a cap, stands against a token cap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenStatus {
    /// The cap, in tokens.
    pub limit_tokens: u64,
    /// Tokens counted so far.
    pub spent_tokens: u64,
}

impl TokenStatus {
    /// Tokens left before the cap is reached.
    #[must_use]
    pub fn remaining_tokens(&self) -> u64 {
        self.limit_tokens.saturating_sub(self.spent_tokens)
    }

    /// Percentage of the cap used, floored.
    #[must_use]
    pub fn percent_used(&self) -> u32 {
        percent_used(self.spent_tokens, self.limit_tokens)
    }

    /// Whether the cap is reached.
    #[must_use]
    pub fn is_exceeded(&self) -> bool {
        self.spent_tokens >= self.limit_tokens
    }
}

/// A cap in dollars that holds a provider, and where it stands.
///
/// Read it from [`BudgetStatus::nearest_dollar_cap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DollarCap<'a> {
    /// The provider the cap is set on. `None` for the process-wide one.
    pub provider: Option<&'a str>,
    /// Whether it counts what other providers use as well: every one for the
    /// process-wide cap, and for a cap on a provider its further models.
    pub counts_others: bool,
    /// The cap, and what it has counted.
    pub status: ScopeStatus,
}

/// A cap in tokens that holds a provider, and where it stands.
///
/// Read it from [`BudgetStatus::nearest_token_cap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct TokensCapped<'a> {
    /// The provider the cap is set on.
    pub provider: &'a str,
    /// Whether it counts what the provider's further models use as well.
    pub counts_others: bool,
    /// The cap, and what it has counted.
    pub status: TokenStatus,
}

/// Current spend and limits for each configured scope.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BudgetStatus {
    /// The process-wide cap and its usage, when one is configured.
    pub total: Option<ScopeStatus>,
    /// Per-provider caps and their usage, keyed by configured provider name.
    pub providers: BTreeMap<String, ScopeStatus>,
    /// Standing of each provider that has a token cap, by name.
    #[serde(default)]
    pub provider_tokens: BTreeMap<String, TokenStatus>,
    /// Standing of each token cap that several providers share, by the name
    /// of the cap.
    #[serde(default)]
    pub shared_tokens: BTreeMap<String, TokenStatus>,
    /// The provider that others belong to, by their name. A cap on it
    /// counts them as well.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub services: BTreeMap<String, String>,
    /// The warning threshold in force, as a percentage. `0` means warnings
    /// are disabled.
    pub warn_at_percent: u8,
    /// Whether unpriced usage is being counted as `$0`.
    pub allow_unpriced: bool,
}

impl BudgetStatus {
    /// One provider's cap and its usage.
    #[must_use]
    pub fn provider(&self, name: &str) -> Option<&ScopeStatus> {
        self.providers.get(name)
    }

    /// The token caps that count what the provider `name` uses, each with
    /// its standing: its own, and that of the provider it belongs to.
    pub fn token_caps_on<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a TokenStatus> {
        std::iter::once(name)
            .chain(self.service_of(name))
            .filter_map(|capped| self.provider_tokens.get(capped))
    }

    /// The cap in dollars that refuses the provider `name` first: of the
    /// process-wide one, its own, and that of the provider it belongs to,
    /// the one with the least left. The narrower one when two have the same.
    ///
    /// `None` when none of them is set. Its figures are those of everything
    /// the cap counts, which can be more than this provider's.
    #[must_use]
    pub fn nearest_dollar_cap<'a>(&'a self, name: &'a str) -> Option<DollarCap<'a>> {
        let on = |capped: &'a str| {
            Some(DollarCap {
                provider: Some(capped),
                counts_others: self.counts_others(capped),
                status: *self.providers.get(capped)?,
            })
        };
        let total = self.total.map(|status| DollarCap {
            provider: None,
            counts_others: true,
            status,
        });
        std::iter::once(on(name))
            .chain(self.service_of(name).map(on))
            .chain([total])
            .flatten()
            .min_by_key(|cap| cap.status.remaining_microusd())
    }

    /// The cap in tokens that refuses the provider `name` first, of its own
    /// and that of the provider it belongs to. A cap that
    /// [providers share](Self::shared_tokens) is not among them.
    #[must_use]
    pub fn nearest_token_cap<'a>(&'a self, name: &'a str) -> Option<TokensCapped<'a>> {
        std::iter::once(name)
            .chain(self.service_of(name))
            .filter_map(|capped| {
                Some(TokensCapped {
                    provider: capped,
                    counts_others: self.counts_others(capped),
                    status: *self.provider_tokens.get(capped)?,
                })
            })
            .min_by_key(|cap| cap.status.remaining_tokens())
    }

    /// The other provider that `name` belongs to.
    fn service_of(&self, name: &str) -> Option<&str> {
        let service = self.services.get(name)?;
        (service != name).then_some(service)
    }

    /// Whether a cap on `name` also counts what others use.
    fn counts_others(&self, name: &str) -> bool {
        self.services
            .iter()
            .any(|(other, service)| service == name && other != name)
    }

    /// Headroom under the process-wide cap, in dollars.
    ///
    /// `None` when the budget sets only per-provider caps.
    #[must_use]
    pub fn remaining_usd(&self) -> Option<f64> {
        self.total.map(|total| total.remaining_usd())
    }

    /// Percentage of the process-wide cap used, floored.
    ///
    /// `None` when the budget sets only per-provider caps.
    #[must_use]
    pub fn percent_used(&self) -> Option<u32> {
        self.total.map(|total| total.percent_used())
    }

    /// Whether any cap has been reached: the total, a provider's, or one
    /// that providers share.
    #[must_use]
    pub fn is_exceeded(&self) -> bool {
        self.total.is_some_and(|total| total.is_exceeded())
            || self.providers.values().any(ScopeStatus::is_exceeded)
            || self.provider_tokens.values().any(TokenStatus::is_exceeded)
            || self.shared_tokens.values().any(TokenStatus::is_exceeded)
    }
}

/// Renders the current standing of every configured cap.
pub fn status(config: &BudgetConfig, spend: &Spend) -> BudgetStatus {
    BudgetStatus {
        total: config.total_microusd.map(|limit| ScopeStatus {
            limit_microusd: limit,
            spent_microusd: spend.total_microusd,
        }),
        providers: config
            .providers
            .iter()
            .map(|(name, limit)| {
                (
                    name.clone(),
                    ScopeStatus {
                        limit_microusd: *limit,
                        spent_microusd: spend.microusd_against(config, name),
                    },
                )
            })
            .collect(),
        provider_tokens: config
            .provider_tokens
            .iter()
            .map(|(name, limit)| {
                (
                    name.clone(),
                    TokenStatus {
                        limit_tokens: *limit,
                        spent_tokens: spend.tokens_against(config, name),
                    },
                )
            })
            .collect(),
        shared_tokens: config
            .shared_tokens
            .iter()
            .map(|(name, cap)| {
                (
                    name.clone(),
                    TokenStatus {
                        limit_tokens: cap.limit_tokens,
                        spent_tokens: spend.tokens_under(config, cap),
                    },
                )
            })
            .collect(),
        services: config.services.clone(),
        warn_at_percent: config.warn_at_percent,
        allow_unpriced: config.allow_unpriced,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_prices_aggregated_tokens_and_detects_missing_rates() {
        let mut pricing = PricingTable::new();
        pricing.insert(
            "known",
            crate::ModelPricing::from_dollars_per_mtok(0.5, 0.0),
        );
        let token = Usage {
            input_tokens: 1,
            ..Usage::default()
        };
        let snapshot = Spend::from_usage(
            &pricing,
            [
                ("known", token),
                ("missing", token),
                ("idle", Usage::default()),
                ("known", token),
                ("another", token),
                ("missing", token),
            ],
        );
        assert_eq!(snapshot.total_microusd(), 1);
        assert_eq!(snapshot.for_provider("known"), 1);
        assert_eq!(snapshot.unpriced(), ["another", "missing"]);
    }

    fn config(
        total: Option<u64>,
        providers: &[(&str, u64)],
        warn: u8,
        allow: bool,
    ) -> BudgetConfig {
        BudgetConfig {
            total_microusd: total,
            providers: providers
                .iter()
                .map(|(name, limit)| ((*name).to_string(), *limit))
                .collect(),
            provider_tokens: BTreeMap::new(),
            shared_tokens: BTreeMap::new(),
            warn_at_percent: warn,
            allow_unpriced: allow,
            services: BTreeMap::new(),
        }
    }

    /// The names of models, each under the entry it belongs to.
    fn under(services: &[(&str, &str)]) -> Vec<(String, String)> {
        services
            .iter()
            .map(|(name, service)| ((*name).to_string(), (*service).to_string()))
            .collect()
    }

    #[test]
    fn a_cap_on_an_entry_counts_the_models_that_belong_to_it() {
        let config = config(None, &[("a", 1_000)], 80, false).with_services(under(&[("a/x", "a")]));
        // `a/b` is an entry of its own, whatever its name looks like.
        let used = spend(9_900, &[("a", 400), ("a/x", 600), ("a/b", 8_900)], &[]);

        let refused = BudgetDecision::Denied {
            scope: BudgetScope::Provider("a".to_string()),
            limit_microusd: 1_000,
            spent_microusd: 1_000,
        };
        assert_eq!(decide(&config, &used, "a"), refused);
        assert_eq!(decide(&config, &used, "a/x"), refused);
        assert_eq!(decide(&config, &used, "a/b"), BudgetDecision::Allowed);

        assert_eq!(status(&config, &used).providers["a"].spent_microusd, 1_000);
        let before = spend(9_300, &[("a", 400), ("a/b", 8_900)], &[]);
        assert_eq!(crossings(&config, &before, &used).len(), 2, "warned, over");
    }

    #[test]
    fn a_models_own_cap_and_its_entrys_both_hold() {
        let services = under(&[("a/x", "a"), ("a/y", "a")]);
        let config = config(None, &[("a", 1_000), ("a/x", 100)], 0, false).with_services(services);
        let used = spend(100, &[("a/x", 100)], &[]);

        assert!(matches!(
            decide(&config, &used, "a/x"),
            BudgetDecision::Denied { scope: BudgetScope::Provider(name), .. } if name == "a/x"
        ));
        assert_eq!(decide(&config, &used, "a/y"), BudgetDecision::Allowed);
        assert_eq!(decide(&config, &used, "a"), BudgetDecision::Allowed);
    }

    #[test]
    fn a_token_cap_on_an_entry_counts_its_models_and_covers_one_without_a_price() {
        let config = Budget::usd(5.0)
            .provider_tokens("a", 1_000)
            .to_config()
            .unwrap()
            .with_services(under(&[("a/x", "a")]));
        let used = |main, further| {
            spend(0, &[], &["a/x"])
                .with_tokens([("a".to_string(), main), ("a/x".to_string(), further)])
        };

        assert!(config.is_token_capped("a/x"));
        assert_eq!(
            decide(&config, &used(300, 300), "a/x"),
            BudgetDecision::Allowed
        );
        assert_eq!(
            decide(&config, &used(300, 700), "a/x"),
            BudgetDecision::TokensSpent {
                provider: "a".to_string(),
                limit_tokens: 1_000,
                spent_tokens: 1_000,
            }
        );
        let standing = status(&config, &used(300, 300));
        let on_the_model: Vec<u64> = standing
            .token_caps_on("a/x")
            .map(TokenStatus::remaining_tokens)
            .collect();
        assert_eq!(on_the_model, [400]);
    }

    #[test]
    fn the_nearest_cap_is_the_one_with_the_least_left_and_says_whom_it_counts() {
        let config = Budget::usd(5.0)
            .provider("a", 2.0)
            .provider("b", 9.0)
            .provider_tokens("a", 1_000)
            .provider_tokens("b", 1_000)
            .to_config()
            .unwrap()
            .with_services(under(&[("a/x", "a")]));
        let used = spend(
            1_500_000,
            &[("a", 500_000), ("a/x", 700_000), ("b", 300_000)],
            &[],
        );
        let standing = status(&config, &used);

        for name in ["a", "a/x"] {
            let cap = standing.nearest_dollar_cap(name).expect("capped");
            assert_eq!(
                (cap.provider, cap.counts_others),
                (Some("a"), true),
                "{name}"
            );
            assert_eq!(cap.status.spent_microusd, 1_200_000, "{name}");
            let cap = standing.nearest_token_cap(name).expect("capped");
            assert_eq!((cap.provider, cap.counts_others), ("a", true), "{name}");
        }
        let cap = standing.nearest_dollar_cap("b").expect("capped");
        assert_eq!((cap.provider, cap.status.spent_microusd), (None, 1_500_000));
        let cap = standing.nearest_token_cap("b").expect("capped");
        assert_eq!((cap.provider, cap.counts_others), ("b", false));
        let cap = standing
            .nearest_dollar_cap("c")
            .expect("the total counts it");
        assert_eq!(cap.provider, None);
        assert_eq!(standing.nearest_token_cap("c"), None);
        assert_eq!(BudgetStatus::default().nearest_dollar_cap("a"), None);
    }

    /// A model that is gone from the configuration is no longer among those
    /// who share a cap, and what it used still counts with its entry.
    #[test]
    fn a_shared_cap_counts_a_model_by_its_entry() {
        let config = Budget::for_shared_tokens("my plan", ["plan".to_string()], 1_000)
            .to_config()
            .unwrap()
            .with_services(under(&[("plan/old", "plan")]));
        let used = Spend::default()
            .with_tokens([("plan".to_string(), 100), ("plan/old".to_string(), 900)]);

        assert!(matches!(
            decide(&config, &used, "plan"),
            BudgetDecision::SharedTokensSpent {
                spent_tokens: 1_000,
                ..
            }
        ));
    }

    fn spend(total: u64, providers: &[(&str, u64)], unpriced: &[&str]) -> Spend {
        Spend {
            total_microusd: total,
            by_provider: providers
                .iter()
                .map(|(name, spent)| ((*name).to_string(), *spent))
                .collect(),
            unpriced: unpriced.iter().map(|name| (*name).to_string()).collect(),
            tokens: BTreeMap::new(),
        }
    }

    // -------------------------------------------------------------------
    // Token caps
    // -------------------------------------------------------------------

    fn used(input: u64, output: u64) -> Usage {
        Usage {
            input_tokens: input,
            output_tokens: output,
            ..Usage::default()
        }
    }

    #[test]
    fn a_token_cap_alone_is_a_budget() {
        let config = Budget::for_provider_tokens("plan", 1_000)
            .to_config()
            .unwrap();

        assert_eq!(config.provider_token_limit("plan"), Some(1_000));
        assert_eq!(config.provider_token_limit("other"), None);
        assert!(!config.has_dollar_cap());
        assert_eq!(
            config.token_capped_providers().collect::<Vec<_>>(),
            ["plan"]
        );
    }

    /// Two providers on one allowance: what both used counts, the warning
    /// and the refusal come once, and a provider outside it goes on.
    #[test]
    fn a_shared_token_cap_counts_what_all_its_providers_use() {
        let members = ["fast", "careful"].map(String::from);
        let config = Budget::for_shared_tokens("my plan", members, 1_000)
            .to_config()
            .unwrap();
        let after = |fast: u64, careful: u64| {
            Spend::default().with_tokens([
                ("fast".to_string(), fast),
                ("careful".to_string(), careful),
                ("other".to_string(), 5_000),
            ])
        };

        assert_eq!(
            decide(&config, &after(600, 399), "fast"),
            BudgetDecision::Allowed
        );
        for name in ["fast", "careful"] {
            assert_eq!(
                decide(&config, &after(600, 400), name),
                BudgetDecision::SharedTokensSpent {
                    cap: "my plan".to_string(),
                    limit_tokens: 1_000,
                    spent_tokens: 1_000,
                }
            );
        }
        assert_eq!(
            decide(&config, &after(600, 400), "other"),
            BudgetDecision::Allowed
        );

        let events = crossings(&config, &after(600, 100), &after(600, 400));
        let said: Vec<String> = events.iter().map(ToString::to_string).collect();
        assert_eq!(
            said,
            [
                "my plan token cap at 100%: 1000 of 1000 tokens",
                "my plan token cap reached: 1000 of 1000 tokens",
            ]
        );
        let standing = status(&config, &after(600, 400));
        assert_eq!(standing.shared_tokens["my plan"].spent_tokens, 1_000);
        assert!(standing.is_exceeded());
    }

    /// Of a provider's own token cap and the one it shares, the one that
    /// is reached first refuses.
    #[test]
    fn the_tighter_of_two_token_caps_holds() {
        let members = || ["fast", "careful"].map(String::from);
        let used = Spend::default().with_tokens([("fast".to_string(), 500)]);

        let own_is_tighter = Budget::for_shared_tokens("my plan", members(), 1_000)
            .provider_tokens("fast", 500)
            .to_config()
            .unwrap();
        assert!(matches!(
            decide(&own_is_tighter, &used, "fast"),
            BudgetDecision::TokensSpent { .. }
        ));
        assert_eq!(
            decide(&own_is_tighter, &used, "careful"),
            BudgetDecision::Allowed
        );

        let shared_is_tighter = Budget::for_shared_tokens("my plan", members(), 500)
            .provider_tokens("fast", 1_000)
            .to_config()
            .unwrap();
        assert!(matches!(
            decide(&shared_is_tighter, &used, "fast"),
            BudgetDecision::SharedTokensSpent { .. }
        ));
    }

    /// Beside a dollar cap, usage without a price is covered by a shared
    /// cap as by one of its own, once the cap knows who shares it.
    #[test]
    fn a_shared_token_cap_covers_providers_without_a_price() {
        let budget = Budget::usd(5.0).shared_tokens("my plan", [], 1_000);
        let used = spend(0, &[], &["fast"]);

        let nobody = budget.to_config().unwrap();
        assert!(matches!(
            decide(&nobody, &used, "fast"),
            BudgetDecision::Unpriced { .. }
        ));
        let shared = nobody.shared_by("my plan", ["fast".to_string()]);
        assert_eq!(decide(&shared, &used, "fast"), BudgetDecision::Allowed);
        assert_eq!(shared.clone().shared_by("another", []), shared);
    }

    #[test]
    fn every_kind_of_token_counts_and_reasoning_is_not_counted_twice() {
        let usage = Usage {
            input_tokens: 10,
            output_tokens: 20,
            reasoning_tokens: 15,
            cache_read_tokens: 300,
            cache_creation_tokens: 4_000,
        };

        assert_eq!(counted_tokens(&usage), 4_330);
    }

    #[test]
    fn a_provider_with_no_price_is_stopped_by_its_token_cap() {
        let config = Budget::for_provider_tokens("plan", 1_000)
            .to_config()
            .unwrap();
        let pricing = PricingTable::new();

        let under = Spend::from_usage(&pricing, [("plan", used(600, 399))]);
        assert_eq!(decide(&config, &under, "plan"), BudgetDecision::Allowed);

        let at = Spend::from_usage(&pricing, [("plan", used(600, 400))]);
        assert_eq!(
            decide(&config, &at, "plan"),
            BudgetDecision::TokensSpent {
                provider: "plan".into(),
                limit_tokens: 1_000,
                spent_tokens: 1_000,
            }
        );
        // The cap is on that provider only.
        assert_eq!(decide(&config, &at, "other"), BudgetDecision::Allowed);
    }

    #[test]
    fn a_token_cap_covers_its_provider_beside_a_dollar_cap_and_no_other() {
        let config = Budget::usd(5.0)
            .provider_tokens("plan", 1_000)
            .to_config()
            .unwrap();
        let pricing = PricingTable::new();

        // The plan has no price, and its token cap covers it.
        let plan_only = Spend::from_usage(&pricing, [("plan", used(10, 10))]);
        assert_eq!(decide(&config, &plan_only, "plan"), BudgetDecision::Allowed);

        // Another provider with no price is still a blind spot of the
        // dollar cap.
        let with_blind =
            Spend::from_usage(&pricing, [("plan", used(10, 10)), ("mystery", used(1, 1))]);
        assert_eq!(
            decide(&config, &with_blind, "plan"),
            BudgetDecision::Unpriced {
                providers: vec!["mystery".into()],
            }
        );
    }

    #[test]
    fn with_no_dollar_cap_a_provider_without_a_price_is_no_blind_spot() {
        let config = Budget::for_provider_tokens("plan", 1_000)
            .to_config()
            .unwrap();
        let spend = Spend::from_usage(&PricingTable::new(), [("mystery", used(1, 1))]);

        assert_eq!(decide(&config, &spend, "mystery"), BudgetDecision::Allowed);
    }

    #[test]
    fn crossing_a_token_cap_warns_once_and_then_says_it_is_reached() {
        let config = Budget::for_provider_tokens("plan", 1_000)
            .to_config()
            .unwrap();
        let pricing = PricingTable::new();
        let at = |tokens| Spend::from_usage(&pricing, [("plan", used(tokens, 0))]);
        let scope = BudgetScope::Provider("plan".into());

        assert_eq!(crossings(&config, &at(100), &at(799)), []);
        assert_eq!(
            crossings(&config, &at(799), &at(800)),
            [BudgetEvent::TokenThresholdCrossed {
                scope: scope.clone(),
                percent_used: 80,
                limit_tokens: 1_000,
                spent_tokens: 800,
            }]
        );
        assert_eq!(crossings(&config, &at(800), &at(900)), []);
        let reached = crossings(&config, &at(900), &at(1_200));
        assert_eq!(
            reached,
            [BudgetEvent::TokensExceeded {
                scope: scope.clone(),
                limit_tokens: 1_000,
                spent_tokens: 1_200,
            }]
        );
        assert_eq!(reached[0].scope(), &scope);
        assert_eq!(
            reached[0].to_string(),
            "provider `plan` token cap reached: 1200 of 1000 tokens"
        );
    }

    #[test]
    fn status_reports_where_a_token_cap_stands() {
        let config = Budget::for_provider_tokens("plan", 1_000)
            .to_config()
            .unwrap();
        let spend = Spend::from_usage(&PricingTable::new(), [("plan", used(200, 50))]);

        let standing = status(&config, &spend);
        let plan = standing.provider_tokens["plan"];

        assert_eq!(plan.spent_tokens, 250);
        assert_eq!(plan.remaining_tokens(), 750);
        assert_eq!(plan.percent_used(), 25);
        assert!(!standing.is_exceeded());
        assert_eq!(standing.total, None);
    }

    // -------------------------------------------------------------------
    // Builder → config validation
    // -------------------------------------------------------------------

    #[test]
    fn a_total_cap_converts_dollars_once_into_microusd() {
        let config = Budget::usd(5.55).to_config().expect("a valid budget");

        assert_eq!(config.total_microusd(), Some(5_550_000));
        assert_eq!(config.warn_at_percent(), DEFAULT_WARN_AT_PERCENT);
        assert!(!config.allow_unpriced());
    }

    #[test]
    fn per_provider_caps_survive_the_conversion() {
        let config = Budget::for_provider("claude", 2.0)
            .provider("local", 0.5)
            .to_config()
            .expect("a valid budget");

        assert_eq!(config.total_microusd(), None);
        assert_eq!(config.provider_limit("claude"), Some(2_000_000));
        assert_eq!(config.provider_limit("local"), Some(500_000));
        assert_eq!(
            config.capped_providers().collect::<Vec<_>>(),
            vec!["claude", "local"]
        );
    }

    #[test]
    fn a_warning_threshold_above_one_hundred_is_rejected() {
        let err = Budget::usd(5.0)
            .warn_at_percent(120)
            .to_config()
            .expect_err("120% of a cap is not a threshold");

        assert_eq!(err.field, "budget.warn_at_percent");
        assert!(err.to_string().contains("warn_at_percent"), "err = {err}");
    }

    #[test]
    fn a_negative_cap_is_rejected_rather_than_clamped_to_zero() {
        // Clamping would produce a $0 cap, which refuses every request — a
        // typo would turn into a runtime that silently does nothing.
        let err = Budget::usd(-1.0)
            .to_config()
            .expect_err("a negative cap is nonsense");

        assert!(err.to_string().contains("negative"), "err = {err}");
    }

    #[test]
    fn a_non_finite_cap_is_rejected() {
        assert!(Budget::usd(f64::NAN).to_config().is_err());
        assert!(Budget::usd(f64::INFINITY).to_config().is_err());
        assert!(Budget::for_provider("claude", f64::NAN)
            .to_config()
            .is_err());
    }

    #[test]
    fn a_provider_cap_names_the_offending_provider_when_it_is_invalid() {
        let err = Budget::for_provider("claude", -2.0)
            .to_config()
            .expect_err("a negative cap is nonsense");

        assert!(err.to_string().contains("claude"), "err = {err}");
    }

    #[test]
    fn a_zero_cap_is_a_valid_refuse_everything_budget() {
        let config = Budget::usd(0.0).to_config().expect("zero is a real cap");

        assert_eq!(config.total_microusd(), Some(0));
        assert!(matches!(
            decide(&config, &Spend::default(), "claude"),
            BudgetDecision::Denied { .. }
        ));
    }

    // -------------------------------------------------------------------
    // decide()
    // -------------------------------------------------------------------

    #[test]
    fn spending_below_every_cap_is_allowed() {
        let config = config(Some(5_000_000), &[("claude", 2_000_000)], 80, false);
        let spend = spend(1_000_000, &[("claude", 1_000_000)], &[]);

        assert_eq!(decide(&config, &spend, "claude"), BudgetDecision::Allowed);
    }

    #[test]
    fn reaching_the_total_cap_denies_the_next_request() {
        let config = config(Some(5_000_000), &[], 80, false);
        let spend = spend(5_000_000, &[("claude", 5_000_000)], &[]);

        assert_eq!(
            decide(&config, &spend, "claude"),
            BudgetDecision::Denied {
                scope: BudgetScope::Total,
                limit_microusd: 5_000_000,
                spent_microusd: 5_000_000,
            },
            "a cap is reached at equality, not one micro-dollar past it"
        );
    }

    #[test]
    fn a_provider_cap_only_denies_that_provider() {
        let config = config(
            Some(50_000_000),
            &[("claude", 2_000_000), ("local", 9_000_000)],
            80,
            false,
        );
        let spend = spend(3_000_000, &[("claude", 2_500_000), ("local", 500_000)], &[]);

        assert!(matches!(
            decide(&config, &spend, "claude"),
            BudgetDecision::Denied {
                scope: BudgetScope::Provider(ref name),
                ..
            } if name == "claude"
        ));
        assert_eq!(decide(&config, &spend, "local"), BudgetDecision::Allowed);
    }

    #[test]
    fn when_both_caps_are_breached_the_provider_one_is_reported() {
        // The provider cap is the knob that has to change, so naming the
        // total would send the operator to the wrong setting.
        let config = config(Some(1_000_000), &[("claude", 500_000)], 80, false);
        let spend = spend(2_000_000, &[("claude", 2_000_000)], &[]);

        assert!(matches!(
            decide(&config, &spend, "claude"),
            BudgetDecision::Denied {
                scope: BudgetScope::Provider(_),
                limit_microusd: 500_000,
                ..
            }
        ));
    }

    #[test]
    fn an_uncapped_provider_still_answers_to_the_total_cap() {
        let config = config(Some(1_000_000), &[("claude", 9_000_000)], 80, false);
        let spend = spend(1_500_000, &[("local", 1_500_000)], &[]);

        assert!(matches!(
            decide(&config, &spend, "local"),
            BudgetDecision::Denied {
                scope: BudgetScope::Total,
                ..
            }
        ));
    }

    #[test]
    fn unpriced_usage_denies_everything_by_default() {
        let config = config(Some(5_000_000), &[], 80, false);
        let spend = spend(0, &[], &["local"]);

        assert_eq!(
            decide(&config, &spend, "claude"),
            BudgetDecision::Unpriced {
                providers: vec!["local".to_string()],
            },
            "a cap that cannot see part of the spend is not a cap"
        );
    }

    #[test]
    fn allow_unpriced_counts_unpriced_usage_as_zero() {
        let config = config(Some(5_000_000), &[], 80, true);
        let spend = spend(1_000_000, &[("claude", 1_000_000)], &["local"]);

        assert_eq!(decide(&config, &spend, "claude"), BudgetDecision::Allowed);
    }

    // -------------------------------------------------------------------
    // crossings()
    // -------------------------------------------------------------------

    #[test]
    fn crossing_the_warning_threshold_fires_once() {
        let config = config(Some(1_000_000), &[], 80, false);

        let first = crossings(
            &config,
            &spend(700_000, &[], &[]),
            &spend(850_000, &[], &[]),
        );
        assert_eq!(first.len(), 1);
        assert!(matches!(
            first[0],
            BudgetEvent::ThresholdCrossed {
                scope: BudgetScope::Total,
                percent_used: 85,
                ..
            }
        ));

        // A later report, still under the cap, is not a second crossing.
        let second = crossings(
            &config,
            &spend(850_000, &[], &[]),
            &spend(900_000, &[], &[]),
        );
        assert!(second.is_empty(), "events = {second:?}");
    }

    #[test]
    fn a_zero_threshold_disables_warnings_without_disabling_enforcement() {
        let config = config(Some(1_000_000), &[], 0, false);

        let events = crossings(&config, &spend(0, &[], &[]), &spend(900_000, &[], &[]));
        assert!(events.is_empty(), "events = {events:?}");

        let exceeded = crossings(
            &config,
            &spend(900_000, &[], &[]),
            &spend(1_000_000, &[], &[]),
        );
        assert_eq!(exceeded.len(), 1, "the cap itself still reports");
        assert!(matches!(exceeded[0], BudgetEvent::Exceeded { .. }));
    }

    #[test]
    fn one_report_can_cross_the_warning_and_the_cap_together() {
        let config = config(Some(1_000_000), &[], 80, false);

        let events = crossings(&config, &spend(0, &[], &[]), &spend(1_500_000, &[], &[]));

        assert_eq!(events.len(), 2, "events = {events:?}");
        assert!(matches!(
            events[0],
            BudgetEvent::ThresholdCrossed {
                percent_used: 150,
                ..
            }
        ));
        assert!(matches!(events[1], BudgetEvent::Exceeded { .. }));
    }

    #[test]
    fn exceeding_a_cap_fires_once_however_far_past_it_goes() {
        let config = config(Some(1_000_000), &[], 80, false);

        let past = crossings(
            &config,
            &spend(1_200_000, &[], &[]),
            &spend(9_000_000, &[], &[]),
        );

        assert!(past.is_empty(), "events = {past:?}");
    }

    #[test]
    fn provider_scopes_cross_independently_of_the_total() {
        let config = config(Some(10_000_000), &[("claude", 1_000_000)], 80, false);

        let events = crossings(
            &config,
            &spend(0, &[], &[]),
            &spend(900_000, &[("claude", 900_000)], &[]),
        );

        assert_eq!(events.len(), 1, "events = {events:?}");
        assert_eq!(
            events[0].scope(),
            &BudgetScope::Provider("claude".to_string())
        );
    }

    // -------------------------------------------------------------------
    // percent + status
    // -------------------------------------------------------------------

    #[test]
    fn percentages_floor_rather_than_round() {
        assert_eq!(percent_used(899_999, 1_000_000), 89);
        assert_eq!(percent_used(1, 1_000_000), 0);
    }

    #[test]
    fn a_zero_cap_reads_as_fully_used_the_moment_anything_is_spent() {
        assert_eq!(percent_used(0, 0), 0);
        assert_eq!(percent_used(1, 0), 100);
    }

    #[test]
    fn status_reports_remaining_headroom_and_saturates_past_the_cap() {
        let config = config(Some(1_000_000), &[("claude", 400_000)], 80, false);
        let status = status(&config, &spend(1_250_000, &[("claude", 100_000)], &[]));

        let total = status.total.expect("a total cap was configured");
        assert_eq!(total.percent_used(), 125);
        assert_eq!(
            total.remaining_microusd(),
            0,
            "headroom saturates rather than wrapping"
        );
        assert!(total.is_exceeded());

        let claude = status.provider("claude").expect("a provider cap");
        assert_eq!(claude.remaining_microusd(), 300_000);
        assert!(!claude.is_exceeded());
        assert!(status.is_exceeded(), "the total scope is over");
    }

    #[test]
    fn status_without_a_total_cap_reports_no_process_wide_remainder() {
        let config = config(None, &[("claude", 400_000)], 80, false);
        let status = status(&config, &spend(100_000, &[("claude", 100_000)], &[]));

        assert!(status.total.is_none());
        assert!(status.remaining_usd().is_none());
        assert!(status.percent_used().is_none());
    }

    #[test]
    fn scope_display_names_the_knob_to_change() {
        assert_eq!(BudgetScope::Total.to_string(), "total");
        assert_eq!(
            BudgetScope::Provider("claude".to_string()).to_string(),
            "provider `claude`"
        );
    }

    #[test]
    fn budget_events_show_small_amounts_without_rounding_them_to_zero() {
        let warned = BudgetEvent::ThresholdCrossed {
            scope: BudgetScope::Total,
            percent_used: 80,
            limit_microusd: 50,
            spent_microusd: 40,
        };
        let exceeded = BudgetEvent::Exceeded {
            scope: BudgetScope::Total,
            limit_microusd: 2_500_000,
            spent_microusd: 2_500_150,
        };

        assert_eq!(
            warned.to_string(),
            "total budget at 80%: $0.000040 of $0.000050"
        );
        assert_eq!(
            exceeded.to_string(),
            "total budget exceeded: $2.5002 of $2.5000"
        );
    }
}
