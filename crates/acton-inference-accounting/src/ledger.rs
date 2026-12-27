//! A double-entry spend ledger, kept in [`beankeeper`].
//!
//! [`SpendRecord`] is one model request, priced when it was recorded.
//! [`SpendLedger`] posts each record as a balanced transaction: a debit to
//! the provider's expense account and a credit to what is owed to providers.
//! The ledger answers what has been spent, per provider and in total, as a
//! [`Spend`] the budget functions already understand.
//!
//! Nothing here touches a disk or a clock. A caller that wants spending to
//! survive a restart stores the records and replays them with
//! [`SpendLedger::replay`].
//!
//! ```rust
//! use acton_inference_accounting::{SpendLedger, SpendRecord, Usage};
//!
//! let mut ledger = SpendLedger::new();
//! let record = SpendRecord {
//!     key: "request-1".to_owned(),
//!     provider: "claude".to_owned(),
//!     model: "claude-sonnet-5-6".to_owned(),
//!     usage: Usage::default(),
//!     cost_microusd: Some(1_500),
//!     posted_at_ms: 1_798_156_800_000,
//!     unsettled_hold: false,
//!     charged_tokens: None,
//! };
//!
//! assert!(ledger.post(&record).unwrap());
//! // The same request recorded twice is counted once.
//! assert!(!ledger.post(&record).unwrap());
//! assert_eq!(ledger.spend().total_microusd(), 1_500);
//! ```

use crate::budget::Spend;
use crate::budget::{sum_of, BudgetConfig, SharedTokenCap};
use acton_llm::Usage;
use beankeeper::prelude::{
    Account, AccountCode, AccountType, Currency, JournalEntry, Ledger, Money, NaiveDate,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;

/// US dollars with six decimal places, so one minor unit is one micro-USD.
const MICRO_USD: Currency = Currency::new(*b"USD", 6);

/// Account code of what is owed to model providers.
const PAYABLE_CODE: &str = "2000";

/// Account code of money set aside for requests that are in flight.
const RESERVED_CODE: &str = "1100";

/// Account code of the other side of every hold.
const HOLDS_CODE: &str = "2100";

/// Prefix of the per-provider expense account codes.
const EXPENSE_PREFIX: &str = "5000";

/// One model request, priced when it was recorded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpendRecord {
    /// Identifies the request. A second record with the same key is ignored.
    pub key: String,
    /// The configured provider name the request went to.
    pub provider: String,
    /// The model that served it.
    pub model: String,
    /// The tokens the provider reported.
    pub usage: Usage,
    /// What the request cost in micro-USD at the rates in force when it was
    /// recorded. `None` when the provider had no rates.
    pub cost_microusd: Option<u64>,
    /// When it was recorded, in milliseconds since the Unix epoch.
    pub posted_at_ms: i64,
    /// `true` when this is a hold that was never settled, counted at its
    /// full amount because the process that placed it died. The real cost
    /// of that request is unknown and is at most this.
    #[serde(default)]
    pub unsettled_hold: bool,
    /// The tokens charged against a token cap, when that is not what
    /// [`usage`](Self::usage) counts: a hold charged in full, because what
    /// the request really used is not known. `None` charges the usage.
    #[serde(default)]
    pub charged_tokens: Option<u64>,
}

impl SpendRecord {
    /// The tokens this record counts for against a token cap.
    #[must_use]
    pub fn tokens(&self) -> u64 {
        self.charged_tokens
            .unwrap_or_else(|| crate::budget::counted_tokens(&self.usage))
    }
}

/// Money set aside for a request before it is sent.
///
/// A hold is the most the request can cost. It counts against the cap until
/// the request's real cost is posted with [`SpendLedger::post`] under the
/// same key, or the hold is dropped with [`SpendLedger::release`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpendHold {
    /// Identifies the request. The record that settles it uses the same key.
    pub key: String,
    /// The configured provider name the request is going to.
    pub provider: String,
    /// The model it is going to.
    pub model: String,
    /// The most the request can cost, in micro-USD.
    pub bound_microusd: u64,
    /// The most tokens the request can use, set aside against a token cap.
    /// Zero in files written before token caps, and for a provider with
    /// no token cap.
    #[serde(default)]
    pub bound_tokens: u64,
    /// When the hold was placed, in milliseconds since the Unix epoch.
    pub placed_at_ms: i64,
}

impl SpendHold {
    /// The record to post for a hold whose request never reported back:
    /// the full amount, with no tokens.
    #[must_use]
    pub fn settled_in_full(&self) -> SpendRecord {
        SpendRecord {
            key: self.key.clone(),
            provider: self.provider.clone(),
            model: self.model.clone(),
            usage: Usage::default(),
            cost_microusd: Some(self.bound_microusd),
            posted_at_ms: self.placed_at_ms,
            unsettled_hold: true,
            charged_tokens: (self.bound_tokens > 0).then_some(self.bound_tokens),
        }
    }
}

/// Why a record could not be posted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerError {
    /// The key of the record that failed.
    pub key: String,
    /// What went wrong.
    pub reason: String,
}

impl fmt::Display for LedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "spend record '{}' could not be posted: {}",
            self.key, self.reason
        )
    }
}

impl std::error::Error for LedgerError {}

/// Spending per provider, kept as a double-entry ledger.
#[derive(Debug, Clone)]
pub struct SpendLedger {
    book: Ledger,
    payable: Account,
    /// One expense account per provider, created when it first spends.
    expense: BTreeMap<String, Account>,
    /// Keys already recorded, priced or not.
    keys: HashSet<String>,
    /// Providers that recorded tokens without a price.
    unpriced: BTreeSet<String>,
    reserved: Account,
    holds_payable: Account,
    /// Holds that have been placed and not yet settled or released.
    holds: BTreeMap<String, SpendHold>,
    /// Running balances, kept beside the book so that reading what is spent
    /// or held does not walk every transaction. [`Self::is_balanced`] checks
    /// them against the book.
    spent: BTreeMap<String, u64>,
    spent_total: u64,
    held: BTreeMap<String, u64>,
    held_total: u64,
    /// Tokens counted per provider. Not money, so not in the book.
    tokens: BTreeMap<String, u64>,
    /// Tokens set aside per provider for requests in flight.
    tokens_held: BTreeMap<String, u64>,
}

impl Default for SpendLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl SpendLedger {
    /// An empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self {
            book: Ledger::new(),
            payable: account(
                PAYABLE_CODE,
                "Owed to model providers",
                AccountType::Liability,
            ),
            expense: BTreeMap::new(),
            keys: HashSet::new(),
            unpriced: BTreeSet::new(),
            reserved: account(RESERVED_CODE, "Reserved for requests", AccountType::Asset),
            holds_payable: account(HOLDS_CODE, "Holds", AccountType::Liability),
            holds: BTreeMap::new(),
            spent: BTreeMap::new(),
            spent_total: 0,
            held: BTreeMap::new(),
            held_total: 0,
            tokens: BTreeMap::new(),
            tokens_held: BTreeMap::new(),
        }
    }

    /// The open hold under `key`, if there is one.
    #[must_use]
    pub fn hold(&self, key: &str) -> Option<&SpendHold> {
        self.holds.get(key)
    }

    /// Sets money aside for a request that is about to be sent. Returns
    /// `false` when the key is already held or already posted, in which case
    /// nothing changes.
    ///
    /// # Errors
    ///
    /// Fails when the date cannot be represented. The ledger is unchanged.
    pub fn reserve(&mut self, hold: &SpendHold) -> Result<bool, LedgerError> {
        if self.keys.contains(&hold.key) || self.holds.contains_key(&hold.key) {
            return Ok(false);
        }
        self.move_hold(hold, hold.placed_at_ms, false)?;
        self.holds.insert(hold.key.clone(), hold.clone());
        let slot = self.held.entry(hold.provider.clone()).or_default();
        *slot = slot.saturating_add(hold.bound_microusd);
        self.held_total = self.held_total.saturating_add(hold.bound_microusd);
        if hold.bound_tokens > 0 {
            let slot = self.tokens_held.entry(hold.provider.clone()).or_default();
            *slot = slot.saturating_add(hold.bound_tokens);
        }
        Ok(true)
    }

    /// Drops a hold without posting a cost, for a request that was never
    /// served. Returns the hold, or `None` when there was none.
    pub fn release(&mut self, key: &str, at_ms: i64) -> Option<SpendHold> {
        let hold = self.holds.remove(key)?;
        // The hold went in on a date that could be represented; if `at_ms`
        // cannot be, reverse it on the day it was placed.
        if self.move_hold(&hold, at_ms, true).is_err() {
            let _ = self.move_hold(&hold, hold.placed_at_ms, true);
        }
        if let Some(slot) = self.held.get_mut(&hold.provider) {
            *slot = slot.saturating_sub(hold.bound_microusd);
        }
        self.held_total = self.held_total.saturating_sub(hold.bound_microusd);
        if let Some(slot) = self.tokens_held.get_mut(&hold.provider) {
            *slot = slot.saturating_sub(hold.bound_tokens);
        }
        Some(hold)
    }

    /// Every hold that is still open, in key order.
    pub fn holds(&self) -> impl Iterator<Item = &SpendHold> {
        self.holds.values()
    }

    /// What is set aside for one provider's open holds, in micro-USD.
    #[must_use]
    pub fn provider_held_microusd(&self, provider: &str) -> u64 {
        self.held.get(provider).copied().unwrap_or(0)
    }

    /// What is set aside for every open hold, in micro-USD.
    #[must_use]
    pub fn held_microusd(&self) -> u64 {
        self.held_total
    }

    /// Tokens counted for one provider.
    #[must_use]
    pub fn provider_tokens(&self, provider: &str) -> u64 {
        self.tokens.get(provider).copied().unwrap_or(0)
    }

    /// Tokens set aside for one provider's requests in flight.
    #[must_use]
    pub fn provider_held_tokens(&self, provider: &str) -> u64 {
        self.tokens_held.get(provider).copied().unwrap_or(0)
    }

    /// What is set aside for the open holds of every provider that a cap of
    /// `config` on `capped` counts, in micro-USD.
    #[must_use]
    pub fn held_microusd_against(&self, config: &BudgetConfig, capped: &str) -> u64 {
        sum_of(&self.held, |name| config.counts(capped, name))
    }

    /// Tokens set aside for the requests in flight of every provider that a
    /// token cap of `config` on `capped` counts.
    #[must_use]
    pub fn held_tokens_against(&self, config: &BudgetConfig, capped: &str) -> u64 {
        sum_of(&self.tokens_held, |name| config.counts(capped, name))
    }

    /// Tokens set aside for the requests in flight of all the providers that
    /// share `cap`, one of `config`'s.
    #[must_use]
    pub fn held_tokens_under(&self, config: &BudgetConfig, cap: &SharedTokenCap) -> u64 {
        sum_of(&self.tokens_held, |name| config.shares(cap, name))
    }

    /// Posts or reverses the transaction behind a hold.
    fn move_hold(
        &mut self,
        hold: &SpendHold,
        at_ms: i64,
        reverse: bool,
    ) -> Result<(), LedgerError> {
        if hold.bound_microusd == 0 {
            return Ok(());
        }
        let failed = |reason: String| LedgerError {
            key: hold.key.clone(),
            reason,
        };
        let date = chrono::DateTime::from_timestamp_millis(at_ms)
            .map(|at| at.date_naive())
            .ok_or_else(|| failed(format!("{at_ms} is not a time")))?;
        let amount = Money::from_minor(i128::from(hold.bound_microusd), MICRO_USD);
        let (debit, credit, what) = if reverse {
            (&self.holds_payable, &self.reserved, "release hold")
        } else {
            (&self.reserved, &self.holds_payable, "hold")
        };
        let transaction =
            JournalEntry::new(date, format!("{what}: {} {}", hold.provider, hold.model))
                .with_metadata(hold.key.clone())
                .debit(debit, amount)
                .map_err(|error| failed(error.to_string()))?
                .credit(credit, amount)
                .map_err(|error| failed(error.to_string()))?
                .post()
                .map_err(|error| failed(error.to_string()))?;
        self.book.post(transaction);
        Ok(())
    }

    /// Rebuilds a ledger from stored records, in the order they were stored.
    ///
    /// # Errors
    ///
    /// Fails on the first record that cannot be posted.
    pub fn replay<'a>(
        records: impl IntoIterator<Item = &'a SpendRecord>,
    ) -> Result<Self, LedgerError> {
        let mut ledger = Self::new();
        for record in records {
            ledger.post(record)?;
        }
        Ok(ledger)
    }

    /// Posts one record. Returns `false` when its key was already recorded,
    /// in which case nothing changes. A hold under the same key is settled:
    /// the record's cost replaces it.
    ///
    /// A record with no cost and some tokens marks its provider as unpriced.
    /// A record that cost nothing is remembered and moves no money.
    ///
    /// # Errors
    ///
    /// Fails when the amount or the date cannot be represented. The ledger
    /// is unchanged.
    pub fn post(&mut self, record: &SpendRecord) -> Result<bool, LedgerError> {
        if self.keys.contains(&record.key) {
            return Ok(false);
        }

        match record.cost_microusd {
            None => {
                if !record.usage.is_empty() {
                    self.unpriced.insert(record.provider.clone());
                }
            }
            Some(0) => {}
            Some(cost) => {
                let failed = |reason: String| LedgerError {
                    key: record.key.clone(),
                    reason,
                };
                let date = chrono::DateTime::from_timestamp_millis(record.posted_at_ms)
                    .map(|at| at.date_naive())
                    .ok_or_else(|| failed(format!("{} is not a time", record.posted_at_ms)))?;
                let expense = self.expense_account(&record.provider);
                let amount = Money::from_minor(i128::from(cost), MICRO_USD);
                let transaction =
                    entry(date, record, &expense, &self.payable, amount).map_err(failed)?;
                self.book.post(transaction);
                let slot = self.spent.entry(record.provider.clone()).or_default();
                *slot = slot.saturating_add(cost);
                self.spent_total = self.spent_total.saturating_add(cost);
            }
        }

        // The real cost is in, so the money set aside for it is freed.
        let tokens = record.tokens();
        if tokens > 0 {
            let slot = self.tokens.entry(record.provider.clone()).or_default();
            *slot = slot.saturating_add(tokens);
        }

        self.release(&record.key, record.posted_at_ms);
        self.keys.insert(record.key.clone());
        Ok(true)
    }

    /// Whether a record with this key has been posted.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.keys.contains(key)
    }

    /// How many records have been posted, priced or not.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether nothing has been posted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// What one provider has spent, in micro-USD.
    #[must_use]
    pub fn provider_microusd(&self, provider: &str) -> u64 {
        self.spent.get(provider).copied().unwrap_or(0)
    }

    /// What every provider has spent together, in micro-USD.
    #[must_use]
    pub fn total_microusd(&self) -> u64 {
        self.spent_total
    }

    /// Spending split by provider, in the form the budget functions take.
    #[must_use]
    pub fn spend(&self) -> Spend {
        Spend::from_priced(
            self.spent
                .iter()
                .map(|(provider, spent)| (provider.clone(), *spent)),
            self.unpriced.iter().cloned(),
        )
        .with_tokens(
            self.tokens
                .iter()
                .map(|(provider, tokens)| (provider.clone(), *tokens)),
        )
    }

    /// Whether the book balances and agrees with the running balances:
    /// total debits equal total credits, what is owed to providers is what
    /// has been spent, each provider's expense account is its spending, and
    /// the holds account is what is set aside.
    ///
    /// Walks every transaction, so it is for checks and tests, not for the
    /// path of a request. False only if the arithmetic overflowed.
    #[must_use]
    pub fn is_balanced(&self) -> bool {
        let balance = |account: &Account| {
            self.book
                .balance_for(account)
                .ok()
                .and_then(|balance| u64::try_from(balance.minor_units()).ok())
        };
        self.book.is_balanced().unwrap_or(false)
            && balance(&self.payable) == Some(self.spent_total)
            && balance(&self.holds_payable) == Some(self.held_total)
            && self.expense.iter().all(|(provider, account)| {
                balance(account) == Some(self.provider_microusd(provider))
            })
    }

    /// The expense account of one provider, created on first use.
    fn expense_account(&mut self, provider: &str) -> Account {
        let next = self.expense.len() + 1;
        self.expense
            .entry(provider.to_owned())
            .or_insert_with(|| {
                account(
                    &format!("{EXPENSE_PREFIX}.{next}"),
                    &format!("Model spend: {provider}"),
                    AccountType::Expense,
                )
            })
            .clone()
    }
}

/// Builds an account from a code this module wrote itself.
fn account(code: &str, name: &str, kind: AccountType) -> Account {
    let code = AccountCode::new(code).expect("codes in this module are digits and dots");
    Account::new(code, name, kind)
}

/// Builds the balanced transaction for one priced record.
fn entry(
    date: NaiveDate,
    record: &SpendRecord,
    expense: &Account,
    payable: &Account,
    amount: Money,
) -> Result<beankeeper::prelude::Transaction, String> {
    JournalEntry::new(date, format!("{} {}", record.provider, record.model))
        .with_metadata(record.key.clone())
        .debit(expense, amount)
        .map_err(|error| error.to_string())?
        .credit(payable, amount)
        .map_err(|error| error.to_string())?
        .post()
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(key: &str, provider: &str, cost: Option<u64>) -> SpendRecord {
        SpendRecord {
            key: key.to_owned(),
            provider: provider.to_owned(),
            model: "m".to_owned(),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
                ..Usage::default()
            },
            cost_microusd: cost,
            posted_at_ms: 1_798_156_800_000,
            unsettled_hold: false,
            charged_tokens: None,
        }
    }

    fn hold(key: &str, provider: &str, bound: u64) -> SpendHold {
        SpendHold {
            key: key.to_owned(),
            provider: provider.to_owned(),
            model: "m".to_owned(),
            bound_microusd: bound,
            bound_tokens: 0,
            placed_at_ms: 1_798_156_800_000,
        }
    }

    #[test]
    fn a_hold_is_set_aside_and_is_not_spending() {
        let mut ledger = SpendLedger::new();
        assert!(ledger.reserve(&hold("a", "claude", 900)).unwrap());
        assert!(ledger.reserve(&hold("b", "local", 100)).unwrap());

        assert_eq!(ledger.held_microusd(), 1_000);
        assert_eq!(ledger.provider_held_microusd("claude"), 900);
        assert_eq!(ledger.total_microusd(), 0);
        assert!(ledger.is_balanced());
    }

    #[test]
    fn posting_the_real_cost_settles_the_hold() {
        let mut ledger = SpendLedger::new();
        ledger.reserve(&hold("a", "claude", 900)).unwrap();

        assert!(ledger.post(&record("a", "claude", Some(250))).unwrap());

        assert_eq!(ledger.held_microusd(), 0);
        assert_eq!(ledger.holds().count(), 0);
        assert_eq!(ledger.total_microusd(), 250);
        assert!(ledger.is_balanced());
    }

    #[test]
    fn a_released_hold_frees_the_money_and_costs_nothing() {
        let mut ledger = SpendLedger::new();
        ledger.reserve(&hold("a", "claude", 900)).unwrap();

        assert_eq!(
            ledger.release("a", 1_798_156_800_000),
            Some(hold("a", "claude", 900))
        );
        assert_eq!(ledger.release("a", 1_798_156_800_000), None);

        assert_eq!(ledger.held_microusd(), 0);
        assert_eq!(ledger.total_microusd(), 0);
        assert!(!ledger.contains("a"));
    }

    #[test]
    fn a_key_cannot_be_held_twice_or_held_after_it_was_posted() {
        let mut ledger = SpendLedger::new();
        assert!(ledger.reserve(&hold("a", "claude", 900)).unwrap());
        assert!(!ledger.reserve(&hold("a", "claude", 5)).unwrap());
        ledger.post(&record("b", "claude", Some(1))).unwrap();
        assert!(!ledger.reserve(&hold("b", "claude", 5)).unwrap());

        assert_eq!(ledger.held_microusd(), 900);
    }

    #[test]
    fn a_hold_settled_in_full_becomes_spending_of_its_whole_amount() {
        let mut ledger = SpendLedger::new();
        let abandoned = hold("a", "claude", 900);
        ledger.reserve(&abandoned).unwrap();

        let settled = abandoned.settled_in_full();
        assert!(settled.unsettled_hold);
        ledger.post(&settled).unwrap();

        assert_eq!(ledger.held_microusd(), 0);
        assert_eq!(ledger.provider_microusd("claude"), 900);
    }

    #[test]
    fn a_hold_of_nothing_is_kept_without_moving_money() {
        let mut ledger = SpendLedger::new();
        assert!(ledger.reserve(&hold("a", "local", 0)).unwrap());

        assert_eq!(ledger.holds().count(), 1);
        assert_eq!(ledger.held_microusd(), 0);
    }

    #[test]
    fn spending_is_split_by_provider_and_summed() {
        let mut ledger = SpendLedger::new();
        ledger.post(&record("a", "claude", Some(1_000))).unwrap();
        ledger.post(&record("b", "claude", Some(500))).unwrap();
        ledger.post(&record("c", "local", Some(7))).unwrap();

        assert_eq!(ledger.provider_microusd("claude"), 1_500);
        assert_eq!(ledger.provider_microusd("local"), 7);
        assert_eq!(ledger.provider_microusd("absent"), 0);
        assert_eq!(ledger.total_microusd(), 1_507);
        assert!(ledger.is_balanced());

        let spend = ledger.spend();
        assert_eq!(spend.total_microusd(), 1_507);
        assert_eq!(spend.for_provider("claude"), 1_500);
        assert!(spend.unpriced().is_empty());
    }

    #[test]
    fn a_key_posted_twice_is_counted_once() {
        let mut ledger = SpendLedger::new();
        assert!(ledger.post(&record("a", "claude", Some(1_000))).unwrap());
        assert!(!ledger.post(&record("a", "claude", Some(9_999))).unwrap());

        assert_eq!(ledger.total_microusd(), 1_000);
        assert_eq!(ledger.len(), 1);
    }

    #[test]
    fn a_free_request_is_remembered_and_moves_no_money() {
        let mut ledger = SpendLedger::new();
        assert!(ledger.post(&record("a", "local", Some(0))).unwrap());

        assert!(ledger.contains("a"));
        assert_eq!(ledger.total_microusd(), 0);
        assert!(ledger.spend().unpriced().is_empty());
    }

    #[test]
    fn tokens_without_a_price_mark_the_provider_unpriced() {
        let mut ledger = SpendLedger::new();
        ledger.post(&record("a", "mystery", None)).unwrap();
        ledger.post(&record("b", "claude", Some(3))).unwrap();

        let spend = ledger.spend();
        assert_eq!(spend.unpriced(), ["mystery".to_owned()]);
        assert_eq!(spend.total_microusd(), 3);
    }

    #[test]
    fn an_unpriced_record_without_tokens_marks_nothing() {
        let mut ledger = SpendLedger::new();
        let mut empty = record("a", "mystery", None);
        empty.usage = Usage::default();
        ledger.post(&empty).unwrap();

        assert!(ledger.spend().unpriced().is_empty());
    }

    #[test]
    fn replaying_stored_records_gives_the_same_spend() {
        let records = [
            record("a", "claude", Some(1_000)),
            record("b", "local", Some(250)),
            record("a", "claude", Some(1_000)),
            record("c", "mystery", None),
        ];
        let mut live = SpendLedger::new();
        for record in &records {
            live.post(record).unwrap();
        }

        let rebuilt = SpendLedger::replay(&records).unwrap();

        assert_eq!(rebuilt.spend(), live.spend());
        assert_eq!(rebuilt.len(), 3);
    }

    #[test]
    fn a_time_that_cannot_be_a_date_is_refused_and_changes_nothing() {
        let mut ledger = SpendLedger::new();
        let mut broken = record("a", "claude", Some(5));
        broken.posted_at_ms = i64::MAX;

        let error = ledger.post(&broken).unwrap_err();

        assert_eq!(error.key, "a");
        assert!(!ledger.contains("a"));
        assert_eq!(ledger.total_microusd(), 0);
    }

    #[test]
    fn the_largest_amount_is_posted_whole() {
        let mut ledger = SpendLedger::new();
        ledger.post(&record("a", "claude", Some(u64::MAX))).unwrap();
        ledger.post(&record("b", "claude", Some(1))).unwrap();

        // The book holds the balance in 128 bits; what is reported saturates.
        assert_eq!(ledger.provider_microusd("claude"), u64::MAX);
        assert_eq!(ledger.total_microusd(), u64::MAX);
    }

    #[test]
    fn tokens_are_counted_per_provider_and_survive_a_replay() {
        let record = |key: &str, provider: &str, input: u64| SpendRecord {
            key: key.to_owned(),
            provider: provider.to_owned(),
            model: "m".to_owned(),
            usage: Usage {
                input_tokens: input,
                output_tokens: 5,
                ..Usage::default()
            },
            cost_microusd: None,
            posted_at_ms: 1_798_156_800_000,
            unsettled_hold: false,
            charged_tokens: None,
        };
        let records = [
            record("a", "plan", 100),
            record("b", "plan", 20),
            record("c", "other", 1),
        ];

        let ledger = SpendLedger::replay(&records).unwrap();

        assert_eq!(ledger.provider_tokens("plan"), 130);
        assert_eq!(ledger.provider_tokens("other"), 6);
        assert_eq!(ledger.spend().tokens_for("plan"), 130);
        // Tokens are not money: the book stays empty and balanced.
        assert_eq!(ledger.total_microusd(), 0);
        assert!(ledger.is_balanced());
    }

    #[test]
    fn a_token_hold_is_set_aside_then_given_back_or_charged_in_full() {
        let hold = |key: &str| SpendHold {
            key: key.to_owned(),
            provider: "plan".to_owned(),
            model: "m".to_owned(),
            bound_microusd: 0,
            bound_tokens: 400,
            placed_at_ms: 1_798_156_800_000,
        };
        let mut ledger = SpendLedger::new();

        assert!(ledger.reserve(&hold("kept")).unwrap());
        assert!(ledger.reserve(&hold("dropped")).unwrap());
        assert_eq!(ledger.provider_held_tokens("plan"), 800);

        ledger.release("dropped", 1_798_156_800_001);
        assert_eq!(ledger.provider_held_tokens("plan"), 400);
        assert_eq!(ledger.provider_tokens("plan"), 0);

        // What the request used is not known, so the whole hold counts.
        let charge = hold("kept").settled_in_full();
        assert_eq!(charge.charged_tokens, Some(400));
        assert!(ledger.post(&charge).unwrap());
        assert_eq!(ledger.provider_held_tokens("plan"), 0);
        assert_eq!(ledger.provider_tokens("plan"), 400);
    }
}
