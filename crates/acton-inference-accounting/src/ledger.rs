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
//! };
//!
//! assert!(ledger.post(&record).unwrap());
//! // The same request recorded twice is counted once.
//! assert!(!ledger.post(&record).unwrap());
//! assert_eq!(ledger.spend().total_microusd(), 1_500);
//! ```

use crate::budget::Spend;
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
        }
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
    /// in which case nothing changes.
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
                let transaction = entry(date, record, &expense, &self.payable, amount)
                    .map_err(|error| failed(error))?;
                self.book.post(transaction);
            }
        }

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
        self.expense
            .get(provider)
            .and_then(|account| self.book.balance_for(account).ok())
            .map_or(0, |balance| {
                u64::try_from(balance.minor_units()).unwrap_or(u64::MAX)
            })
    }

    /// What every provider has spent together, in micro-USD. This is the
    /// balance owed to providers, the other side of every expense.
    #[must_use]
    pub fn total_microusd(&self) -> u64 {
        self.book
            .balance_for(&self.payable)
            .ok()
            .map_or(0, |balance| {
                u64::try_from(balance.minor_units()).unwrap_or(u64::MAX)
            })
    }

    /// Spending split by provider, in the form the budget functions take.
    #[must_use]
    pub fn spend(&self) -> Spend {
        Spend::from_priced(
            self.expense
                .keys()
                .map(|provider| (provider.clone(), self.provider_microusd(provider))),
            self.unpriced.iter().cloned(),
        )
    }

    /// Whether total debits equal total credits. Always true unless the
    /// arithmetic overflowed.
    #[must_use]
    pub fn is_balanced(&self) -> bool {
        self.book.is_balanced().unwrap_or(false)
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
        }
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

        // The balance is held in 128 bits; what is reported saturates.
        assert_eq!(ledger.provider_microusd("claude"), u64::MAX);
        assert!(ledger.is_balanced());
    }
}
