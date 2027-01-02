//! The [`CostAccountant`] actor and the snapshot it answers with.
//!
//! # Why an actor
//!
//! Running totals are mutable state that several producers write to. Giving
//! them one owning actor is what makes the tallies correct without a lock:
//! the message loop *is* the mutual exclusion, and every provider in the
//! runtime can broadcast concurrently without contending.
//!
//! # Shape
//!
//! - [`UsageReport`] folds in through `mutate_on`. It touches nothing but
//!   `actor.model`; the only things it sends are budget events and, with a
//!   ledger, a record for the journal.
//! - [`GetUsage`] and [`CheckBudget`] are answered from `act_on` through the
//!   envelope's reply address, so reads run concurrently with each other.
//! - Token tallies are priced **at snapshot time**, so re-pricing is a
//!   config change rather than a data migration.
//!
//! # Requests on their way
//!
//! What a request costs is known when it has ended. Until then the most it
//! can cost is noted under its key, and a request beside it is refused when
//! all of them together could cross a cap. One that is alone is not refused
//! for its size.
//!
//! - [`ReserveBudget`] is answered at once. A `ReserveInTurn` waits in the
//!   model, with its reply envelope, until there is room, first come first
//!   served. It is decided about again whenever a request ends or a cap
//!   changes.
//! - A request is over when its provider says so with [`RoundSettled`], which
//!   comes after its [`UsageReport`], when whoever sent it leaves, or when it
//!   was never sent ([`ReleaseBudget`]).
//!
//! # With a ledger
//!
//! A budget that names a ledger file changes where spend comes from. The
//! accountant then owns a double-entry ledger, rebuilt at launch from the
//! file, and reads spend from it. A separate journal actor owns the file.
//! The accountant sends it records and holds in batches, one batch at a
//! time, and the journal answers each batch with a message. What the
//! accountant decides while a batch is being written waits in the
//! accountant's own queue, so the accountant never waits for the journal
//! and never for room in its mailbox.
//!
//! - [`ReserveBudget`] sets an estimate of a request's worst case aside. It
//!   is a mutation, so two requests cannot both be allowed against the same
//!   room. The reply envelope is kept in the model and answered when the
//!   journal reports the hold stored. Unlike without a ledger, a request that
//!   is alone is refused as well when its worst case does not fit.
//! - A `ReserveInTurn` waits only for others. One that does not fit on its
//!   own is refused, also when it comes to that while it waits. The file
//!   hears of it when there is room, so a process that ends meanwhile leaves
//!   no hold for it.
//! - A [`UsageReport`] for a request with a hold is kept, not posted.
//! - [`RoundSettled`], from the provider, settles the hold: the reported
//!   cost for a clean answer, the whole hold for a request whose outcome is
//!   unknown, nothing for one that was never served.
//! - [`ReleaseBudget`] gives back a hold whose request never reached a
//!   provider.
//! - A write the journal could not make stops every later request.
//!
//! The accountant is a plain top-level actor, deliberately **not**
//! supervised: a restart would zero the tallies it exists to keep.

use crate::accounting::allowances::{
    AllowanceEnded, Allowances, ChangeAllowance, CheckUnder, CloseAllowance, OpenAllowance,
    ReportUnder, ReserveUnder, Under,
};
use crate::accounting::budget::{
    self, room_taken, BudgetConfig, BudgetDecision, BudgetEvent, BudgetScope, BudgetStatus,
    CheckBudget, ReleaseBudget, ReserveBudget, Spend, CHATGPT_SIGN_IN,
};
use crate::accounting::journal::{
    BatchWritten, JournalWrite, RememberService, WriteBatch, BATCH_LIMIT,
};
use crate::accounting::ledger::{SpendHold, SpendLedger, SpendRecord};
use crate::accounting::prices;
use crate::accounting::pricing::{microusd_to_usd, CostBreakdown, ModelPricing, PricingTable};
use crate::config::keeper::ConfigHeld;
use crate::facade::roster::RosterView;
use crate::messages::{RoundOutcome, RoundSettled, Usage, UsageReport};
use crate::providers::ProviderLocation;
use crate::tell;
use crate::types::AllowanceId;
use acton_reactive::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

/// What the log calls the lines about a cap that comes near or is reached,
/// so that a program that shows a [`BudgetEvent`] itself can leave them out.
pub(crate) const BUDGET_EVENTS: &str = "acton_ai::budget_events";

/// Asks the accountant for a snapshot of everything tallied so far.
#[acton_message]
#[derive(Serialize, Deserialize)]
pub struct GetUsage;

impl Request for GetUsage {
    type Response = UsageSnapshot;
}

/// A point-in-time view of everything the accountant has tallied.
///
/// Plain data: taking one neither resets the totals nor blocks further
/// tallying.
#[acton_message]
#[derive(Serialize, Deserialize)]
#[non_exhaustive]
pub struct UsageSnapshot {
    /// Grand total across every provider.
    pub totals: Usage,
    /// How many requests were reported in total.
    pub requests: u64,
    /// Grand-total cost, or `None`.
    ///
    /// `None` means at least one provider with recorded usage has no
    /// configured pricing, so no honest grand total exists — a sum over just
    /// the priced providers would read as the whole bill while silently
    /// omitting part of it. Per-provider costs below are still populated
    /// wherever they are known.
    pub cost: Option<CostBreakdown>,
    /// Per-provider tallies, keyed by configured provider name.
    pub providers: BTreeMap<String, ProviderUsage>,
    /// Where spending stands against the configured caps.
    ///
    /// `None` means no budget is configured — never "a budget with nothing
    /// spent against it".
    pub budget: Option<BudgetStatus>,
    /// How many of [`requests`](Self::requests) were counted by estimate,
    /// because the provider reported no usage for them. When this is not
    /// zero, the tokens and costs above are partly the runtime's own
    /// estimate and are best shown as approximate.
    #[serde(default)]
    pub estimated_requests: u64,
    /// What this runtime was started with from an earlier one, through
    /// [`ActonAIBuilder::spend_carried`](crate::facade::ActonAIBuilder::spend_carried).
    ///
    /// It is counted in [`budget`](Self::budget) and in
    /// [`spend`](Self::spend), with a cap and without one, and is no part
    /// of `totals`, `requests`, `cost` or `providers`, which are this
    /// runtime's own work. Empty when nothing was carried, and when a ledger file keeps
    /// the count.
    #[serde(default)]
    pub carried: SpendCarried,
    /// What this runtime's requests and what was [`carried`](Self::carried)
    /// cost together, in micro-USD, priced by the accountant with this
    /// runtime's own rates: the figure a dollar cap is held against,
    /// whether or not one is set. Providers without a price add nothing to
    /// it and are named in [`unpriced`](Self::unpriced).
    #[serde(default)]
    pub counted_microusd: u64,
    /// The providers whose counted tokens, this runtime's own or carried,
    /// have no price here, in order of name.
    #[serde(default)]
    pub unpriced: Vec<String>,
}

/// What earlier runtimes used, to start the next one's caps from.
///
/// An application that starts a runtime for each piece of work, one after
/// another, takes this from the one that stopped and gives it to the next:
///
/// ```rust,ignore
/// let carried = first.usage().await?.to_carry();
/// first.shutdown().await?;
/// let second = ActonAI::builder()
///     .from_config()?
///     .spend_carried(carried)
///     .launch()
///     .await?;
/// ```
///
/// It holds tokens by provider and no dollar amounts: the next runtime
/// prices them with its own rates, as it prices its own requests, so a cap
/// in dollars and a cap in tokens both go on from where they stood. It can
/// be stored and read back with `serde`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SpendCarried {
    /// What was used, by configured provider name.
    pub providers: BTreeMap<String, Usage>,
    /// Whether any of it was counted by estimate.
    #[serde(default)]
    pub estimated: bool,
}

impl SpendCarried {
    /// Nothing carried.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds what one provider used.
    #[must_use]
    pub fn with_provider(mut self, name: impl Into<String>, usage: Usage) -> Self {
        *self.providers.entry(name.into()).or_default() += usage;
        self
    }

    /// All tokens, of every provider.
    #[must_use]
    pub fn total_tokens(&self) -> u64 {
        let used = self.providers.values().map(Usage::total_tokens);
        used.fold(0, u64::saturating_add)
    }

    /// Adds what `other` holds.
    pub(crate) fn add(&mut self, other: &Self) {
        for (name, usage) in &other.providers {
            *self.providers.entry(name.clone()).or_default() += *usage;
        }
        self.estimated |= other.estimated;
    }

    /// What is in this one beyond `other`, which is a part of it.
    pub(crate) fn beyond(&self, other: &Self) -> Self {
        let less = |usage: &Usage, was: Usage| Usage {
            input_tokens: usage.input_tokens.saturating_sub(was.input_tokens),
            output_tokens: usage.output_tokens.saturating_sub(was.output_tokens),
            reasoning_tokens: usage.reasoning_tokens.saturating_sub(was.reasoning_tokens),
            cache_read_tokens: usage
                .cache_read_tokens
                .saturating_sub(was.cache_read_tokens),
            cache_creation_tokens: usage
                .cache_creation_tokens
                .saturating_sub(was.cache_creation_tokens),
        };
        let was = |name: &String| other.providers.get(name).copied().unwrap_or_default();
        let left = self.providers.iter();
        let left = left.map(|(name, usage)| (name.clone(), less(usage, was(name))));
        Self {
            providers: left.filter(|(_, usage)| !usage.is_empty()).collect(),
            estimated: self.estimated,
        }
    }

    /// Whether there is nothing to carry.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.providers.values().all(Usage::is_empty)
    }
}

impl UsageSnapshot {
    /// What to start the next runtime's caps from: this runtime's own use,
    /// and what it was itself started with.
    ///
    /// Take it once the runtime's work is done. A request still running is
    /// not in it.
    #[must_use]
    pub fn to_carry(&self) -> SpendCarried {
        let mut carried = self.carried.clone();
        for (name, provider) in &self.providers {
            *carried.providers.entry(name.clone()).or_default() += provider.usage;
        }
        carried.estimated |= self.estimated_requests > 0;
        carried
    }

    /// The tally for one configured provider, if it recorded anything.
    #[must_use]
    pub fn provider(&self, name: &str) -> Option<&ProviderUsage> {
        self.providers.get(name)
    }

    /// Grand total cost in dollars, when one is known.
    #[must_use]
    pub fn total_usd(&self) -> Option<f64> {
        self.cost.map(|cost| cost.total_usd())
    }

    /// What to show for "spent so far", as the chat's status row does.
    ///
    /// It is what the runtime's caps count, with a cap and without one:
    /// this runtime's own requests and what was
    /// [`carried`](Self::carried) from earlier ones, priced together by
    /// the accountant. An application that starts one runtime after
    /// another and hands the count on therefore sees one figure that goes
    /// on. Against a process-wide cap the cap comes with it.
    ///
    /// `None` when there is nothing honest to show: without a cap, no
    /// request yet and nothing carried, or a provider that answered this
    /// runtime has no price. Carried tokens of a provider without a price
    /// are in no dollar figure; [`SpendSoFar::unpriced`] says so.
    #[must_use]
    pub fn spend(&self) -> Option<SpendSoFar> {
        let estimated = self.estimated_requests > 0 || self.carried.estimated;
        let unpriced = !self.unpriced.is_empty();
        if let Some(total) = self.budget.as_ref().and_then(|budget| budget.total) {
            return Some(SpendSoFar {
                spent_microusd: total.spent_microusd,
                cap_microusd: Some(total.limit_microusd),
                estimated,
                unpriced,
                one_provider: false,
            });
        }
        // This runtime's own work has to be priced in full, as before.
        self.cost?;
        if self.requests == 0 && self.carried.is_empty() {
            return None;
        }
        Some(SpendSoFar {
            spent_microusd: self.counted_microusd,
            cap_microusd: None,
            estimated,
            unpriced,
            one_provider: false,
        })
    }

    /// What has been spent, as it matters to someone who works with the
    /// provider `name`: against the cap in dollars that refuses it first.
    ///
    /// That is [`spend`](Self::spend) unless a cap on the provider, or on
    /// the one whose further model it is, has less left than the
    /// process-wide one. The figures are then of that cap.
    #[must_use]
    pub fn spend_on(&self, name: &str) -> Option<SpendSoFar> {
        let nearest = self.budget.as_ref().and_then(|budget| {
            let cap = budget.nearest_dollar_cap(name)?;
            Some((budget, cap, cap.provider?))
        });
        let Some((budget, cap, capped)) = nearest else {
            return self.spend();
        };
        // The figure is that of everything the cap counts, and so is what
        // there is to say about it.
        let counts = |other: &String| {
            let service = budget.services.get(other);
            other == capped || service.is_some_and(|service| service == capped)
        };
        let estimated = self
            .providers
            .iter()
            .any(|(other, provider)| provider.estimated_requests > 0 && counts(other));
        Some(SpendSoFar {
            spent_microusd: cap.status.spent_microusd,
            cap_microusd: Some(cap.status.limit_microusd),
            estimated: estimated || self.carried.estimated,
            unpriced: self.unpriced.iter().any(counts),
            one_provider: true,
        })
    }
}

/// What has been spent, and the cap it counts against when there is one.
///
/// Read it from [`UsageSnapshot::spend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SpendSoFar {
    /// Spent so far, in micro-USD.
    pub spent_microusd: u64,
    /// The process-wide cap, in micro-USD, when one is set.
    pub cap_microusd: Option<u64>,
    /// Whether part of the figure is the runtime's estimate, because a
    /// provider reported no usage for a request. Show it as approximate.
    #[serde(default)]
    pub estimated: bool,
    /// Whether tokens are counted that the figure leaves out, because
    /// their provider has no price in this runtime: with nothing else
    /// said, tokens carried from an earlier runtime. The figure is then
    /// less than what was spent.
    #[serde(default)]
    pub unpriced: bool,
    /// Whether the figures are those of one provider, with its further
    /// models, against the cap on it, and not of everything.
    #[serde(default)]
    pub one_provider: bool,
}

impl SpendSoFar {
    /// Spent so far, in dollars.
    #[must_use]
    pub fn spent_usd(&self) -> f64 {
        microusd_to_usd(self.spent_microusd)
    }

    /// The process-wide cap in dollars, when one is set.
    #[must_use]
    pub fn cap_usd(&self) -> Option<f64> {
        self.cap_microusd.map(microusd_to_usd)
    }
}

/// One provider's slice of a [`UsageSnapshot`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ProviderUsage {
    /// Total usage across every model this provider served.
    pub usage: Usage,
    /// Requests this provider reported.
    pub requests: u64,
    /// How many of them were counted by estimate, because the provider
    /// reported no usage.
    #[serde(default)]
    pub estimated_requests: u64,
    /// Cost, or `None` when this provider has no configured pricing.
    pub cost: Option<CostBreakdown>,
    /// Per-model breakdown, keyed by model name.
    pub models: BTreeMap<String, ModelUsage>,
}

impl ProviderUsage {
    /// The tally for one model this provider served.
    #[must_use]
    pub fn model(&self, name: &str) -> Option<&ModelUsage> {
        self.models.get(name)
    }
}

/// One model's slice of a [`ProviderUsage`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelUsage {
    /// Usage attributed to this model.
    pub usage: Usage,
    /// Requests attributed to this model.
    pub requests: u64,
    /// Cost, or `None` when the owning provider has no configured pricing.
    pub cost: Option<CostBreakdown>,
}

/// Running tally for one provider. The actor's internal shape; the snapshot
/// types above are what callers see.
#[derive(Debug, Clone, Default)]
struct ProviderTally {
    usage: Usage,
    requests: u64,
    estimated_requests: u64,
    by_model: HashMap<String, ModelTally>,
}

/// Running tally for one model within a provider.
#[derive(Debug, Clone, Default)]
struct ModelTally {
    usage: Usage,
    requests: u64,
}

/// A budget's ledger file, as the accountant holds it.
///
/// The accountant owns the in-memory ledger and makes every decision from
/// it. The journal actor owns the file. Records travel one way, accountant
/// to journal; only a failed write travels back.
#[derive(Debug, Clone)]
pub(crate) struct DurableLedger {
    /// Everything spent against this file, by any process that used it.
    book: SpendLedger,
    /// The actor that writes records to the file.
    journal: ActorHandle,
    /// Where the file is, for messages.
    path: PathBuf,
    /// Why the ledger can no longer be trusted, once a write has failed.
    failure: Option<String>,
    /// Requests whose hold is being written. Each is answered when the
    /// journal says the hold is on disk.
    waiting: HashMap<String, OutboundEnvelope>,
    /// Usage reported for requests that still have a hold. It is posted
    /// when the provider says how the request ended, because a request that
    /// was cut short can cost more than it reported.
    reported: HashMap<String, SpendRecord>,
    /// Writes decided and not yet sent to the journal, oldest first.
    outbox: VecDeque<JournalWrite>,
    /// Whether a batch is with the journal and not yet answered. While one
    /// is, new writes wait in `outbox`.
    awaiting_journal: bool,
}

impl DurableLedger {
    /// Queues a write, if there is one, and returns the next batch for the
    /// journal with the address to send it to.
    ///
    /// Returns nothing while an earlier batch is unanswered: the write stays
    /// queued and goes out when [`BatchWritten`] arrives. One batch at a
    /// time is what keeps the journal's mailbox from ever filling, so the
    /// accountant never waits for room in it.
    fn dispatch(&mut self, write: Option<JournalWrite>) -> Option<(MessageAddress, WriteBatch)> {
        self.outbox.extend(write);
        if self.awaiting_journal || self.outbox.is_empty() {
            return None;
        }
        let count = self.outbox.len().min(BATCH_LIMIT);
        let writes = self.outbox.drain(..count).collect();
        self.awaiting_journal = true;
        Some((self.journal.reply_address(), WriteBatch { writes }))
    }

    /// What is left to write when the accountant has stopped.
    ///
    /// A request whose hold was being written then never got its answer, and
    /// so is never sent. Its hold is taken out of the file again, or it would
    /// be charged when the file is next opened.
    fn last_writes(&self) -> Vec<JournalWrite> {
        let never_sent = self.waiting.keys().cloned().map(JournalWrite::Drop);
        self.outbox
            .iter()
            .filter(|write| match write {
                JournalWrite::Hold(hold) => !self.waiting.contains_key(&hold.key),
                JournalWrite::Append(_) | JournalWrite::Drop(_) => true,
            })
            .cloned()
            .chain(never_sent)
            .collect()
    }

    /// Rebuilds the ledger from the records a journal held when it was
    /// opened.
    ///
    /// A stored record keeps the cost it was given. One stored without a
    /// cost is priced now if its provider has rates today, so that adding
    /// the missing rates is enough to make the cap usable again.
    pub(crate) fn rebuild(
        records: &[SpendRecord],
        pricing: &PricingTable,
        journal: ActorHandle,
        path: PathBuf,
    ) -> Result<Self, crate::error::ActonAIError> {
        let priced = records.iter().map(|record| {
            let mut record = record.clone();
            if record.cost_microusd.is_none() {
                record.cost_microusd = pricing
                    .cost_for(&record.provider, &record.usage)
                    .map(|cost| cost.total_microusd);
            }
            record
        });
        let mut book = SpendLedger::new();
        for record in priced {
            book.post(&record).map_err(|error| {
                crate::error::ActonAIError::configuration(
                    "budget.ledger",
                    format!(
                        "the spend ledger at {} could not be read: {error}",
                        path.display()
                    ),
                )
            })?;
        }
        Ok(Self {
            book,
            journal,
            path,
            failure: None,
            waiting: HashMap::new(),
            outbox: VecDeque::new(),
            awaiting_journal: false,
            reported: HashMap::new(),
        })
    }

    /// Posts a record to the in-memory ledger and hands it back for the
    /// journal. `None` when the key was already counted, or when it could
    /// not be posted, which stops further requests.
    fn post(&mut self, record: SpendRecord) -> Option<SpendRecord> {
        match self.book.post(&record) {
            Ok(true) => Some(record),
            // Already counted: the same request reported twice.
            Ok(false) => None,
            Err(error) => {
                tracing::error!(ledger = %self.path.display(), %error, "spend not recorded");
                self.failure = Some(error.to_string());
                None
            }
        }
    }
}

/// State owned by the cost accountant.
#[acton_actor]
pub struct CostAccountant {
    /// Grand total across every provider.
    totals: Usage,
    /// Total requests reported.
    requests: u64,
    /// Per-provider tallies, keyed by configured provider name.
    by_provider: HashMap<String, ProviderTally>,
    /// The rates in force. Read only at snapshot time, so it never sits on
    /// the fold path.
    pricing: PricingTable,
    /// The caps to enforce, installed at spawn. `None` disables enforcement
    /// entirely: [`CheckBudget`] is never asked, and the fold does no extra
    /// work.
    budget: Option<BudgetConfig>,
    /// The budget's ledger file, when it keeps one. With a ledger, spend is
    /// read from it and so includes what earlier processes spent. Without
    /// one, spend is priced from this process's tallies.
    ledger: Option<DurableLedger>,
    /// The most that each request on its way can cost, by its key. Kept
    /// without a ledger, which keeps its own. A request is in here from when
    /// it is let go until its usage is counted or whoever sent it says that
    /// it is over, so nothing is counted twice and nothing is left behind.
    on_their_way: BTreeMap<String, SpendHold>,
    /// Requests that wait until there is room for them beside those on their
    /// way, first come first served. Only here, also with a ledger: its file
    /// hears of a request once there is room for it.
    waiting: Vec<Waiting>,
    /// The most output each provider may be asked for, in tokens. Part of
    /// the most a request can cost.
    output_limits: HashMap<String, u64>,
    /// Requests counted by estimate, because the provider reported no
    /// usage for them.
    estimated_requests: u64,
    /// What earlier runtimes used, counted against the caps beside this
    /// one's own tallies. Installed at spawn and never changed. Empty when
    /// a ledger keeps the count: the file already holds what was spent, and
    /// counting it here as well would count it twice.
    carried: SpendCarried,
    /// Set when the caps are the configuration's, and so change when the
    /// configuration keeper says its `[budget]` section did. Prices then
    /// follow it too, all but the program's own, which are in here. `None`
    /// for caps the program set on the builder: those are the program's,
    /// and the prices stay the ones it checked them against.
    follows: Option<Follows>,
    /// What parts of the work may use, and what they used.
    allowances: Allowances,
}

/// What the program settled at launch and the configuration does not move,
/// for an accountant that follows the configuration.
#[derive(Debug, Clone, Default)]
pub(crate) struct Follows {
    /// The prices that are the program's own.
    pub(crate) own_prices: PricingTable,
    /// The runtime's providers that use the ChatGPT sign-in, which a cap on
    /// it counts.
    pub(crate) on_sign_in: BTreeSet<String>,
    /// The provider entry each further model belongs to, by the model's
    /// provider name, with those a ledger file remembers. A cap on the
    /// entry counts them.
    pub(crate) services: BTreeMap<String, String>,
}

/// A request that waits for room, and who to tell once there is some.
#[derive(Debug, Clone)]
struct Waiting {
    request: ReserveBudget,
    under: Under,
    /// The most it can cost, by the prices and caps there were when it was
    /// last decided about.
    hold: SpendHold,
    asker: OutboundEnvelope,
}

/// An answer that is due, and who gets it.
type Answer = (OutboundEnvelope, BudgetDecision);

/// What a change of the books leads to: the next writes for the journal, and
/// the answers that are due now.
struct Due {
    batch: Option<(MessageAddress, WriteBatch)>,
    answers: Vec<Answer>,
}

impl Due {
    /// The batch in an envelope that `to` makes for the journal, and the
    /// answers.
    ///
    /// `to` is a handler's `new_envelope`, so that the journal's answer comes
    /// back to the accountant as a message.
    fn addressed(
        self,
        to: impl FnOnce(&MessageAddress) -> OutboundEnvelope,
    ) -> (Option<(OutboundEnvelope, WriteBatch)>, Vec<Answer>) {
        let batch = self.batch.map(|(journal, batch)| (to(&journal), batch));
        (batch, self.answers)
    }
}

/// What a provider that comes to be counted costs, and who says so.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PriceOf {
    /// The configuration these books follow, as it is now.
    Configuration(Option<ModelPricing>),
    /// The program, so the configuration does not move it.
    Program(ModelPricing),
    /// The configuration of a runtime that works beside this one. A price
    /// that is known here already stands.
    Beside(Option<ModelPricing>),
}

/// Asks the accountant to count a provider that is new to the runtime, a
/// further model of `entry`, under the caps on that entry.
#[acton_message]
pub(crate) struct CountModel {
    pub(crate) name: String,
    pub(crate) entry: String,
    pub(crate) price: PriceOf,
    /// Whether it uses the ChatGPT sign-in.
    pub(crate) on_sign_in: bool,
    /// The most output one request may ask for, in tokens.
    pub(crate) output_limit: u64,
}

impl Request for CountModel {
    type Response = ModelCounted;
}

/// Tells the accountant that nobody waits any longer for a request that was
/// handed to a provider: it ended, it was cancelled, or its runtime stopped.
///
/// What it could have cost is then no longer held against others. Books with
/// a ledger don't go by this. There the provider settles the request.
#[acton_message]
pub(crate) struct RequestOver {
    pub(crate) key: String,
}

/// Asks the accountant to let one request go, like [`ReserveBudget`], unless
/// it would have to wait for that as a [`ReserveInTurn`].
///
/// For whoever says that it waits before it does. The difference to a
/// [`ReserveBudget`] is that it does not pass those that wait already.
#[acton_message]
pub(crate) struct ReserveIfRoom(pub(crate) ReserveBudget, pub(crate) Under);

impl Request for ReserveIfRoom {
    type Response = BudgetDecision;
}

/// Asks the accountant to let one request go, like [`ReserveBudget`], and to
/// answer only when there is room for it beside the requests on their way.
///
/// It is refused when a cap is reached, and never because of what others
/// could still cost: then it waits its turn. Books with a ledger also refuse
/// it when it does not fit under a cap on its own, at once or as soon as that
/// is so. They answer once its hold is on disk, and the file knows nothing of
/// it before there is room.
///
/// A caller that leaves takes its place in the queue back with
/// [`ReleaseBudget`]. One whose accountant stops gets no reply.
#[acton_message]
pub(crate) struct ReserveInTurn(pub(crate) ReserveBudget, pub(crate) Under);

impl Request for ReserveInTurn {
    type Response = BudgetDecision;
}

/// Asks which requests wait for room, in their order.
#[cfg(test)]
#[acton_message]
struct AskQueued;

/// Answers an [`AskQueued`] with their keys.
#[cfg(test)]
#[acton_message]
struct Queued(Vec<String>);

#[cfg(test)]
impl Request for AskQueued {
    type Response = Queued;
}

/// Answers a [`CountModel`].
#[acton_message]
pub(crate) struct ModelCounted {
    pub(crate) name: String,
    /// Why the runtime can't have it. Nothing changed then.
    pub(crate) refused: Option<String>,
}

impl CostAccountant {
    /// Counts a further model from now on, or says why it can't: a cap in
    /// dollars would not see what it spends.
    fn take(&mut self, new: &CountModel) -> Result<(), String> {
        let known = self.pricing.get(&new.name).copied();
        let price = match new.price {
            PriceOf::Configuration(price) => price.or(known),
            PriceOf::Program(price) => Some(price),
            PriceOf::Beside(price) => known.or(price),
        };
        let budget = self.budget.clone().map(|caps| {
            let service = (new.name.clone(), new.entry.clone());
            let caps = caps.with_services([service]);
            if !new.on_sign_in {
                return caps;
            }
            let sharing: Vec<String> = caps
                .shared_token_caps()
                .find(|(name, _)| *name == CHATGPT_SIGN_IN)
                .map(|(_, cap)| cap.providers().map(str::to_string).collect())
                .unwrap_or_default();
            caps.shared_by(
                CHATGPT_SIGN_IN,
                sharing.into_iter().chain([new.name.clone()]),
            )
        });
        let blind = budget.as_ref().is_some_and(|caps| {
            caps.has_dollar_cap()
                && !caps.allow_unpriced()
                && price.is_none()
                && !caps.is_token_capped(&new.name)
        });
        if blind {
            return Err(if new.on_sign_in {
                format!(
                    "There is a cap in dollars, and '{}' uses a ChatGPT plan, which has no \
                     price, so the cap would not see it. Set a cap in tokens on the sign-in \
                     first: chatgpt_tokens under [budget].",
                    new.name
                )
            } else {
                format!(
                    "There is a cap in dollars and no price for '{}', so the cap would not see \
                     what it spends. Give it a price first, under {}, or cap '{}' in tokens.",
                    new.name,
                    crate::config::models::price_table(&new.entry, &new.name),
                    new.entry
                )
            });
        }
        self.budget = budget;
        if let Some(price) = price {
            self.pricing.insert(new.name.clone(), price);
        }
        if let Some(follows) = &mut self.follows {
            if let PriceOf::Program(price) = new.price {
                follows.own_prices.insert(new.name.clone(), price);
            }
            follows.services.insert(new.name.clone(), new.entry.clone());
            if new.on_sign_in {
                follows.on_sign_in.insert(new.name.clone());
            }
        }
        self.output_limits
            .insert(new.name.clone(), new.output_limit);
        Ok(())
    }

    /// Takes over the prices and caps of the configuration the keeper holds
    /// now, for books that follow it.
    fn follow(&mut self, held: &ConfigHeld) {
        let Some(own) = &self.follows else {
            return;
        };
        // The tallies are tokens and are priced when they are read, so a
        // new price counts for what was used before it as well: a price
        // that was missing or wrong is put right for the whole run. What a
        // ledger file holds keeps the cost it was written with.
        if !prices::moved(&own.own_prices, &held.before, &held.after).is_empty() {
            self.pricing = prices::following(&own.own_prices, &self.pricing, &held.after);
            tracing::info!(
                revision = held.revision,
                "the prices follow the configuration"
            );
        }
        if held.before.budget == held.after.budget {
            return;
        }
        let caps = held
            .after
            .budget
            .as_ref()
            .map(crate::config::BudgetFileConfig::to_budget)
            .transpose();
        match caps {
            Ok(budget) => {
                tracing::info!(
                    revision = held.revision,
                    capped = budget.is_some(),
                    "the budget follows the configuration"
                );
                let on_sign_in = own.on_sign_in.clone();
                let services = own.services.clone();
                self.budget = budget.map(|caps| {
                    caps.shared_by(CHATGPT_SIGN_IN, on_sign_in)
                        .with_services(services)
                });
            }
            // The keeper refuses a budget that cannot be built, so this
            // is one it never checked. The caps in force stay.
            Err(error) => tracing::warn!(
                revision = held.revision,
                %error,
                "the configuration's new budget is not one, so the caps stay as they were"
            ),
        }
    }

    /// Spawns the accountant and subscribes it to [`UsageReport`].
    ///
    /// Register on the builder so the first usage report is counted.
    /// The broker does not replay reports sent before registration.
    ///
    /// `budget` is `None` when no caps are configured, which is the only
    /// thing that switches enforcement off — there is no separate flag.
    pub async fn spawn(
        runtime: &mut ActorRuntime,
        pricing: PricingTable,
        budget: Option<BudgetConfig>,
    ) -> ActorHandle {
        let (carried, limits) = (SpendCarried::default(), HashMap::new());
        Self::spawn_as(runtime, pricing, budget, None, carried, limits, None).await
    }

    /// Spawns the accountant. `output_limits` is the most output each
    /// provider may be asked for. With `follows`, which holds what is the
    /// program's own, its caps and every other price are replaced
    /// whenever the configuration keeper holds others.
    pub(crate) async fn spawn_as(
        runtime: &mut ActorRuntime,
        pricing: PricingTable,
        budget: Option<BudgetConfig>,
        ledger: Option<DurableLedger>,
        carried: SpendCarried,
        output_limits: HashMap<String, u64>,
        follows: Option<Follows>,
    ) -> ActorHandle {
        let mut builder =
            runtime.new_actor_with_name::<CostAccountant>("cost_accountant".to_string());
        let follows_config = follows.is_some();
        builder.model.follows = follows;

        // Installed directly on the idle builder rather than sent as a
        // message, so pricing is in place before the actor can receive
        // anything at all.
        builder.model.pricing = pricing;
        builder.model.budget = budget;
        // The count an earlier runtime handed on arrives as starting state,
        // like the rates: in place before the first message. With a ledger
        // it is left out, because the file is the count.
        builder.model.carried = if ledger.is_some() {
            SpendCarried::default()
        } else {
            carried
        };
        builder.model.ledger = ledger;
        builder.model.output_limits = output_limits;

        configure_handlers(&mut builder);

        builder.handle().subscribe::<UsageReport>().await;
        builder.handle().subscribe::<RoundSettled>().await;
        if follows_config {
            builder.handle().subscribe::<ConfigHeld>().await;
        }

        builder.start().await
    }

    /// Folds one report into the tallies. Pure: total in, totals updated.
    fn record(&mut self, report: &UsageReport) {
        self.totals += report.usage;
        self.requests += 1;

        let provider = self.by_provider.entry(report.provider.clone()).or_default();
        provider.usage += report.usage;
        provider.requests += 1;
        if report.estimated {
            self.estimated_requests += 1;
            provider.estimated_requests += 1;
        }

        let model = provider.by_model.entry(report.model.clone()).or_default();
        model.usage += report.usage;
        model.requests += 1;
    }

    /// Folds one report in and reports which caps it pushed spending past.
    ///
    /// The before/after pricing pass only happens when a budget exists, so
    /// the unbudgeted fold stays exactly as cheap as it was.
    ///
    /// With a ledger, the report is also posted to it, and the record to
    /// store is returned for the journal.
    fn record_and_detect(
        &mut self,
        report: &UsageReport,
        now_ms: i64,
    ) -> (Vec<BudgetEvent>, Option<SpendRecord>) {
        // What it used is counted from here on, and no longer what it could.
        let key = report.correlation_id.to_string();
        self.on_their_way.remove(&key);
        self.allowances.over(&key);
        let Some(budget) = self.budget.clone() else {
            self.record(report);
            return (Vec::new(), None);
        };

        let before = self.spend();
        let cost_before = self.provider_cost(&report.provider);
        self.record(report);
        let stored = self.post_to_ledger(report, cost_before, now_ms);
        let after = self.spend();

        (budget::crossings(&budget, &before, &after), stored)
    }

    /// What this process's tally for one provider costs at today's rates, or
    /// `None` when the provider has no rates.
    fn provider_cost(&self, provider: &str) -> Option<u64> {
        let usage = self
            .by_provider
            .get(provider)
            .map(|tally| tally.usage)
            .unwrap_or_default();
        self.pricing
            .cost_for(provider, &usage)
            .map(|cost| cost.total_microusd)
    }

    /// Posts a report that has just been folded in to the ledger.
    ///
    /// The cost recorded is how much the report raised the provider's
    /// priced tally. Adding those up gives exactly the figure `usage()`
    /// shows, with no rounding lost between requests.
    fn post_to_ledger(
        &mut self,
        report: &UsageReport,
        cost_before: Option<u64>,
        now_ms: i64,
    ) -> Option<SpendRecord> {
        let cost_after = self.provider_cost(&report.provider);
        let ledger = self.ledger.as_mut()?;
        let record = SpendRecord {
            key: report.correlation_id.to_string(),
            provider: report.provider.clone(),
            model: report.model.clone(),
            usage: report.usage,
            cost_microusd: cost_after.map(|after| after.saturating_sub(cost_before.unwrap_or(0))),
            posted_at_ms: now_ms,
            unsettled_hold: false,
            charged_tokens: None,
        };
        // A request with a hold is not posted yet. What it reported is kept
        // until the provider says how it ended. An estimate is not kept:
        // the request then settles as one that reported nothing, and its
        // whole hold is charged, which is the larger and safer figure.
        if ledger.book.hold(&record.key).is_some() {
            if !report.estimated {
                ledger.reported.insert(record.key.clone(), record);
            }
            return None;
        }
        ledger.post(record)
    }

    /// Settles what was set aside for a request, now that the provider has
    /// said how it ended.
    ///
    /// - Served in full, with usage: the reported cost replaces the hold.
    /// - Never served: the hold is given back.
    /// - Anything else, which is a request that was sent and cut short or
    ///   one that reported no usage at all: the whole hold is charged, or
    ///   the reported cost if that is larger. What it really cost is not
    ///   known and is at most that.
    ///
    /// A request with no hold was posted when its usage arrived, and this
    /// does nothing. Without a ledger, a request that ended is no longer on
    /// its way, and what it reported is counted already.
    fn settle(
        &mut self,
        settled: &RoundSettled,
        now_ms: i64,
    ) -> (Vec<BudgetEvent>, Option<JournalWrite>) {
        let key = settled.correlation_id.to_string();
        self.on_their_way.remove(&key);
        self.allowances.over(&key);
        let before = self.spend();
        let Some(ledger) = self.ledger.as_mut() else {
            return (Vec::new(), None);
        };
        let reported = ledger
            .reported
            .remove(&key)
            .filter(|record| !record.usage.is_empty());
        let Some(hold) = ledger.book.hold(&key).cloned() else {
            return (Vec::new(), None);
        };

        let write = match (settled.outcome, reported) {
            (RoundOutcome::Served | RoundOutcome::NotServed, Some(record)) => {
                ledger.post(record).map(JournalWrite::Append)
            }
            (RoundOutcome::NotServed, None) => {
                ledger.book.release(&key, now_ms);
                Some(JournalWrite::Drop(key))
            }
            (RoundOutcome::Unknown, reported) | (RoundOutcome::Served, reported @ None) => {
                let mut charge = hold.settled_in_full();
                charge.posted_at_ms = now_ms;
                if let Some(record) = reported {
                    charge.usage = record.usage;
                    charge.cost_microusd =
                        Some(hold.bound_microusd.max(record.cost_microusd.unwrap_or(0)));
                    // The same rule in tokens: the hold, or what was
                    // reported if that is more.
                    charge.charged_tokens = (hold.bound_tokens > 0)
                        .then(|| hold.bound_tokens.max(budget::counted_tokens(&record.usage)));
                }
                ledger.post(charge).map(JournalWrite::Append)
            }
        };

        let events = match &self.budget {
            Some(budget) => budget::crossings(budget, &before, &self.spend()),
            None => Vec::new(),
        };
        (events, write)
    }

    /// Prices the tallies into spend per scope.
    ///
    /// Uses the same snapshot-time pricing [`Self::snapshot`] does, so a cap
    /// is compared against exactly the figure `usage()` reports.
    ///
    /// With a ledger the figure comes from it instead, so it includes what
    /// earlier processes spent and keeps the cost each request was given.
    fn spend(&self) -> Spend {
        if let Some(ledger) = &self.ledger {
            return ledger.book.spend();
        }
        self.counted()
    }

    /// This runtime's own usage and what was carried, priced together at
    /// this runtime's rates.
    ///
    /// It is what a cap is held against when no ledger keeps the count,
    /// and what a snapshot reports as spent whether or not a cap is set,
    /// so the two cannot differ. With a ledger nothing is carried, and it
    /// is this runtime's own work.
    fn counted(&self) -> Spend {
        Spend::from_usage(
            &self.pricing,
            self.by_provider
                .iter()
                .map(|(name, tally)| (name.as_str(), tally.usage))
                .chain(
                    self.carried
                        .providers
                        .iter()
                        .map(|(name, usage)| (name.as_str(), *usage)),
                ),
        )
    }

    /// Decides whether one more request to `provider` may go out.
    ///
    /// Once a write to the ledger file has failed, every request is refused:
    /// spend the file does not hold would be forgotten by the next process.
    fn check(&self, provider: &str) -> BudgetDecision {
        if let Some(ledger) = &self.ledger {
            if let Some(reason) = &ledger.failure {
                return BudgetDecision::LedgerUnavailable {
                    ledger: ledger.path.display().to_string(),
                    reason: reason.clone(),
                };
            }
        }
        self.budget
            .as_ref()
            .map_or(BudgetDecision::Allowed, |budget| {
                budget::decide(budget, &self.spend(), provider)
            })
    }

    /// The same for a request that counts under allowances too, which come
    /// first: what is used up is most often the smallest part.
    fn check_under(&self, provider: &str, under: &Under) -> BudgetDecision {
        match self.allowances.check(provider, under, &self.pricing) {
            BudgetDecision::Allowed => self.check(provider),
            refused => refused,
        }
    }

    /// The most output `provider` may be asked for, in tokens.
    fn output_limit(&self, provider: &str) -> u64 {
        self.output_limits.get(provider).copied().unwrap_or(0)
    }

    /// An estimate of the most a request can cost: every input token at the dearest input
    /// rate, plus the provider's whole output limit. Zero for a provider
    /// with no rates, which the unpriced check deals with.
    fn upper_bound(&self, provider: &str, input_tokens: u64) -> u64 {
        let output_tokens = self.output_limit(provider);
        let priced = |usage: Usage| {
            self.pricing
                .cost_for(provider, &usage)
                .map_or(0, |cost| cost.total_microusd)
        };
        let plain = priced(Usage {
            input_tokens,
            output_tokens,
            ..Usage::default()
        });
        // Writing to a provider's cache can cost more than plain input,
        // and a read is priced at whatever rate it was given.
        let written = priced(Usage {
            cache_creation_tokens: input_tokens,
            output_tokens,
            ..Usage::default()
        });
        let read = priced(Usage {
            cache_read_tokens: input_tokens,
            output_tokens,
            ..Usage::default()
        });
        plain.max(written).max(read)
    }

    /// Decides whether a request may go out and sets its worst-case cost
    /// aside.
    ///
    /// Without a ledger, see [`Self::reserve_beside_others`]. With one, the
    /// request is refused unless what is spent, what is set aside for requests
    /// in flight, and this request's worst case all fit under every cap that
    /// applies. That is what keeps a cap from being crossed.
    ///
    /// Returns the hold to store when one was placed. The caller answers
    /// the request only once that hold is on disk.
    fn reserve(
        &mut self,
        request: &ReserveBudget,
        under: &Under,
        now_ms: i64,
    ) -> (BudgetDecision, Option<SpendHold>) {
        let decision = self.check_under(&request.provider, under);
        if decision != BudgetDecision::Allowed {
            return (decision, None);
        }
        let hold = self.most_of(request, now_ms);
        let Some(ledger) = &self.ledger else {
            return (self.reserve_beside_others(hold, under), None);
        };
        // What a part of the work may use is no ledger's: a request is held
        // against the others there, and not against its own size.
        let taken = self.allowances.room_taken(&hold, under, &[], &self.pricing);
        if let Some(taken) = taken {
            return (BudgetDecision::OthersOnTheirWay(taken), None);
        }
        let refused = self
            .budget
            .as_ref()
            .and_then(|budget| over_a_cap(budget, &self.spend(), Some(&ledger.book), &hold));
        match refused {
            Some(decision) => (decision, None),
            None => self.set_aside(hold, under),
        }
    }

    /// Places `hold` in the ledger, for a request that may go.
    ///
    /// Returns it when it has to be stored. Without caps nothing is set
    /// aside.
    fn set_aside(
        &mut self,
        mut hold: SpendHold,
        under: &Under,
    ) -> (BudgetDecision, Option<SpendHold>) {
        self.allowances.set_aside(&hold, under);
        let (Some(ledger), Some(budget)) = (self.ledger.as_mut(), &self.budget) else {
            return (BudgetDecision::Allowed, None);
        };
        // It keeps tokens only where a cap counts them. A request that is cut
        // short is charged what is set aside for it.
        if !budget.is_token_capped(&hold.provider) {
            hold.bound_tokens = 0;
        }
        match ledger.book.reserve(&hold) {
            Ok(true) => (BudgetDecision::Allowed, Some(hold)),
            // The key is already held or already posted: nothing to add.
            Ok(false) => (BudgetDecision::Allowed, None),
            Err(error) => {
                ledger.failure = Some(error.to_string());
                let refusal = BudgetDecision::LedgerUnavailable {
                    ledger: ledger.path.display().to_string(),
                    reason: error.to_string(),
                };
                (refusal, None)
            }
        }
    }

    /// Decides whether a request may go out beside those on their way, and
    /// notes it as one of them.
    ///
    /// Only for books without a ledger. What others could still use counts
    /// against this request, and its own size alone never refuses it: a cap
    /// smaller than one request's worst case would otherwise refuse every
    /// request. It is noted without a cap too, since one can be set while it
    /// is on its way.
    fn reserve_beside_others(&mut self, hold: SpendHold, under: &Under) -> BudgetDecision {
        let decision = self.decide_beside(&hold, under, &[]);
        if decision == BudgetDecision::Allowed {
            self.allowances.set_aside(&hold, under);
            self.on_their_way.insert(hold.key.clone(), hold);
        }
        decision
    }

    /// Decides about a request that is asked about once, and returns what is
    /// due.
    fn answer(
        &mut self,
        request: &ReserveBudget,
        under: &Under,
        asker: OutboundEnvelope,
        now_ms: i64,
    ) -> Due {
        let (decision, hold) = self.reserve(request, under, now_ms);
        let answer = self.answer_once_stored(asker, decision, hold);
        self.due_with(answer.into_iter().collect())
    }

    /// The same for a request that lets those that wait go first.
    fn answer_behind_the_queue(
        &mut self,
        request: &ReserveBudget,
        under: &Under,
        asker: OutboundEnvelope,
        now_ms: i64,
    ) -> Due {
        let hold = self.most_of(request, now_ms);
        let decision = self.decide_beside(&hold, under, &self.waiting);
        let answer = self.goes_if_allowed(hold, under, asker, decision);
        self.due_with(answer.into_iter().collect())
    }

    /// Puts a request at the end of the queue, and returns what is due. Its
    /// own answer is on its way when it need not wait.
    fn answer_in_turn(
        &mut self,
        request: &ReserveBudget,
        under: &Under,
        asker: OutboundEnvelope,
        now_ms: i64,
    ) -> Due {
        self.waiting.push(Waiting {
            request: request.clone(),
            under: under.clone(),
            hold: self.most_of(request, now_ms),
            asker,
        });
        self.due(None, now_ms)
    }

    /// Returns what is due after a change of the books: `write`, when there
    /// is one, and whatever that change leaves room for.
    ///
    /// `write` comes first, so that the file never holds more than the caps
    /// allow: what made the room, and then what takes it.
    fn due(&mut self, write: Option<JournalWrite>, now_ms: i64) -> Due {
        if let Some(ledger) = &mut self.ledger {
            ledger.outbox.extend(write);
        }
        let answers = self.let_in(now_ms);
        self.due_with(answers)
    }

    /// `answers`, and what the journal is to write next.
    fn due_with(&mut self, answers: Vec<Answer>) -> Due {
        self.allowances.publish(&self.pricing);
        let ledger = self.ledger.as_mut();
        let batch = ledger.and_then(|ledger| ledger.dispatch(None));
        Due { batch, answers }
    }

    /// Sets aside what a request can cost if `decision` lets it go, and
    /// returns its answer unless that has to wait for the journal.
    fn goes_if_allowed(
        &mut self,
        hold: SpendHold,
        under: &Under,
        asker: OutboundEnvelope,
        decision: BudgetDecision,
    ) -> Option<Answer> {
        if decision != BudgetDecision::Allowed {
            return Some((asker, decision));
        }
        if self.ledger.is_none() {
            self.allowances.set_aside(&hold, under);
            self.on_their_way.insert(hold.key.clone(), hold);
            return Some((asker, decision));
        }
        let (decision, hold) = self.set_aside(hold, under);
        self.answer_once_stored(asker, decision, hold)
    }

    /// The answer to a request, or `None` when its `hold` has to be stored
    /// first. The hold is then queued for the journal, and the asker kept
    /// until it is on disk.
    fn answer_once_stored(
        &mut self,
        asker: OutboundEnvelope,
        decision: BudgetDecision,
        hold: Option<SpendHold>,
    ) -> Option<Answer> {
        let (Some(ledger), Some(hold)) = (self.ledger.as_mut(), hold) else {
            return Some((asker, decision));
        };
        ledger.waiting.insert(hold.key.clone(), asker);
        ledger.outbox.push_back(JournalWrite::Hold(hold));
        None
    }

    /// Decides again about the requests that wait, now that there may be room
    /// for some, and returns the answers that are due.
    ///
    /// One that still has to wait is counted as if it were on its way for
    /// those behind it, so that a large one is not passed by small ones for
    /// ever. The first in the queue always has its answer once nothing is on
    /// its way.
    fn let_in(&mut self, now_ms: i64) -> Vec<Answer> {
        let (mut answers, mut ahead) = (Vec::new(), Vec::new());
        for mut one in std::mem::take(&mut self.waiting) {
            // Prices and caps can have changed while it waited.
            one.hold = self.most_of(&one.request, now_ms);
            match self.decide_beside(&one.hold, &one.under, &ahead) {
                BudgetDecision::OthersOnTheirWay(_) => ahead.push(one),
                decision => {
                    let answer = self.goes_if_allowed(one.hold, &one.under, one.asker, decision);
                    answers.extend(answer);
                }
            }
        }
        self.waiting = ahead;
        let failed = self.ledger.as_ref().is_some_and(|it| it.failure.is_some());
        if failed && !self.waiting.is_empty() {
            // It failed on one of them, and the check now refuses the rest.
            answers.extend(self.let_in(now_ms));
        }
        answers
    }

    /// Forgets a request that is over, or that nobody wants any more.
    fn over(&mut self, key: &str) {
        self.on_their_way.remove(key);
        self.allowances.over(key);
        self.waiting.retain(|one| one.hold.key != key);
    }

    /// Whether the request that `hold` is for may go out beside those on
    /// their way and those `ahead` of it in the queue.
    ///
    /// With a ledger it is also refused when it does not fit on its own. What
    /// is spent only grows, so waiting would not help it.
    fn decide_beside(&self, hold: &SpendHold, under: &Under, ahead: &[Waiting]) -> BudgetDecision {
        let decision = self.check_under(&hold.provider, under);
        if decision != BudgetDecision::Allowed {
            return decision;
        }
        let of_parts: Vec<_> = ahead.iter().map(|one| (&one.hold, &one.under)).collect();
        let taken = self
            .allowances
            .room_taken(hold, under, &of_parts, &self.pricing);
        if let Some(taken) = taken {
            return BudgetDecision::OthersOnTheirWay(taken);
        }
        let Some(budget) = &self.budget else {
            return decision;
        };
        let spend = self.spend();
        let mut others: Vec<&SpendHold> = self.on_their_way.values().collect();
        if let Some(ledger) = &self.ledger {
            if let Some(refusal) = over_a_cap(budget, &spend, None, hold) {
                return refusal;
            }
            others.extend(ledger.book.holds());
        }
        others.extend(ahead.iter().map(|one| &one.hold));
        room_taken(budget, &spend, others, hold)
            .map_or(BudgetDecision::Allowed, BudgetDecision::OthersOnTheirWay)
    }

    /// The most that `request` can cost and use.
    fn most_of(&self, request: &ReserveBudget, now_ms: i64) -> SpendHold {
        let output_tokens = self.output_limit(&request.provider);
        SpendHold {
            key: request.key.clone(),
            provider: request.provider.clone(),
            model: request.model.clone(),
            bound_microusd: self.upper_bound(&request.provider, request.input_tokens),
            bound_tokens: request.input_tokens.saturating_add(output_tokens),
            placed_at_ms: now_ms,
        }
    }

    /// Renders the current tallies, pricing each entry as it goes.
    fn snapshot(&self) -> UsageSnapshot {
        let mut providers = BTreeMap::new();
        // A grand total is only honest when every provider that spent
        // anything can be priced.
        let mut everything_priced = true;
        let mut grand_cost = CostBreakdown::default();

        for (name, tally) in &self.by_provider {
            let cost = self.pricing.cost_for(name, &tally.usage);
            match cost {
                Some(cost) => grand_cost += cost,
                None => everything_priced = false,
            }

            let models = tally
                .by_model
                .iter()
                .map(|(model, model_tally)| {
                    (
                        model.clone(),
                        ModelUsage {
                            usage: model_tally.usage,
                            requests: model_tally.requests,
                            cost: self.pricing.cost_for(name, &model_tally.usage),
                        },
                    )
                })
                .collect();

            providers.insert(
                name.clone(),
                ProviderUsage {
                    usage: tally.usage,
                    requests: tally.requests,
                    estimated_requests: tally.estimated_requests,
                    cost,
                    models,
                },
            );
        }

        let counted = self.counted();
        UsageSnapshot {
            totals: self.totals,
            requests: self.requests,
            cost: everything_priced.then_some(grand_cost),
            providers,
            budget: self
                .budget
                .as_ref()
                .map(|budget| budget::status(budget, &self.spend())),
            estimated_requests: self.estimated_requests,
            carried: self.carried.clone(),
            counted_microusd: counted.total_microusd(),
            unpriced: counted.unpriced().to_vec(),
        }
    }
}

/// The first cap that a request does not fit under with its worst case,
/// `hold`, beside what is spent and what `book` holds for others. Without a
/// `book`, the request is looked at as if it were alone.
fn over_a_cap(
    budget: &BudgetConfig,
    spend: &Spend,
    book: Option<&SpendLedger>,
    hold: &SpendHold,
) -> Option<BudgetDecision> {
    let held = |by: &dyn Fn(&SpendLedger) -> u64| book.map_or(0, by);
    let bound = hold.bound_microusd;
    let dollars = budget
        .dollar_caps_on(&hold.provider)
        .map(|(name, limit)| {
            let exposure = spend
                .microusd_against(budget, name)
                .saturating_add(held(&|book| book.held_microusd_against(budget, name)));
            (BudgetScope::Provider(name.to_string()), limit, exposure)
        })
        .chain(budget.total_microusd().map(|limit| {
            let exposure = spend
                .total_microusd()
                .saturating_add(held(&SpendLedger::held_microusd));
            (BudgetScope::Total, limit, exposure)
        }))
        .find(|(_, limit, exposure)| exposure.saturating_add(bound) > *limit);
    if let Some((scope, limit_microusd, committed_microusd)) = dollars {
        return Some(BudgetDecision::WouldExceed {
            scope,
            limit_microusd,
            committed_microusd,
            request_microusd: bound,
        });
    }

    // The same for a token cap: what is counted, what is set aside for
    // requests in flight, and the most this request can use.
    let request_tokens = hold.bound_tokens;
    for (name, limit_tokens) in budget.token_caps_on(&hold.provider) {
        let committed_tokens = spend
            .tokens_against(budget, name)
            .saturating_add(held(&|book| book.held_tokens_against(budget, name)));
        if committed_tokens.saturating_add(request_tokens) > limit_tokens {
            return Some(BudgetDecision::TokensWouldExceed {
                provider: name.to_string(),
                limit_tokens,
                committed_tokens,
                request_tokens,
            });
        }
    }

    // And for a cap the provider shares, over all who share it.
    for (name, cap) in budget.shared_token_caps() {
        if !budget.shares(cap, &hold.provider) {
            continue;
        }
        let committed_tokens = spend
            .tokens_under(budget, cap)
            .saturating_add(held(&|book| book.held_tokens_under(budget, cap)));
        if committed_tokens.saturating_add(request_tokens) > cap.limit_tokens() {
            return Some(BudgetDecision::SharedTokensWouldExceed {
                cap: name.to_string(),
                limit_tokens: cap.limit_tokens(),
                committed_tokens,
                request_tokens,
            });
        }
    }
    None
}

/// Stops the accountant and then the journal behind it, in that order.
///
/// Stopping the two side by side loses spending: the accountant handles what
/// is left in its mailbox as it stops, and each settlement in there becomes a
/// write the journal must still be running to take. So the broker is flushed
/// first, which puts every usage report and settlement already broadcast into
/// the accountant's mailbox; then the accountant stops, handling them and
/// sending its last batch; and only then the journal stops, writing what it
/// was sent.
///
/// A request still in flight at this point settles after the accountant has
/// gone. Its hold stays in the file and is counted in full when the file is
/// next opened.
pub(crate) async fn stop_in_order(
    broker: &ActorHandle,
    accountant: &ActorHandle,
    journal: &ActorHandle,
) {
    // A broker that cannot answer is already gone, and has nothing to flush.
    let _ = broker.ask(FlushBroadcasts).await;
    for (name, actor) in [("cost accountant", accountant), ("spend journal", journal)] {
        if let Err(error) = actor.stop().await {
            tracing::warn!(%error, "the {name} did not stop cleanly");
        }
    }
}

/// Stops the relay to another runtime's books, once it has passed on every
/// report and settlement that was broadcast before.
///
/// The providers stop first: a request that is cut short is settled as its
/// provider stops, and the books hear of it only through the relay.
pub(crate) async fn stop_relay(broker: &ActorHandle, relay: &ActorHandle) {
    // A broker that cannot answer is already gone, and has nothing to flush.
    let _ = broker.ask(FlushBroadcasts).await;
    if let Err(error) = relay.stop().await {
        tracing::warn!(%error, "the relay to the shared books did not stop cleanly");
    }
}

/// Sends each answer to whoever waits for it.
async fn tell_all(answers: Vec<Answer>) {
    for (asker, decision) in answers {
        asker.send(decision).await;
    }
}

/// Sends a batch to the journal, and then the answers that are due.
async fn write_and_tell(batch: Option<(OutboundEnvelope, WriteBatch)>, answers: Vec<Answer>) {
    if let Some((journal, batch)) = batch {
        journal.send(batch).await;
    }
    tell_all(answers).await;
}

/// Sends a batch to the journal, tells everybody about caps that were
/// crossed, and answers those that now have room.
fn says_what_came_of_it(
    actor: &ManagedActor<Started, CostAccountant>,
    batch: Option<(OutboundEnvelope, WriteBatch)>,
    events: Vec<BudgetEvent>,
    answers: Vec<Answer>,
) -> Pin<Box<dyn Future<Output = ()> + Send + Sync>> {
    if events.is_empty() && batch.is_none() && answers.is_empty() {
        return Box::pin(Reply::ready());
    }
    let broker = actor.broker().clone();
    Box::pin(Reply::pending(async move {
        if let Some((journal, batch)) = batch {
            journal.send(batch).await;
        }
        for event in events {
            tracing::warn!(target: BUDGET_EVENTS, %event, "budget event");
            broker.broadcast(event).await;
        }
        tell_all(answers).await;
    }))
}

fn configure_handlers(builder: &mut ManagedActor<Idle, CostAccountant>) {
    // Folding a report is bookkeeping: no IO, nothing to await. The one
    // asynchronous thing it can produce is a broadcast, which is a *send* —
    // asking anything from `mutate_on` would deadlock the message loop.
    builder.mutate_on::<UsageReport>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let (events, record) = actor.model.record_and_detect(envelope.message(), now_ms);
        let due = actor.model.due(record.map(JournalWrite::Append), now_ms);
        let (batch, answers) = due.addressed(|journal| envelope.new_envelope(journal));
        says_what_came_of_it(actor, batch, events, answers)
    });

    // The same from a runtime that works for a part of the work, which the
    // request counts for as well.
    builder.mutate_on::<ReportUnder>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let ReportUnder { report, allowances } = envelope.message();
        actor.model.allowances.count(report, allowances);
        let (events, record) = actor.model.record_and_detect(report, now_ms);
        let due = actor.model.due(record.map(JournalWrite::Append), now_ms);
        let (batch, answers) = due.addressed(|journal| envelope.new_envelope(journal));
        says_what_came_of_it(actor, batch, events, answers)
    });

    // The provider has said how a request ended. Its hold is settled here,
    // which is also where the caps are checked for having been crossed.
    builder.mutate_on::<RoundSettled>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let (events, write) = actor.model.settle(envelope.message(), now_ms);
        let due = actor.model.due(write, now_ms);
        let (batch, answers) = due.addressed(|journal| envelope.new_envelope(journal));
        says_what_came_of_it(actor, batch, events, answers)
    });

    // Pre-flight enforcement that also sets the request's worst case aside.
    // A mutation, so two requests cannot both be allowed against the same
    // headroom. With a hold to store, the answer is not sent from here: it
    // waits in the model until the journal says the hold is on disk.
    builder.mutate_on::<ReserveBudget>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let asker = envelope.reply_envelope();
        let under = Under::default();
        let due = actor
            .model
            .answer(envelope.message(), &under, asker, now_ms);
        let (batch, answers) = due.addressed(|journal| envelope.new_envelope(journal));
        Reply::pending(write_and_tell(batch, answers))
    });
    builder.mutate_on::<ReserveUnder>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let asker = envelope.reply_envelope();
        let ReserveUnder(request, under) = envelope.message();
        let due = actor.model.answer(request, under, asker, now_ms);
        let (batch, answers) = due.addressed(|journal| envelope.new_envelope(journal));
        Reply::pending(write_and_tell(batch, answers))
    });

    // The same for a request that waits next, should there be no room for it.
    builder.mutate_on::<ReserveIfRoom>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let asker = envelope.reply_envelope();
        let ReserveIfRoom(request, under) = envelope.message();
        let due = actor
            .model
            .answer_behind_the_queue(request, under, asker, now_ms);
        let (batch, answers) = due.addressed(|journal| envelope.new_envelope(journal));
        Reply::pending(write_and_tell(batch, answers))
    });

    // The same for a request that can wait. It is answered when there is
    // room for it, which may be now.
    builder.mutate_on::<ReserveInTurn>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let asker = envelope.reply_envelope();
        let ReserveInTurn(request, under) = envelope.message();
        let due = actor.model.answer_in_turn(request, under, asker, now_ms);
        let (batch, answers) = due.addressed(|journal| envelope.new_envelope(journal));
        Reply::pending(write_and_tell(batch, answers))
    });

    // The journal has finished a batch. Requests whose hold is on disk may
    // go; a request whose hold could not be written is refused, and from
    // then on the file is behind what was really spent, so the accountant
    // stops allowing requests, those that wait for room among them. Whatever
    // was decided in the meantime goes out as the next batch.
    builder.mutate_on::<BatchWritten>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let written = envelope.message();
        let Some(ledger) = actor.model.ledger.as_mut() else {
            return Reply::ready();
        };
        ledger.awaiting_journal = false;

        let mut answers = Vec::new();
        for (key, reason) in &written.failed {
            let reason = ledger
                .failure
                .get_or_insert_with(|| format!("record '{key}' was not written: {reason}"))
                .clone();
            if let Some(waiting) = ledger.waiting.remove(key) {
                let refusal = BudgetDecision::LedgerUnavailable {
                    ledger: ledger.path.display().to_string(),
                    reason,
                };
                answers.push((waiting, refusal));
            }
        }
        for key in &written.holds_stored {
            if let Some(waiting) = ledger.waiting.remove(key) {
                answers.push((waiting, BudgetDecision::Allowed));
            }
        }

        let due = actor.model.due(None, now_ms);
        let (batch, more) = due.addressed(|journal| envelope.new_envelope(journal));
        answers.extend(more);
        // The journal goes back to work before the callers are answered.
        Reply::pending(write_and_tell(batch, answers))
    });

    // The caller left before the request reached a provider, so nothing was
    // sent and nothing will report back. A caller that left while its hold
    // was still being written gets no answer either.
    builder.mutate_on::<ReleaseBudget>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let key = envelope.message().key.clone();
        actor.model.over(&key);
        let released = actor.model.ledger.as_mut().and_then(|ledger| {
            ledger.waiting.remove(&key);
            ledger.reported.remove(&key);
            ledger.book.release(&key, now_ms)
        });
        let due = actor
            .model
            .due(released.map(|_| JournalWrite::Drop(key)), now_ms);
        let (batch, answers) = due.addressed(|journal| envelope.new_envelope(journal));
        Reply::pending(write_and_tell(batch, answers))
    });

    #[cfg(test)]
    builder.mutate_on::<AskQueued>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let waiting = actor.model.waiting.iter();
        let keys = waiting.map(|one| one.hold.key.clone()).collect();
        Reply::pending(async move { reply.send(Queued(keys)).await })
    });

    // Nobody waits for the answer any more. A ledger goes by what the
    // provider says instead, which may still be charged for it.
    builder.mutate_on::<RequestOver>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        actor.model.over(&envelope.message().key);
        let due = actor.model.due(None, now_ms);
        let (batch, answers) = due.addressed(|journal| envelope.new_envelope(journal));
        Reply::pending(write_and_tell(batch, answers))
    });

    // A graceful stop sends the journal whatever is still queued. This is
    // `after_stop`, not `before_stop`: the mailbox is drained between the
    // two, and a settlement handled in that drain queues a write of its own
    // behind a batch whose answer can no longer arrive. Whoever stops the
    // runtime stops the journal after this actor (see [`stop_in_order`]), so
    // the journal is still there to take the batch.
    builder.after_stop(|actor| {
        let last = actor.model.ledger.as_ref().and_then(|ledger| {
            let writes = ledger.last_writes();
            (!writes.is_empty()).then(|| (ledger.journal.clone(), WriteBatch { writes }))
        });
        Reply::pending(async move {
            if let Some((journal, batch)) = last {
                journal.send(batch).await;
            }
        })
    });

    // Reads answer through the reply envelope from `act_on`, so several
    // snapshots can be served at once and none of them blocks the fold.
    builder.act_on::<GetUsage>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let snapshot = actor.model.snapshot();
        Reply::pending(async move {
            reply.send(snapshot).await;
        })
    });

    // The configuration keeper holds another configuration. When a price in
    // it or its `[budget]` section is another one, they are replaced: a
    // mutation, so every check after it is against the new caps. What is
    // spent and what is set aside for requests in flight stay as they
    // are, so a cap now below what is spent refuses the next request in
    // the usual words. The ledger's file is the one opened at the start.
    // A request that waits may have room under the new caps.
    builder.mutate_on::<ConfigHeld>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        actor.model.follow(envelope.message());
        let due = actor.model.due(None, now_ms);
        let (batch, answers) = due.addressed(|journal| envelope.new_envelope(journal));
        Reply::pending(write_and_tell(batch, answers))
    });

    // A mutation, and answered: whoever adds the model lets nobody use it
    // before it is counted.
    builder.mutate_on::<CountModel>(|actor, envelope| {
        let new = envelope.message().clone();
        let reply = envelope.reply_envelope();
        let refused = actor.model.take(&new).err();
        // The file remembers whose the model is, so that what it spent
        // counts under its provider's cap once it is gone.
        let journal = (actor.model.ledger.as_ref())
            .filter(|_| refused.is_none())
            .map(|ledger| ledger.journal.clone());
        Reply::pending(async move {
            if let Some(journal) = journal {
                let remember = RememberService(new.name.clone(), new.entry.clone());
                journal.send(remember).await;
            }
            reply
                .send(ModelCounted {
                    name: new.name,
                    refused,
                })
                .await;
        })
    });

    // Pre-flight enforcement. Also a read, so a check never queues behind
    // another check — only behind the folds already ahead of it, which is
    // exactly the ordering that makes the answer current.
    builder.act_on::<CheckBudget>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let decision = actor.model.check(&envelope.message().provider);
        Reply::pending(async move {
            reply.send(decision).await;
        })
    });
    builder.act_on::<CheckUnder>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let CheckUnder(check, under) = envelope.message();
        let decision = actor.model.check_under(&check.provider, under);
        Reply::pending(async move { reply.send(decision).await })
    });

    // Parts of the work that have limits of their own.
    builder.mutate_on::<OpenAllowance>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let model = &mut actor.model;
        let opened = model.allowances.open(envelope.message(), &model.pricing);
        Reply::pending(async move { tell::the_asker(&reply, opened).await })
    });
    // A request that waits may have room now.
    builder.mutate_on::<ChangeAllowance>(|actor, envelope| {
        let now_ms = chrono::Utc::now().timestamp_millis();
        actor.model.allowances.change(envelope.message());
        let due = actor.model.due(None, now_ms);
        let (batch, answers) = due.addressed(|journal| envelope.new_envelope(journal));
        Reply::pending(write_and_tell(batch, answers))
    });
    builder.mutate_on::<CloseAllowance>(|actor, envelope| {
        let reply = envelope.reply_envelope();
        let used = actor.model.allowances.close(&envelope.message().id);
        Reply::pending(async move { tell::the_asker(&reply, AllowanceEnded { used }).await })
    });
}

// =============================================================================
// Budget-event callback subscriber
// =============================================================================

/// A caller-supplied [`BudgetEvent`] handler.
///
/// Wrapped because `#[acton_actor]` derives `Debug` on the model that holds
/// it, and a boxed closure has none of its own.
#[derive(Clone, Default)]
pub(crate) struct BudgetCallback(pub(crate) Option<Arc<dyn Fn(BudgetEvent) + Send + Sync>>);

impl std::fmt::Debug for BudgetCallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("BudgetCallback")
            .field(&self.0.is_some())
            .finish()
    }
}

/// Runs a caller's callback for every [`BudgetEvent`] on the broker.
///
/// A whole actor for one closure buys the caller something they cannot get
/// otherwise: broker events are delivered to actors, and the callback has to
/// live somewhere that a subscription can reach.
#[acton_actor]
pub(crate) struct BudgetEventListener {
    callback: BudgetCallback,
}

impl BudgetEventListener {
    /// Spawns the listener, subscribed to [`BudgetEvent`] **on the builder**.
    ///
    /// The broker only forwards events published after registration.
    pub(crate) async fn spawn(
        runtime: &mut ActorRuntime,
        callback: Arc<dyn Fn(BudgetEvent) + Send + Sync>,
    ) -> ActorHandle {
        let mut builder =
            runtime.new_actor_with_name::<BudgetEventListener>("budget_listener".to_string());

        builder.model.callback = BudgetCallback(Some(callback));

        // `act_on`, not `mutate_on`: the callback reads the event and touches
        // no state, so several events can run through it concurrently. It is
        // caller code on the actor's thread, so it must be cheap and must not
        // block.
        builder.act_on::<BudgetEvent>(|actor, envelope| {
            if let Some(ref callback) = actor.model.callback.0 {
                callback(envelope.message().clone());
            }
            Reply::ready()
        });

        builder.handle().subscribe::<BudgetEvent>().await;

        builder.start().await
    }
}

/// Passes a runtime's spend on to another runtime's accountant.
///
/// A runtime launched with
/// [`ActonAIBuilder::spend_on`](crate::facade::ActonAIBuilder::spend_on)
/// keeps no books of its own. Its requests are announced on its own
/// broker, which the other runtime's accountant does not hear, so this
/// actor listens there and sends each announcement on. One accountant then
/// counts every request of both runtimes against one budget.
///
/// It sends them on in the order it hears them, one after another, so that
/// [`PassedOn`] can say when a request's end has reached the books.
#[acton_actor]
pub(crate) struct SpendRelay {
    to: Option<ActorHandle>,
    /// What this runtime works for.
    allowances: Arc<[AllowanceId]>,
}

/// Asks the relay to answer once everything it has heard so far has been sent
/// on to the accountant.
///
/// Asked before a request is reserved. The turn that sends it may just have
/// seen its last one end, and that end has to be on the books first, or the
/// request would be held against its own turn.
#[acton_message]
struct PassedOn;

impl Request for PassedOn {
    type Response = AllPassedOn;
}

/// Answers a [`PassedOn`].
#[acton_message]
struct AllPassedOn;

/// Where a runtime's requests are reserved: the accountant, and the relay in
/// between when it is another runtime's.
#[derive(Debug, Clone)]
pub(crate) struct Books {
    pub(crate) accountant: ActorHandle,
    pub(crate) relay: Option<ActorHandle>,
    /// What this runtime works for.
    pub(crate) allowances: Arc<[AllowanceId]>,
    pub(crate) roster: RosterView,
}

impl Books {
    /// What a request to `provider` counts under.
    pub(crate) fn under(&self, provider: &str) -> Under {
        let running = self.roster.get(provider);
        Under {
            allowances: Arc::clone(&self.allowances),
            is_here: running.is_some_and(|it| it.facts.location == ProviderLocation::ThisMachine),
        }
    }

    /// Waits until every request of this runtime that ended is on the books,
    /// or fails when the runtime has stopped.
    pub(crate) async fn up_to_date(&self) -> Result<(), AskError> {
        if let Some(relay) = &self.relay {
            relay.ask(PassedOn).await?;
        }
        Ok(())
    }

    /// Says in a moment that nobody waits for the request `key` any longer.
    ///
    /// What it used goes on the books first when its provider has reported
    /// it, so that its room never looks free in between. A runtime that has
    /// stopped has nothing more to report, and is not waited for.
    pub(crate) fn soon_over(&self, key: String) {
        let books = self.clone();
        // Not awaited: the task runs whether or not its handle is kept.
        drop(runtime::spawn(async move {
            let _ = books.up_to_date().await;
            tell::while_running(&books.accountant, RequestOver { key }).await;
        }));
    }
}

impl SpendRelay {
    /// Starts the relay in `runtime`, sending on to `accountant`, for a
    /// runtime that works under `allowances`.
    pub(crate) async fn spawn(
        runtime: &mut ActorRuntime,
        accountant: ActorHandle,
        allowances: Arc<[AllowanceId]>,
    ) -> ActorHandle {
        let mut builder = runtime.new_actor_with_name::<Self>("spend_relay".to_string());
        builder.model.to = Some(accountant);
        builder.model.allowances = allowances;

        builder.mutate_on::<UsageReport>(|actor, envelope| {
            let (to, report) = (actor.model.to.clone(), envelope.message().clone());
            let allowances = Arc::clone(&actor.model.allowances);
            Reply::pending(async move {
                match to {
                    Some(to) if allowances.is_empty() => to.send(report).await,
                    Some(to) => to.send(ReportUnder { report, allowances }).await,
                    None => {}
                }
            })
        });
        builder.mutate_on::<RoundSettled>(|actor, envelope| {
            let (to, settled) = (actor.model.to.clone(), envelope.message().clone());
            Reply::pending(async move {
                if let Some(to) = to {
                    to.send(settled).await;
                }
            })
        });

        // A mutation as well, so it is answered after what came before it.
        builder.mutate_on::<PassedOn>(|_, envelope| {
            let reply = envelope.reply_envelope();
            Reply::pending(async move { reply.send(AllPassedOn).await })
        });

        builder.handle().subscribe::<UsageReport>().await;
        builder.handle().subscribe::<RoundSettled>().await;

        builder.start().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accounting::allowances::AllowanceOpened;
    use crate::accounting::budget::CapOn;
    use crate::accounting::pricing::ModelPricing;
    use crate::accounting::Allowance;
    use crate::types::{AgentId, CorrelationId};

    fn report(provider: &str, model: &str, input: u64, output: u64) -> UsageReport {
        UsageReport {
            provider: provider.to_string(),
            model: model.to_string(),
            correlation_id: CorrelationId::new(),
            agent_id: AgentId::new(),
            usage: Usage {
                input_tokens: input,
                output_tokens: output,
                ..Usage::default()
            },
            estimated: false,
        }
    }

    /// The fold is a pure method, so it can be exercised without a runtime.
    fn tallied(reports: &[UsageReport], pricing: PricingTable) -> UsageSnapshot {
        let mut accountant = CostAccountant {
            pricing,
            ..CostAccountant::default()
        };
        for report in reports {
            accountant.record(report);
        }
        accountant.snapshot()
    }

    /// A table pricing `claude` at $3/$15 per MTok, so 1 MTok of input is
    /// exactly $3.00 and the arithmetic in these tests stays legible.
    fn claude_pricing() -> PricingTable {
        let mut pricing = PricingTable::new();
        pricing.insert("claude", ModelPricing::from_dollars_per_mtok(3.0, 15.0));
        pricing
    }

    /// An accountant wired with pricing and caps, without a runtime.
    fn budgeted(pricing: PricingTable, budget: crate::accounting::Budget) -> CostAccountant {
        CostAccountant {
            pricing,
            budget: Some(budget.to_config().expect("a valid budget")),
            ..CostAccountant::default()
        }
    }

    #[test]
    fn an_untouched_accountant_reports_nothing_spent() {
        let snapshot = tallied(&[], PricingTable::new());

        assert_eq!(snapshot.requests, 0);
        assert_eq!(snapshot.totals, Usage::default());
        assert!(snapshot.providers.is_empty());
    }

    #[test]
    fn reports_accumulate_into_the_grand_total() {
        let snapshot = tallied(
            &[
                report("claude", "sonnet", 100, 10),
                report("claude", "sonnet", 200, 20),
            ],
            PricingTable::new(),
        );

        assert_eq!(snapshot.requests, 2);
        assert_eq!(snapshot.totals.input_tokens, 300);
        assert_eq!(snapshot.totals.output_tokens, 30);
    }

    #[test]
    fn tallies_are_kept_separately_per_provider() {
        let snapshot = tallied(
            &[
                report("claude", "sonnet", 100, 10),
                report("local", "qwen", 5, 1),
            ],
            PricingTable::new(),
        );

        assert_eq!(snapshot.provider("claude").unwrap().usage.input_tokens, 100);
        assert_eq!(snapshot.provider("local").unwrap().usage.input_tokens, 5);
        assert_eq!(snapshot.provider("claude").unwrap().requests, 1);
        assert_eq!(snapshot.totals.input_tokens, 105);
    }

    #[test]
    fn tallies_are_kept_separately_per_model_within_a_provider() {
        let snapshot = tallied(
            &[
                report("gateway", "sonnet", 100, 10),
                report("gateway", "haiku", 7, 2),
            ],
            PricingTable::new(),
        );

        let provider = snapshot.provider("gateway").unwrap();
        assert_eq!(provider.requests, 2);
        assert_eq!(provider.model("sonnet").unwrap().usage.input_tokens, 100);
        assert_eq!(provider.model("haiku").unwrap().usage.input_tokens, 7);
    }

    #[test]
    fn a_request_reporting_no_usage_still_counts_as_a_request() {
        // A provider that reports nothing has still spent money; dropping the
        // request would understate how many calls were made.
        let snapshot = tallied(&[report("local", "qwen", 0, 0)], PricingTable::new());

        assert_eq!(snapshot.requests, 1);
        assert_eq!(snapshot.provider("local").unwrap().requests, 1);
        assert!(snapshot.totals.is_empty());
    }

    #[test]
    fn costs_are_priced_per_provider() {
        let mut pricing = PricingTable::new();
        pricing.insert("claude", ModelPricing::from_dollars_per_mtok(3.0, 15.0));

        let snapshot = tallied(&[report("claude", "sonnet", 1_000_000, 1_000_000)], pricing);

        let cost = snapshot.provider("claude").unwrap().cost.unwrap();
        assert_eq!(cost.total_microusd, 18_000_000);
        assert_eq!(snapshot.cost.unwrap().total_microusd, 18_000_000);
    }

    #[test]
    fn an_unpriced_provider_tallies_tokens_but_reports_no_cost() {
        let snapshot = tallied(&[report("local", "qwen", 500, 100)], PricingTable::new());

        let provider = snapshot.provider("local").unwrap();
        assert_eq!(provider.usage.input_tokens, 500);
        assert!(
            provider.cost.is_none(),
            "an unpriced provider must not fabricate a $0.00 cost"
        );
    }

    #[test]
    fn a_partially_priced_run_withholds_the_grand_total() {
        // Summing only the priced provider would present part of the bill as
        // the whole of it.
        let mut pricing = PricingTable::new();
        pricing.insert("claude", ModelPricing::from_dollars_per_mtok(3.0, 15.0));

        let snapshot = tallied(
            &[
                report("claude", "sonnet", 1_000_000, 0),
                report("local", "qwen", 1_000_000, 0),
            ],
            pricing,
        );

        assert!(snapshot.provider("claude").unwrap().cost.is_some());
        assert!(snapshot.provider("local").unwrap().cost.is_none());
        assert!(
            snapshot.cost.is_none(),
            "a grand total that silently omits a provider is worse than none"
        );
    }

    #[test]
    fn per_model_costs_use_the_owning_providers_rates() {
        let mut pricing = PricingTable::new();
        pricing.insert("gateway", ModelPricing::from_dollars_per_mtok(3.0, 15.0));

        let snapshot = tallied(
            &[
                report("gateway", "sonnet", 1_000_000, 0),
                report("gateway", "haiku", 2_000_000, 0),
            ],
            pricing,
        );

        let provider = snapshot.provider("gateway").unwrap();
        assert_eq!(
            provider
                .model("sonnet")
                .unwrap()
                .cost
                .unwrap()
                .total_microusd,
            3_000_000
        );
        assert_eq!(
            provider
                .model("haiku")
                .unwrap()
                .cost
                .unwrap()
                .total_microusd,
            6_000_000
        );
    }

    // -------------------------------------------------------------------
    // Budget enforcement
    // -------------------------------------------------------------------

    #[test]
    fn an_unbudgeted_accountant_allows_everything_and_reports_no_status() {
        let mut accountant = CostAccountant {
            pricing: claude_pricing(),
            ..CostAccountant::default()
        };
        // A billion tokens is still allowed when nothing capped it.
        accountant.record(&report("claude", "sonnet", 1_000_000_000, 0));

        assert_eq!(accountant.check("claude"), BudgetDecision::Allowed);
        assert!(
            accountant.snapshot().budget.is_none(),
            "no budget must read as absent, not as a budget with room left"
        );
    }

    /// The figure is that of every model the cap counts. When one of them
    /// was only estimated, or has no price, it is said on all of them.
    #[test]
    fn a_providers_figure_is_marked_by_any_model_its_cap_counts() {
        let caps = crate::accounting::Budget::for_provider("claude", 5.00);
        let mut accountant = budgeted(claude_pricing(), caps);
        accountant.record(&report("claude", "sonnet", 100_000, 0));
        accountant.record(&report("other", "gemma", 100_000, 0));
        let mut snapshot = accountant.snapshot();
        let budget = snapshot.budget.as_mut().expect("capped");
        for model in ["claude/opus", "claude/haiku"] {
            let service = "claude".to_string();
            budget.services.insert(model.to_string(), service);
        }
        snapshot.unpriced.clear();
        let marks = |snapshot: &UsageSnapshot, name| {
            let spend = snapshot.spend_on(name).expect("capped");
            assert!(spend.one_provider);
            (spend.estimated, spend.unpriced)
        };
        assert_eq!(marks(&snapshot, "claude/haiku"), (false, false));

        // Another provider's requests are not in the figure.
        let others = snapshot.providers.get_mut("other").expect("it answered");
        others.estimated_requests = 1;
        snapshot.unpriced.push("other".to_string());
        assert_eq!(marks(&snapshot, "claude/haiku"), (false, false));

        let mut opus = snapshot.providers["claude"].clone();
        opus.estimated_requests = 1;
        snapshot.providers.insert("claude/opus".to_string(), opus);
        snapshot.unpriced.push("claude/opus".to_string());
        for name in ["claude", "claude/opus", "claude/haiku"] {
            assert_eq!(marks(&snapshot, name), (true, true), "{name}");
        }
    }

    #[test]
    fn spending_past_the_cap_denies_the_next_request() {
        let mut accountant = budgeted(claude_pricing(), crate::accounting::Budget::usd(2.00));

        // 1 MTok of input at $3/MTok is $3.00, past a $2.00 cap.
        accountant.record(&report("claude", "sonnet", 1_000_000, 0));

        assert_eq!(
            accountant.check("claude"),
            BudgetDecision::Denied {
                scope: crate::accounting::BudgetScope::Total,
                limit_microusd: 2_000_000,
                spent_microusd: 3_000_000,
            }
        );
    }

    // ---- A count carried from an earlier runtime ----

    fn carried(provider: &str, input: u64) -> SpendCarried {
        SpendCarried::new().with_provider(
            provider,
            Usage {
                input_tokens: input,
                ..Usage::default()
            },
        )
    }

    #[test]
    fn a_carried_count_fills_a_dollar_cap_before_this_runtime_spends_anything() {
        let mut accountant = budgeted(claude_pricing(), crate::accounting::Budget::usd(2.00));
        // 1 MTok of input at $3/MTok: $3.00 spent by the runtime before.
        accountant.carried = carried("claude", 1_000_000);

        assert_eq!(
            accountant.check("claude"),
            BudgetDecision::Denied {
                scope: crate::accounting::BudgetScope::Total,
                limit_microusd: 2_000_000,
                spent_microusd: 3_000_000,
            }
        );
    }

    #[test]
    fn a_carried_count_and_this_runtimes_own_add_up_against_a_cap() {
        let mut accountant = budgeted(claude_pricing(), crate::accounting::Budget::usd(2.00));
        accountant.carried = carried("claude", 400_000);
        assert_eq!(accountant.check("claude"), BudgetDecision::Allowed);

        // $1.20 carried and $1.20 of its own is $2.40, past $2.00.
        accountant.record(&report("claude", "sonnet", 400_000, 0));
        assert!(matches!(
            accountant.check("claude"),
            BudgetDecision::Denied {
                spent_microusd: 2_400_000,
                ..
            }
        ));
    }

    #[test]
    fn a_carried_count_fills_a_token_cap_for_a_provider_with_no_price() {
        let budget = crate::accounting::Budget::for_provider_tokens("plan", 1_000);
        let mut accountant = budgeted(PricingTable::new(), budget);
        accountant.carried = carried("plan", 1_200);

        assert!(matches!(
            accountant.check("plan"),
            BudgetDecision::TokensSpent {
                limit_tokens: 1_000,
                spent_tokens: 1_200,
                ..
            }
        ));
    }

    #[test]
    fn what_was_carried_is_shown_apart_from_this_runtimes_own_work() {
        let mut accountant = budgeted(claude_pricing(), crate::accounting::Budget::usd(10.00));
        accountant.carried = carried("claude", 1_000_000);
        accountant.record(&report("claude", "sonnet", 500_000, 0));

        let snapshot = accountant.snapshot();
        assert_eq!(snapshot.totals.input_tokens, 500_000, "its own work only");
        assert_eq!(snapshot.requests, 1);
        assert_eq!(snapshot.carried, carried("claude", 1_000_000));
        let total = snapshot
            .budget
            .as_ref()
            .and_then(|b| b.total)
            .expect("a cap");
        assert_eq!(total.spent_microusd, 4_500_000, "the cap counts both");
        assert_eq!(
            snapshot.spend().map(|spend| spend.spent_microusd),
            Some(4_500_000)
        );
    }

    // ---- What is shown as spent, with a cap and without one ----

    #[test]
    fn without_a_cap_what_was_carried_is_in_the_spend_too() {
        let mut accountant = CostAccountant {
            pricing: claude_pricing(),
            ..CostAccountant::default()
        };
        accountant.carried = carried("claude", 1_000_000);

        // Nothing asked yet: the figure starts where the last runtime's ended.
        let before = accountant.snapshot().spend().expect("what was carried");
        assert_eq!(before.spent_microusd, 3_000_000);
        assert_eq!(before.cap_microusd, None);
        assert!(!before.unpriced);

        accountant.record(&report("claude", "sonnet", 500_000, 0));
        let snapshot = accountant.snapshot();
        let after = snapshot.spend().expect("a figure");
        assert_eq!(after.spent_microusd, 4_500_000, "carried and its own");
        // What is the runtime's own stays its own.
        assert_eq!(
            snapshot.cost.map(|cost| cost.total_microusd),
            Some(1_500_000)
        );
        assert_eq!(snapshot.totals.input_tokens, 500_000);
        assert_eq!(snapshot.providers["claude"].usage.input_tokens, 500_000);
    }

    #[test]
    fn the_spend_is_the_same_figure_with_a_cap_and_without_one() {
        let work = |accountant: &mut CostAccountant| {
            accountant.carried = carried("claude", 400_000);
            accountant.record(&report("claude", "sonnet", 123_457, 891));
        };
        let mut capped = budgeted(claude_pricing(), crate::accounting::Budget::usd(10.00));
        work(&mut capped);
        let mut free = CostAccountant {
            pricing: claude_pricing(),
            ..CostAccountant::default()
        };
        work(&mut free);

        let capped = capped.snapshot().spend().expect("a figure");
        let free = free.snapshot().spend().expect("a figure");
        assert_eq!(capped.spent_microusd, free.spent_microusd);
        assert_eq!(capped.cap_microusd, Some(10_000_000));
        assert_eq!(free.cap_microusd, None);
    }

    #[test]
    fn carried_tokens_without_a_price_are_said_to_be_left_out() {
        let mut accountant = CostAccountant {
            pricing: claude_pricing(),
            ..CostAccountant::default()
        };
        accountant.carried = carried("claude", 1_000_000).with_provider(
            "plan",
            Usage {
                input_tokens: 9_000,
                ..Usage::default()
            },
        );
        accountant.record(&report("claude", "sonnet", 500_000, 0));

        let snapshot = accountant.snapshot();
        assert_eq!(snapshot.unpriced, vec!["plan".to_string()]);
        let spend = snapshot.spend().expect("what has a price is shown");
        assert_eq!(spend.spent_microusd, 4_500_000);
        assert!(spend.unpriced, "and the figure says it is not everything");

        // The same against a cap.
        let mut capped = budgeted(
            claude_pricing(),
            crate::accounting::Budget::usd(10.00).allow_unpriced(),
        );
        capped.carried = accountant.carried.clone();
        assert!(capped.snapshot().spend().expect("a cap").unpriced);
    }

    /// The chat carries nothing, so its status row reads as it always has:
    /// nothing before the first request, then what the requests cost, and
    /// nothing when a provider that answered has no price.
    #[test]
    fn with_nothing_carried_the_spend_is_what_the_requests_cost() {
        let none = tallied(&[], claude_pricing());
        assert_eq!(none.spend(), None, "no request and no cap");

        let snapshot = tallied(
            &[
                report("claude", "sonnet", 123_457, 891),
                report("claude", "haiku", 7, 3),
            ],
            claude_pricing(),
        );
        let cost = snapshot.cost.expect("every provider has a price");
        assert_eq!(
            snapshot.spend(),
            Some(SpendSoFar {
                spent_microusd: cost.total_microusd,
                cap_microusd: None,
                estimated: false,
                unpriced: false,
                one_provider: false,
            })
        );

        let unpriced = tallied(
            &[
                report("claude", "sonnet", 100, 10),
                report("local", "gemma", 70, 5),
            ],
            claude_pricing(),
        );
        assert_eq!(unpriced.spend(), None, "no honest total");
    }

    #[test]
    fn handing_a_count_on_twice_keeps_every_runtimes_share() {
        let mut second = budgeted(claude_pricing(), crate::accounting::Budget::usd(10.00));
        second.carried = carried("claude", 1_000_000);
        second.record(&report("claude", "sonnet", 500_000, 0));
        second.record(&report("local", "gemma", 70, 0));

        let handed_on = second.snapshot().to_carry();
        assert_eq!(handed_on.providers["claude"].input_tokens, 1_500_000);
        assert_eq!(handed_on.providers["local"].input_tokens, 70);
        assert!(!handed_on.estimated);
    }

    #[tokio::test]
    async fn with_a_ledger_file_a_carried_count_is_left_out() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("spend.jsonl");
        let mut runtime = ActonApp::launch_async().await;
        let ledger = ledger_at(&mut runtime, &path, &claude_pricing(), false).await;
        let budget = crate::accounting::Budget::usd(2.00)
            .to_config()
            .expect("a valid budget");
        let accountant = spawn_with_ledger(
            &mut runtime,
            claude_pricing(),
            Some(budget),
            Some(ledger),
            carried("claude", 1_000_000),
        )
        .await;

        let snapshot: UsageSnapshot = accountant.ask(GetUsage).await.expect("an answer");
        assert!(snapshot.carried.is_empty(), "the file is the count");
        let total = snapshot.budget.and_then(|b| b.total).expect("a cap");
        assert_eq!(total.spent_microusd, 0);
        runtime.shutdown_all().await.expect("clean shutdown");
    }

    // ---- Requests counted by estimate ----

    #[test]
    fn an_estimated_request_is_counted_and_marked() {
        let budget = crate::accounting::Budget::for_provider_tokens("local", 100);
        let mut accountant = budgeted(PricingTable::new(), budget);
        let mut estimate = report("local", "gemma", 90, 30);
        estimate.estimated = true;
        accountant.record(&estimate);
        accountant.record(&report("local", "gemma", 1, 1));

        assert!(matches!(
            accountant.check("local"),
            BudgetDecision::TokensSpent {
                spent_tokens: 122,
                ..
            }
        ));
        let snapshot = accountant.snapshot();
        assert_eq!(snapshot.estimated_requests, 1);
        assert_eq!(snapshot.providers["local"].estimated_requests, 1);
        assert!(snapshot.to_carry().estimated, "the mark travels on");
    }

    #[test]
    fn a_provider_cap_leaves_other_providers_alone() {
        let mut pricing = claude_pricing();
        pricing.insert("local", ModelPricing::from_dollars_per_mtok(1.0, 1.0));
        let mut accountant = budgeted(
            pricing,
            crate::accounting::Budget::for_provider("claude", 2.00),
        );

        accountant.record(&report("claude", "sonnet", 1_000_000, 0));

        assert!(matches!(
            accountant.check("claude"),
            BudgetDecision::Denied { .. }
        ));
        assert_eq!(accountant.check("local"), BudgetDecision::Allowed);
    }

    #[test]
    fn usage_that_cannot_be_priced_denies_by_default() {
        // `local` has no rates, so its spending is invisible — a cap over it
        // would never be reached, which is the case that has to fail closed.
        let mut accountant = budgeted(claude_pricing(), crate::accounting::Budget::usd(5.00));

        accountant.record(&report("local", "qwen", 500, 100));

        assert_eq!(
            accountant.check("claude"),
            BudgetDecision::Unpriced {
                providers: vec!["local".to_string()],
            }
        );
    }

    #[test]
    fn a_zero_usage_report_from_an_unpriced_provider_is_not_a_blind_spot() {
        // No rate can make zero tokens cost anything, so this must not
        // refuse every subsequent request.
        let mut accountant = budgeted(claude_pricing(), crate::accounting::Budget::usd(5.00));

        accountant.record(&report("local", "qwen", 0, 0));

        assert_eq!(accountant.check("claude"), BudgetDecision::Allowed);
    }

    #[test]
    fn allow_unpriced_counts_invisible_usage_as_zero() {
        let mut accountant = budgeted(
            claude_pricing(),
            crate::accounting::Budget::usd(5.00).allow_unpriced(),
        );

        accountant.record(&report("local", "qwen", 500, 100));

        assert_eq!(accountant.check("claude"), BudgetDecision::Allowed);
    }

    #[test]
    fn folding_a_report_reports_the_thresholds_it_crossed() {
        let mut accountant = budgeted(claude_pricing(), crate::accounting::Budget::usd(4.00));

        // $2.70 of $4.00 is 67% — under the default 80% warning.
        let quiet = accountant
            .record_and_detect(&report("claude", "sonnet", 900_000, 0), 0)
            .0;
        assert!(quiet.is_empty(), "events = {quiet:?}");

        // $3.30 total is 82%: the warning fires, the cap does not.
        let warned = accountant
            .record_and_detect(&report("claude", "sonnet", 200_000, 0), 0)
            .0;
        assert_eq!(warned.len(), 1, "events = {warned:?}");
        assert!(matches!(
            warned[0],
            BudgetEvent::ThresholdCrossed {
                percent_used: 82,
                ..
            }
        ));

        // Past the cap: exceeded fires, the warning does not fire twice.
        let exceeded = accountant
            .record_and_detect(&report("claude", "sonnet", 900_000, 0), 0)
            .0;
        assert_eq!(exceeded.len(), 1, "events = {exceeded:?}");
        assert!(matches!(exceeded[0], BudgetEvent::Exceeded { .. }));

        // And nothing fires again however much more is spent.
        let quiet_again = accountant
            .record_and_detect(&report("claude", "sonnet", 900_000, 0), 0)
            .0;
        assert!(quiet_again.is_empty(), "events = {quiet_again:?}");
    }

    #[test]
    fn an_unbudgeted_fold_detects_nothing_and_still_tallies() {
        let mut accountant = CostAccountant {
            pricing: claude_pricing(),
            ..CostAccountant::default()
        };

        let events = accountant
            .record_and_detect(&report("claude", "sonnet", 1_000_000, 0), 0)
            .0;

        assert!(events.is_empty());
        assert_eq!(accountant.snapshot().totals.input_tokens, 1_000_000);
    }

    #[test]
    fn the_snapshot_carries_budget_standing() {
        let mut accountant = budgeted(
            claude_pricing(),
            crate::accounting::Budget::usd(4.00).provider("claude", 3.50),
        );

        accountant.record(&report("claude", "sonnet", 1_000_000, 0));

        let status = accountant
            .snapshot()
            .budget
            .expect("a configured budget must appear in the snapshot");
        let total = status.total.expect("a total cap was configured");
        assert_eq!(total.spent_microusd, 3_000_000);
        assert_eq!(total.remaining_microusd(), 1_000_000);
        assert_eq!(total.percent_used(), 75);
        assert_eq!(
            status.provider("claude").unwrap().remaining_microusd(),
            500_000
        );
    }

    #[test]
    fn budget_spend_matches_the_cost_the_snapshot_reports() {
        // The cap has to be compared against the same figure `usage()` shows,
        // or an operator cannot reconcile a refusal with what they were told
        // they had spent.
        let mut accountant = budgeted(claude_pricing(), crate::accounting::Budget::usd(10.00));
        accountant.record(&report("claude", "sonnet", 1_234_567, 89_012));

        let snapshot = accountant.snapshot();
        let reported = snapshot.cost.expect("everything is priced").total_microusd;
        let against_cap = snapshot.budget.unwrap().total.unwrap().spent_microusd;

        assert_eq!(reported, against_cap);
    }

    #[test]
    fn snapshotting_does_not_reset_the_tallies() {
        let mut accountant = CostAccountant::default();
        accountant.record(&report("claude", "sonnet", 100, 10));

        let first = accountant.snapshot();
        let second = accountant.snapshot();

        assert_eq!(first.totals, second.totals);
        assert_eq!(second.requests, 1);
    }

    // -------------------------------------------------------------------
    // A budget that keeps a ledger file
    // -------------------------------------------------------------------

    use crate::accounting::journal::SpendJournal;
    use std::path::Path;

    fn stored(key: &str, provider: &str, input: u64, cost: Option<u64>) -> SpendRecord {
        SpendRecord {
            key: key.to_owned(),
            provider: provider.to_owned(),
            model: "sonnet".to_owned(),
            usage: Usage {
                input_tokens: input,
                ..Usage::default()
            },
            cost_microusd: cost,
            posted_at_ms: 1_798_156_800_000,
            unsettled_hold: false,
            charged_tokens: None,
        }
    }

    /// Opens the file at `path` and builds the ledger from what it holds,
    /// with a running journal behind it.
    async fn ledger_at(
        runtime: &mut ActorRuntime,
        path: &Path,
        pricing: &PricingTable,
        broken: bool,
    ) -> DurableLedger {
        let mut journal = SpendJournal::open(path).await.expect("the file opens");
        if broken {
            journal.break_for_test().await;
        }
        let records = std::mem::take(&mut journal.records);
        let writer = SpendJournal::spawn(runtime, journal).await;
        DurableLedger::rebuild(&records, pricing, writer, path.to_path_buf())
            .expect("the records replay")
    }

    /// An accountant model with a ledger, for calling the fold directly.
    async fn with_ledger(
        runtime: &mut ActorRuntime,
        path: &Path,
        pricing: PricingTable,
        cap: f64,
    ) -> CostAccountant {
        let ledger = ledger_at(runtime, path, &pricing, false).await;
        CostAccountant {
            ledger: Some(ledger),
            output_limits: limits(),
            ..budgeted(pricing, crate::accounting::Budget::usd(cap))
        }
    }

    /// Asks the accountant until it gives the wanted kind of answer. The
    /// journal answers on its own schedule, so the test waits for the effect
    /// itself and fails if it never comes.
    async fn decision_when(
        accountant: &ActorHandle,
        wanted: impl Fn(&BudgetDecision) -> bool,
    ) -> BudgetDecision {
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                let decision = accountant
                    .ask(CheckBudget::for_provider("claude"))
                    .await
                    .expect("the accountant answers");
                if wanted(&decision) {
                    return decision;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the accountant never gave the expected answer")
    }

    #[tokio::test]
    async fn a_rebuilt_ledger_counts_what_the_file_already_held() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;

        let mut first = with_ledger(&mut app, &path, claude_pricing(), 5.0).await;
        let (_, record) = first.record_and_detect(&report("claude", "sonnet", 1_000_000, 0), 0);
        let record = record.expect("a priced report is handed to the journal");
        assert_eq!(record.cost_microusd, Some(3_000_000));
        assert_eq!(first.check("claude"), BudgetDecision::Allowed);

        // A second process: nothing tallied, the same records in the file.
        let journal = ActorHandle::clone(&first.ledger.as_ref().unwrap().journal);
        let ledger =
            DurableLedger::rebuild(&[record], &claude_pricing(), journal, path.clone()).unwrap();
        let mut second = CostAccountant {
            ledger: Some(ledger),
            output_limits: limits(),
            ..budgeted(claude_pricing(), crate::accounting::Budget::usd(5.0))
        };
        assert_eq!(second.spend().total_microusd(), 3_000_000);
        assert_eq!(second.snapshot().requests, 0);

        let (events, _) = second.record_and_detect(&report("claude", "sonnet", 1_000_000, 0), 0);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, BudgetEvent::Exceeded { .. })),
            "the second process crosses the cap with its first request: {events:?}"
        );
        assert_eq!(
            second.check("claude"),
            BudgetDecision::Denied {
                scope: crate::accounting::BudgetScope::Total,
                limit_microusd: 5_000_000,
                spent_microusd: 6_000_000,
            }
        );

        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn what_the_ledger_holds_equals_what_usage_reports() {
        // At $0.50 per MTok one token costs half a micro-dollar. Priced one
        // request at a time, three one-token requests would each round down
        // to nothing.
        let mut pricing = PricingTable::new();
        pricing.insert("claude", ModelPricing::from_dollars_per_mtok(0.5, 0.0));
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant =
            with_ledger(&mut app, &dir.path().join("spend.db"), pricing, 5.0).await;

        let costs: Vec<Option<u64>> = (0..3)
            .map(|_| {
                let (_, record) =
                    accountant.record_and_detect(&report("claude", "sonnet", 1, 0), 0);
                record.expect("handed to the journal").cost_microusd
            })
            .collect();

        assert_eq!(costs, [Some(0), Some(1), Some(0)]);
        let snapshot = accountant.snapshot();
        assert_eq!(snapshot.cost.unwrap().total_microusd, 1);
        assert_eq!(snapshot.budget.unwrap().total.unwrap().spent_microusd, 1);

        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn the_same_request_reported_twice_is_counted_once_in_the_ledger() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = with_ledger(
            &mut app,
            &dir.path().join("spend.db"),
            claude_pricing(),
            50.0,
        )
        .await;
        let once = report("claude", "sonnet", 1_000_000, 0);

        let (_, first) = accountant.record_and_detect(&once, 0);
        let (_, second) = accountant.record_and_detect(&once, 0);

        assert!(first.is_some());
        assert!(second.is_none(), "nothing more goes to the journal");
        assert_eq!(accountant.spend().total_microusd(), 3_000_000);

        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_record_stored_without_a_cost_is_priced_once_rates_exist() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;
        let journal = ledger_at(&mut app, &path, &PricingTable::new(), false)
            .await
            .journal;
        let records = [
            stored("a", "claude", 1_000_000, None),
            stored("b", "claude", 1_000_000, Some(1)),
        ];

        let unpriced = DurableLedger::rebuild(
            &records,
            &PricingTable::new(),
            journal.clone(),
            path.clone(),
        )
        .unwrap();
        assert_eq!(unpriced.book.spend().unpriced(), ["claude".to_owned()]);

        let priced = DurableLedger::rebuild(&records, &claude_pricing(), journal, path).unwrap();
        assert!(priced.book.spend().unpriced().is_empty());
        // The record that had a cost keeps it; only the other is priced now.
        assert_eq!(priced.book.spend().total_microusd(), 3_000_001);

        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_report_sent_to_the_accountant_is_in_the_file_after_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;
        let ledger = ledger_at(&mut app, &path, &claude_pricing(), false).await;
        let budget = crate::accounting::Budget::usd(50.0).to_config().unwrap();
        let accountant = spawn_with_ledger(
            &mut app,
            claude_pricing(),
            Some(budget),
            Some(ledger),
            SpendCarried::default(),
        )
        .await;

        let sent = report("claude", "sonnet", 1_000_000, 10);
        accountant.send(sent.clone()).await;
        decision_when(&accountant, |decision| *decision == BudgetDecision::Allowed).await;
        app.shutdown_all().await.unwrap();

        let reopened = SpendJournal::open(&path).await.unwrap();
        assert_eq!(reopened.records.len(), 1);
        let record = &reopened.records[0];
        assert_eq!(record.key, sent.correlation_id.to_string());
        assert_eq!(record.usage, sent.usage);
        assert_eq!(record.cost_microusd, Some(3_000_150));
    }

    #[tokio::test]
    async fn a_write_that_fails_stops_every_later_request() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;
        let ledger = ledger_at(&mut app, &path, &claude_pricing(), true).await;
        let budget = crate::accounting::Budget::usd(50.0).to_config().unwrap();
        let accountant = spawn_with_ledger(
            &mut app,
            claude_pricing(),
            Some(budget),
            Some(ledger),
            SpendCarried::default(),
        )
        .await;

        accountant.send(report("claude", "sonnet", 1_000, 0)).await;
        let decision = decision_when(&accountant, |decision| {
            matches!(decision, BudgetDecision::LedgerUnavailable { .. })
        })
        .await;

        let BudgetDecision::LedgerUnavailable { ledger, reason } = decision else {
            unreachable!("matched above");
        };
        assert_eq!(ledger, path.display().to_string());
        assert!(reason.contains("was not written"), "{reason}");

        app.shutdown_all().await.unwrap();
    }

    // -------------------------------------------------------------------
    // Setting a request's worst case aside
    // -------------------------------------------------------------------

    use crate::accounting::budget::{ReleaseBudget, ReserveBudget};

    /// A request for `claude` with 100,000 input tokens. With a 10,000
    /// token output limit its worst case is $0.30 + $0.15.
    fn request(key: &str) -> ReserveBudget {
        ReserveBudget {
            provider: "claude".to_owned(),
            model: "sonnet".to_owned(),
            key: key.to_owned(),
            input_tokens: 100_000,
        }
    }

    const WORST_CASE: u64 = 450_000;

    /// An accountant that caps each request's output at [`limits`].
    async fn spawn_with_ledger(
        runtime: &mut ActorRuntime,
        pricing: PricingTable,
        budget: Option<BudgetConfig>,
        ledger: Option<DurableLedger>,
        carried: SpendCarried,
    ) -> ActorHandle {
        CostAccountant::spawn_as(runtime, pricing, budget, ledger, carried, limits(), None).await
    }

    fn limits() -> HashMap<String, u64> {
        HashMap::from([("claude".to_owned(), 10_000)])
    }

    async fn reserving(runtime: &mut ActorRuntime, path: &Path, cap: f64) -> CostAccountant {
        with_ledger(runtime, path, claude_pricing(), cap).await
    }

    #[tokio::test]
    async fn requests_are_refused_once_their_worst_cases_no_longer_fit() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = reserving(&mut app, &dir.path().join("spend.db"), 1.0).await;

        let (first, hold) = accountant.reserve(&request("a"), &Under::default(), 0);
        assert_eq!(first, BudgetDecision::Allowed);
        assert_eq!(hold.unwrap().bound_microusd, WORST_CASE);
        assert_eq!(
            accountant.reserve(&request("b"), &Under::default(), 0).0,
            BudgetDecision::Allowed
        );

        // Nothing has been spent yet. Two requests are in flight, and a
        // third could take the total to $1.35.
        assert_eq!(accountant.spend().total_microusd(), 0);
        assert_eq!(
            accountant.reserve(&request("c"), &Under::default(), 0),
            (
                BudgetDecision::WouldExceed {
                    scope: BudgetScope::Total,
                    limit_microusd: 1_000_000,
                    committed_microusd: 2 * WORST_CASE,
                    request_microusd: WORST_CASE,
                },
                None
            )
        );
    }

    /// An accountant with a ledger, no prices, and a token cap on `claude`,
    /// which may answer with up to 10,000 tokens.
    async fn token_capped(runtime: &mut ActorRuntime, path: &Path, cap: u64) -> CostAccountant {
        let pricing = PricingTable::new();
        let ledger = ledger_at(runtime, path, &pricing, false).await;
        CostAccountant {
            ledger: Some(ledger),
            output_limits: limits(),
            ..budgeted(
                pricing,
                crate::accounting::Budget::for_provider_tokens("claude", cap),
            )
        }
    }

    #[tokio::test]
    async fn token_holds_keep_requests_in_flight_from_crossing_a_token_cap() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = token_capped(&mut app, &dir.path().join("spend.db"), 250_000).await;

        // Each request can use 100,000 of input and 10,000 of output.
        let (first, hold) = accountant.reserve(&request("a"), &Under::default(), 0);
        assert_eq!(first, BudgetDecision::Allowed);
        let hold = hold.unwrap();
        assert_eq!((hold.bound_tokens, hold.bound_microusd), (110_000, 0));
        assert_eq!(
            accountant.reserve(&request("b"), &Under::default(), 0).0,
            BudgetDecision::Allowed
        );

        assert_eq!(
            accountant.reserve(&request("c"), &Under::default(), 0),
            (
                BudgetDecision::TokensWouldExceed {
                    provider: "claude".to_owned(),
                    limit_tokens: 250_000,
                    committed_tokens: 220_000,
                    request_tokens: 110_000,
                },
                None
            )
        );
        // A provider with no token cap is not held in tokens.
        let other = ReserveBudget {
            provider: "other".to_owned(),
            ..request("d")
        };
        assert_eq!(
            accountant
                .reserve(&other, &Under::default(), 0)
                .1
                .unwrap()
                .bound_tokens,
            0
        );
    }

    /// Two providers on one sign-in: what is set aside for one counts for
    /// the other, so together they cannot pass the cap.
    #[tokio::test]
    async fn token_holds_count_for_every_provider_on_the_sign_in() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = token_capped(&mut app, &dir.path().join("spend.db"), 1_000_000).await;
        accountant.budget = Some(
            crate::accounting::Budget::for_chatgpt_tokens(250_000)
                .to_config()
                .unwrap()
                .shared_by(CHATGPT_SIGN_IN, ["claude", "careful"].map(String::from)),
        );
        // It has no output limit, so its hold is its input alone.
        let careful = |key: &str| ReserveBudget {
            provider: "careful".to_owned(),
            ..request(key)
        };

        assert_eq!(
            accountant
                .reserve(&request("a"), &Under::default(), 0)
                .1
                .unwrap()
                .bound_tokens,
            110_000
        );
        assert_eq!(
            accountant
                .reserve(&careful("b"), &Under::default(), 0)
                .1
                .unwrap()
                .bound_tokens,
            100_000
        );
        for refused in [request("c"), careful("d")] {
            let (decision, hold) = accountant.reserve(&refused, &Under::default(), 0);
            let BudgetDecision::SharedTokensWouldExceed {
                limit_tokens,
                committed_tokens,
                ..
            } = decision
            else {
                panic!("the two together are over the cap: {decision:?}");
            };
            assert_eq!((limit_tokens, committed_tokens), (250_000, 210_000));
            assert!(hold.is_none());
        }
        let other = ReserveBudget {
            provider: "other".to_owned(),
            ..request("e")
        };
        assert_eq!(
            accountant.reserve(&other, &Under::default(), 0).0,
            BudgetDecision::Allowed
        );
        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_served_request_counts_what_it_used_and_a_cut_one_its_whole_token_hold() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = token_capped(&mut app, &dir.path().join("spend.db"), 1_000_000).await;

        // Served in full: 3,000 reported, and the hold is given back.
        let served = held_and_reported(&mut accountant, 3_000);
        accountant.settle(&served, 0);
        assert_eq!(book(&accountant).provider_tokens("claude"), 3_000);
        assert_eq!(book(&accountant).provider_held_tokens("claude"), 0);

        // Cut short after reporting 3,000: what it really used is not
        // known, so the whole hold of 110,000 counts.
        let cut = RoundSettled {
            outcome: RoundOutcome::Unknown,
            ..held_and_reported(&mut accountant, 3_000)
        };
        let (_, write) = accountant.settle(&cut, 0);
        assert_eq!(book(&accountant).provider_tokens("claude"), 113_000);
        assert_eq!(accountant.spend().tokens_for("claude"), 113_000);
        let Some(JournalWrite::Append(stored)) = write else {
            panic!("the charge is stored: {write:?}");
        };
        assert_eq!(stored.charged_tokens, Some(110_000));
    }

    /// Places a hold for a request and reports `input` tokens for it,
    /// without saying yet how it ended.
    fn held_and_reported(accountant: &mut CostAccountant, input: u64) -> RoundSettled {
        let served = report("claude", "sonnet", input, 0);
        let key = served.correlation_id.to_string();
        let (decision, hold) =
            accountant.reserve(&ReserveBudget { key, ..request("") }, &Under::default(), 0);
        assert_eq!(decision, BudgetDecision::Allowed);
        assert!(hold.is_some());
        let (_, posted) = accountant.record_and_detect(&served, 0);
        assert!(
            posted.is_none(),
            "a held request is not posted on its report"
        );
        RoundSettled {
            correlation_id: served.correlation_id,
            outcome: RoundOutcome::Served,
        }
    }

    fn book(accountant: &CostAccountant) -> &SpendLedger {
        &accountant.ledger.as_ref().unwrap().book
    }

    #[tokio::test]
    async fn a_request_served_in_full_costs_what_it_reported() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = reserving(&mut app, &dir.path().join("spend.db"), 1.0).await;
        let settled = held_and_reported(&mut accountant, 10_000);
        assert_eq!(book(&accountant).held_microusd(), WORST_CASE);
        assert_eq!(book(&accountant).total_microusd(), 0);

        let (_, write) = accountant.settle(&settled, 5);

        assert!(matches!(write, Some(JournalWrite::Append(record)) if !record.unsettled_hold));
        assert_eq!(book(&accountant).total_microusd(), 30_000);
        assert_eq!(book(&accountant).held_microusd(), 0);
        assert!(book(&accountant).is_balanced());
    }

    #[tokio::test]
    async fn a_request_cut_short_is_charged_its_whole_hold() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = reserving(&mut app, &dir.path().join("spend.db"), 1.0).await;
        // It reported 10,000 tokens before it broke. More may be billed.
        let mut settled = held_and_reported(&mut accountant, 10_000);
        settled.outcome = RoundOutcome::Unknown;

        let (_, write) = accountant.settle(&settled, 5);

        let Some(JournalWrite::Append(record)) = write else {
            panic!("a charge must be stored: {write:?}");
        };
        assert!(record.unsettled_hold);
        assert_eq!(record.cost_microusd, Some(WORST_CASE));
        assert_eq!(record.usage.input_tokens, 10_000);
        assert_eq!(book(&accountant).total_microusd(), WORST_CASE);
        assert_eq!(book(&accountant).held_microusd(), 0);
    }

    #[tokio::test]
    async fn a_request_cut_short_that_reported_more_than_its_hold_is_charged_that() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = reserving(&mut app, &dir.path().join("spend.db"), 5.0).await;
        let mut settled = held_and_reported(&mut accountant, 1_000_000);
        settled.outcome = RoundOutcome::Unknown;

        accountant.settle(&settled, 5);

        assert_eq!(book(&accountant).total_microusd(), 3_000_000);
    }

    #[tokio::test]
    async fn a_served_request_that_reported_no_usage_is_charged_its_whole_hold() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = reserving(&mut app, &dir.path().join("spend.db"), 1.0).await;
        let settled = held_and_reported(&mut accountant, 0);

        accountant.settle(&settled, 5);

        assert_eq!(book(&accountant).total_microusd(), WORST_CASE);
    }

    #[tokio::test]
    async fn a_request_that_was_never_served_gets_its_hold_back() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = reserving(&mut app, &dir.path().join("spend.db"), 1.0).await;
        let mut settled = held_and_reported(&mut accountant, 0);
        settled.outcome = RoundOutcome::NotServed;

        let (_, write) = accountant.settle(&settled, 5);

        assert_eq!(
            write,
            Some(JournalWrite::Drop(settled.correlation_id.to_string()))
        );
        assert_eq!(book(&accountant).total_microusd(), 0);
        assert_eq!(book(&accountant).held_microusd(), 0);
    }

    #[tokio::test]
    async fn settling_crosses_the_cap_where_the_charge_does() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = reserving(&mut app, &dir.path().join("spend.db"), 0.5).await;
        let mut settled = held_and_reported(&mut accountant, 0);
        settled.outcome = RoundOutcome::Unknown;

        let (events, _) = accountant.settle(&settled, 5);

        // $0.45 of $0.50 is past the 80% warning.
        assert!(
            events
                .iter()
                .any(|event| matches!(event, BudgetEvent::ThresholdCrossed { .. })),
            "{events:?}"
        );
    }

    #[tokio::test]
    async fn a_request_without_a_hold_is_posted_when_it_reports() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = reserving(&mut app, &dir.path().join("spend.db"), 1.0).await;
        let direct = report("claude", "sonnet", 10_000, 0);

        let (_, posted) = accountant.record_and_detect(&direct, 0);
        assert!(posted.is_some());
        let (_, write) = accountant.settle(
            &RoundSettled {
                correlation_id: direct.correlation_id,
                outcome: RoundOutcome::Unknown,
            },
            5,
        );

        assert_eq!(write, None);
        assert_eq!(book(&accountant).total_microusd(), 30_000);
    }

    #[tokio::test]
    async fn releasing_a_hold_makes_room_for_another_request() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = reserving(&mut app, &dir.path().join("spend.db"), 1.0).await;
        accountant.reserve(&request("a"), &Under::default(), 0);
        accountant.reserve(&request("b"), &Under::default(), 0);
        assert!(matches!(
            accountant.reserve(&request("c"), &Under::default(), 0).0,
            BudgetDecision::WouldExceed { .. }
        ));

        accountant.ledger.as_mut().unwrap().book.release("b", 0);

        assert_eq!(
            accountant.reserve(&request("c"), &Under::default(), 0).0,
            BudgetDecision::Allowed
        );
    }

    #[tokio::test]
    async fn a_provider_cap_is_held_against_separately() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let ledger = ledger_at(
            &mut app,
            &dir.path().join("spend.db"),
            &claude_pricing(),
            false,
        )
        .await;
        let mut accountant = CostAccountant {
            ledger: Some(ledger),
            output_limits: limits(),
            ..budgeted(
                claude_pricing(),
                crate::accounting::Budget::usd(100.0).provider("claude", 0.5),
            )
        };

        assert_eq!(
            accountant.reserve(&request("a"), &Under::default(), 0).0,
            BudgetDecision::Allowed
        );
        assert!(matches!(
            accountant.reserve(&request("b"), &Under::default(), 0).0,
            BudgetDecision::WouldExceed {
                scope: BudgetScope::Provider(_),
                ..
            }
        ));
    }

    #[tokio::test]
    async fn without_a_ledger_a_lone_request_is_not_refused_for_its_size() {
        let mut accountant = CostAccountant {
            output_limits: limits(),
            ..budgeted(claude_pricing(), crate::accounting::Budget::usd(0.01))
        };

        // Its worst case is far over the cap. Every request would be refused
        // if that counted.
        assert_eq!(
            accountant.reserve(&request("a"), &Under::default(), 0),
            (BudgetDecision::Allowed, None)
        );
        // Asked about again, it isn't in its own way.
        assert_eq!(
            accountant.reserve(&request("a"), &Under::default(), 0).0,
            BudgetDecision::Allowed
        );
        assert!(matches!(
            accountant.reserve(&request("b"), &Under::default(), 0).0,
            BudgetDecision::OthersOnTheirWay(taken)
                if (taken.on_their_way, taken.request) == (WORST_CASE, WORST_CASE)
        ));
    }

    /// An accountant without a ledger, held to `budget`.
    async fn without_a_ledger(
        runtime: &mut ActorRuntime,
        budget: crate::accounting::Budget,
    ) -> ActorHandle {
        let mut pricing = claude_pricing();
        pricing.insert("other", ModelPricing::from_dollars_per_mtok(3.0, 15.0));
        let budget = budget.to_config().expect("a valid budget");
        spawn_with_ledger(
            runtime,
            pricing,
            Some(budget),
            None,
            SpendCarried::default(),
        )
        .await
    }

    type Asked = tokio::task::JoinHandle<Result<BudgetDecision, AskError>>;

    /// Asks in turn for `request`, which has to wait.
    async fn waits(accountant: &ActorHandle, request: ReserveBudget) -> Asked {
        let (asking, key) = (accountant.clone(), request.key.clone());
        let asked =
            tokio::spawn(async move { asking.ask(ReserveInTurn(request, Under::default())).await });
        while !queued(accountant).await.contains(&key) {
            assert!(
                !asked.is_finished(),
                "{key} did not wait: {:?}",
                asked.await
            );
            tokio::task::yield_now().await;
        }
        asked
    }

    async fn is_over(accountant: &ActorHandle, key: &str) {
        let key = key.to_owned();
        accountant.send(RequestOver { key }).await;
    }

    async fn queued(accountant: &ActorHandle) -> Vec<String> {
        accountant.ask(AskQueued).await.unwrap().0
    }

    #[tokio::test]
    async fn requests_that_wait_go_in_turn_as_room_comes_free() {
        let mut app = ActonApp::launch_async().await;
        let budget = crate::accounting::Budget::usd(0.65).provider("other", 1.0);
        let accountant = without_a_ledger(&mut app, budget).await;
        let first = accountant
            .ask(ReserveInTurn(request("a"), Under::default()))
            .await;
        assert_eq!(first, Ok(BudgetDecision::Allowed));

        let large = waits(&accountant, request("b")).await;
        // It would fit beside the first, and doesn't pass the large one.
        let small = waits(&accountant, request_named("c")).await;
        assert_eq!(queued(&accountant).await, ["b", "c"]);

        is_over(&accountant, "a").await;
        assert_eq!(large.await.unwrap(), Ok(BudgetDecision::Allowed));
        assert_eq!(small.await.unwrap(), Ok(BudgetDecision::Allowed));
        assert!(queued(&accountant).await.is_empty());
        app.shutdown_all().await.unwrap();
    }

    /// Opens an allowance for a part of the work.
    async fn may_use(accountant: &ActorHandle, name: &str, may_use: Allowance) -> AllowanceOpened {
        let open = OpenAllowance {
            name: name.to_string(),
            may_use,
            before: SpendCarried::new(),
        };
        accountant.ask(open).await.expect("it answers")
    }

    fn dollars(dollars: f64) -> Allowance {
        Allowance {
            microusd: Some(crate::accounting::dollars_to_microusd(dollars)),
            tokens: None,
        }
    }

    fn under(allowances: &[&AllowanceOpened]) -> Under {
        Under {
            allowances: allowances.iter().map(|one| one.id.clone()).collect(),
            is_here: false,
        }
    }

    /// Asks in turn for `request`, which has to wait for room under `under`.
    async fn waits_under(accountant: &ActorHandle, request: ReserveBudget, under: Under) -> Asked {
        let (asking, key) = (accountant.clone(), request.key.clone());
        let asked = tokio::spawn(async move { asking.ask(ReserveInTurn(request, under)).await });
        while !queued(accountant).await.contains(&key) {
            assert!(
                !asked.is_finished(),
                "{key} did not wait: {:?}",
                asked.await
            );
            tokio::task::yield_now().await;
        }
        asked
    }

    /// Says that a request which went out under `under` used so many tokens
    /// of `claude`'s input.
    async fn used(accountant: &ActorHandle, under: &Under, tokens: u64) {
        let report = report("claude", "sonnet", tokens, 0);
        let allowances = Arc::clone(&under.allowances);
        accountant.send(ReportUnder { report, allowances }).await;
    }

    async fn asks(
        accountant: &ActorHandle,
        request: ReserveBudget,
        under: &Under,
    ) -> BudgetDecision {
        let asked = accountant.ask(ReserveUnder(request, under.clone())).await;
        asked.expect("it answers")
    }

    fn spent(cap: CapOn, limit: u64, spent: u64) -> BudgetDecision {
        BudgetDecision::AllowanceSpent { cap, limit, spent }
    }

    #[tokio::test]
    async fn each_part_of_the_work_is_held_to_its_own_limit_and_to_the_whole_s() {
        let mut app = ActonApp::launch_async().await;
        let accountant =
            spawn_with_ledger(&mut app, claude_pricing(), None, None, SpendCarried::new()).await;
        let project = may_use(&accountant, "shop", dollars(1.0)).await;
        let one = may_use(&accountant, "one", dollars(0.6)).await;
        let two = may_use(&accountant, "two", Allowance::default()).await;
        let (in_one, in_two) = (under(&[&one, &project]), under(&[&two, &project]));

        // Two of a task's don't fit beside each other. One of each does.
        let first = asks(&accountant, request("a"), &in_one).await;
        assert_eq!(first, BudgetDecision::Allowed);
        let second = asks(&accountant, request("b"), &in_one).await;
        assert!(matches!(
            second,
            BudgetDecision::OthersOnTheirWay(taken)
                if taken.cap == CapOn::AllowanceDollars("one".to_string())
        ));
        let other = asks(&accountant, request("c"), &in_two).await;
        assert_eq!(other, BudgetDecision::Allowed);
        // The next is too much for the project, and nobody else minds.
        let third = waits_under(&accountant, request("d"), in_two.clone()).await;
        let elsewhere = asks(&accountant, request("e"), &Under::default()).await;
        assert_eq!(elsewhere, BudgetDecision::Allowed);

        // $0.60 is all that the task may use. The project has $0.40 left.
        used(&accountant, &in_one, 200_000).await;
        is_over(&accountant, "a").await;
        is_over(&accountant, "c").await;
        assert_eq!(third.await.unwrap(), Ok(BudgetDecision::Allowed));
        assert_eq!(
            asks(&accountant, request("f"), &in_one).await,
            spent(CapOn::AllowanceDollars("one".to_string()), 600_000, 600_000)
        );
        assert_eq!(one.used.borrow().microusd, 600_000);
        assert_eq!(two.used.borrow().microusd, 0);
        assert_eq!(project.used.borrow().tokens, 200_000);
        used(&accountant, &in_two, 200_000).await;
        assert_eq!(
            asks(&accountant, request("g"), &in_two).await,
            spent(
                CapOn::AllowanceDollars("shop".to_string()),
                1_000_000,
                1_200_000
            )
        );

        // What it used is handed back, and nobody counts for it any more.
        let close = CloseAllowance { id: two.id.clone() };
        let ended = accountant.ask(close).await.expect("it answers").used;
        let ended = ended.expect("it was open");
        assert_eq!(ended.here.providers["claude"].input_tokens, 200_000);
        assert_eq!(
            asks(&accountant, request("h"), &in_two).await,
            BudgetDecision::AllowanceClosed
        );
        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_limit_that_is_raised_lets_in_what_waits() {
        let mut app = ActonApp::launch_async().await;
        let accountant =
            spawn_with_ledger(&mut app, claude_pricing(), None, None, SpendCarried::new()).await;
        let task = may_use(&accountant, "task", dollars(0.5)).await;
        let in_task = under(&[&task]);
        let first = asks(&accountant, request("a"), &in_task).await;
        assert_eq!(first, BudgetDecision::Allowed);
        let second = waits_under(&accountant, request("b"), in_task.clone()).await;
        let change = |nth, dollars_now, before| ChangeAllowance {
            id: task.id.clone(),
            nth,
            may_use: dollars(dollars_now),
            before,
        };
        accountant.send(change(2, 1.0, None)).await;
        assert_eq!(second.await.unwrap(), Ok(BudgetDecision::Allowed));

        // One that was sent before, and arrives now, changes nothing. What
        // was used elsewhere counts.
        accountant.send(change(1, 0.1, None)).await;
        let elsewhere = SpendCarried::new().with_provider(
            "claude",
            Usage {
                input_tokens: 300_000,
                ..Usage::default()
            },
        );
        accountant.send(change(3, 0.9, Some(elsewhere))).await;
        assert_eq!(
            asks(&accountant, request("c"), &in_task).await,
            spent(
                CapOn::AllowanceDollars("task".to_string()),
                900_000,
                900_000
            )
        );
        app.shutdown_all().await.unwrap();
    }

    #[test]
    fn a_price_that_changes_counts_for_what_was_used_before() {
        let mut accountant = CostAccountant {
            pricing: claude_pricing(),
            output_limits: limits(),
            ..CostAccountant::default()
        };
        let open = |may_use| OpenAllowance {
            name: "task".to_string(),
            may_use,
            before: SpendCarried::new(),
        };
        let task = open(dollars(1.0));
        let task = accountant.allowances.open(&task, &accountant.pricing);
        let mut in_task = under(&[&task]);
        let more = report("claude", "sonnet", 100_000, 0);
        accountant.allowances.count(&more, &in_task.allowances);
        let decides = |accountant: &mut CostAccountant, under: &Under| {
            accountant.reserve(&request_named("a"), under, 0).0
        };
        assert_eq!(decides(&mut accountant, &in_task), BudgetDecision::Allowed);

        let dear = ModelPricing::from_dollars_per_mtok(10.0, 15.0);
        accountant.pricing.insert("claude", dear);
        accountant.due_with(Vec::new());
        assert_eq!(task.used.borrow().microusd, 1_000_000);
        assert!(matches!(
            decides(&mut accountant, &in_task),
            BudgetDecision::AllowanceSpent { .. }
        ));

        // Without a price dollars can't be counted, except on this machine,
        // where there are none, and where tokens are counted too.
        accountant.pricing.remove("claude");
        assert_eq!(
            decides(&mut accountant, &in_task),
            BudgetDecision::AllowanceNeedsPrice {
                allowance: "task".to_string(),
                provider: "claude".to_string(),
            }
        );
        in_task.is_here = true;
        assert_eq!(decides(&mut accountant, &in_task), BudgetDecision::Allowed);
        let both = open(Allowance {
            tokens: Some(1_000_000),
            ..dollars(1.0)
        });
        let both = accountant.allowances.open(&both, &accountant.pricing);
        let in_both = under(&[&both]);
        assert_eq!(decides(&mut accountant, &in_both), BudgetDecision::Allowed);
    }

    #[tokio::test]
    async fn with_a_ledger_parts_of_the_work_have_limits_in_tokens_too() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut accountant = reserving(&mut app, &dir.path().join("spend.db"), 100.0).await;
        let open = OpenAllowance {
            name: "task".to_string(),
            may_use: Allowance {
                microusd: None,
                tokens: Some(200_000),
            },
            before: SpendCarried::new(),
        };
        let task = accountant.allowances.open(&open, &accountant.pricing);
        let in_task = under(&[&task]);
        // The file keeps no tokens where no cap of its own counts them.
        let (first, hold) = accountant.reserve(&request("a"), &in_task, 0);
        assert_eq!(first, BudgetDecision::Allowed);
        assert_eq!(hold.unwrap().bound_tokens, 0);
        assert!(matches!(
            accountant.reserve(&request("b"), &in_task, 0).0,
            BudgetDecision::OthersOnTheirWay(taken)
                if (taken.on_their_way, taken.request) == (110_000, 110_000)
        ));
        let elsewhere = accountant.reserve(&request("c"), &Under::default(), 0);
        assert_eq!(elsewhere.0, BudgetDecision::Allowed);
        accountant.over("a");
        let again = accountant.reserve(&request("b"), &in_task, 0);
        assert_eq!(again.0, BudgetDecision::Allowed);
        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_request_that_asks_first_does_not_pass_those_that_wait() {
        let mut app = ActonApp::launch_async().await;
        let budget = crate::accounting::Budget::usd(0.65).provider("other", 1.0);
        let accountant = without_a_ledger(&mut app, budget).await;
        let first = accountant
            .ask(ReserveIfRoom(request("a"), Under::default()))
            .await;
        assert_eq!(first, Ok(BudgetDecision::Allowed));
        let large = waits(&accountant, request("b")).await;

        // It would fit beside the first, and there is somebody before it.
        let small = accountant
            .ask(ReserveIfRoom(request_named("c"), Under::default()))
            .await;
        assert!(matches!(small, Ok(BudgetDecision::OthersOnTheirWay(_))));
        assert_eq!(queued(&accountant).await, ["b"], "asking takes no place");

        is_over(&accountant, "a").await;
        assert_eq!(large.await.unwrap(), Ok(BudgetDecision::Allowed));
        let small = accountant
            .ask(ReserveIfRoom(request_named("c"), Under::default()))
            .await;
        assert_eq!(small, Ok(BudgetDecision::Allowed));
        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_request_under_another_cap_does_not_wait_behind() {
        let mut app = ActonApp::launch_async().await;
        let budget = crate::accounting::Budget::usd(10.0)
            .provider("claude", 0.5)
            .provider("other", 0.5);
        let accountant = without_a_ledger(&mut app, budget).await;
        let first = accountant.ask(request("a")).await;
        assert_eq!(first, Ok(BudgetDecision::Allowed));
        let waiting = waits(&accountant, request("b")).await;

        let elsewhere = ReserveBudget {
            provider: "other".to_owned(),
            ..request("c")
        };
        let decision = accountant
            .ask(ReserveInTurn(elsewhere, Under::default()))
            .await;

        assert_eq!(decision, Ok(BudgetDecision::Allowed));
        assert!(!waiting.is_finished());
        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_request_that_waits_is_refused_once_the_cap_is_reached() {
        let mut app = ActonApp::launch_async().await;
        let accountant = without_a_ledger(&mut app, crate::accounting::Budget::usd(0.5)).await;
        let used = report("claude", "sonnet", 200_000, 0);
        let first = request(&used.correlation_id.to_string());
        assert_eq!(accountant.ask(first).await, Ok(BudgetDecision::Allowed));
        let waiting = waits(&accountant, request("b")).await;

        accountant.send(used).await;

        assert!(matches!(
            waiting.await.unwrap(),
            Ok(BudgetDecision::Denied { .. })
        ));
        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_request_that_is_given_up_leaves_the_queue() {
        let mut app = ActonApp::launch_async().await;
        let accountant = without_a_ledger(&mut app, crate::accounting::Budget::usd(0.65)).await;
        let first = accountant.ask(request("a")).await;
        assert_eq!(first, Ok(BudgetDecision::Allowed));
        let given_up = waits(&accountant, request("b")).await;
        let behind = waits(&accountant, request_named("c")).await;

        let key = "b".to_owned();
        accountant.send(ReleaseBudget { key }).await;

        assert_eq!(given_up.await.unwrap(), Err(AskError::NoReply));
        // What it held back can go now.
        assert_eq!(behind.await.unwrap(), Ok(BudgetDecision::Allowed));
        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_request_that_waits_hears_that_the_books_closed() {
        let mut app = ActonApp::launch_async().await;
        let accountant = without_a_ledger(&mut app, crate::accounting::Budget::usd(0.5)).await;
        let first = accountant.ask(request("a")).await;
        assert_eq!(first, Ok(BudgetDecision::Allowed));
        let waiting = waits(&accountant, request("b")).await;

        app.shutdown_all().await.unwrap();

        assert_eq!(waiting.await.unwrap(), Err(AskError::NoReply));
    }

    // -------------------------------------------------------------------
    // Waiting for room, with a ledger
    // -------------------------------------------------------------------

    /// An accountant whose ledger is at `path`, held to `budget`, and the
    /// journal that writes for it.
    async fn on_file(
        runtime: &mut ActorRuntime,
        path: &Path,
        budget: crate::accounting::Budget,
    ) -> (ActorHandle, ActorHandle) {
        let mut pricing = claude_pricing();
        pricing.insert("other", ModelPricing::from_dollars_per_mtok(3.0, 15.0));
        let ledger = ledger_at(runtime, path, &pricing, false).await;
        let journal = ledger.journal.clone();
        let budget = budget.to_config().expect("a valid budget");
        let (budget, ledger) = (Some(budget), Some(ledger));
        let carried = SpendCarried::default();
        let accountant = spawn_with_ledger(runtime, pricing, budget, ledger, carried).await;
        (accountant, journal)
    }

    /// The keys of the holds in the file, read through a connection of its
    /// own, as a process that starts after a kill would.
    async fn held_on_disk(path: &Path) -> Vec<String> {
        let database = libsql::Builder::new_local(path).build().await.unwrap();
        let connection = database.connect().unwrap();
        let mut rows = connection
            .query("SELECT key FROM holds ORDER BY key", ())
            .await
            .unwrap();
        let mut keys = Vec::new();
        while let Some(row) = rows.next().await.unwrap() {
            keys.push(row.get::<String>(0).unwrap());
        }
        keys
    }

    async fn ends(accountant: &ActorHandle, id: &CorrelationId, outcome: RoundOutcome) {
        let correlation_id = id.clone();
        accountant
            .send(RoundSettled {
                correlation_id,
                outcome,
            })
            .await;
    }

    #[tokio::test]
    async fn requests_on_a_ledger_wait_in_turn_and_are_on_disk_before_they_go() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;
        let budget = crate::accounting::Budget::usd(0.65);
        let (accountant, journal) = on_file(&mut app, &path, budget).await;
        let first = CorrelationId::new();
        let asked = accountant.ask(ReserveInTurn(request(&first.to_string()), Under::default()));
        assert_eq!(asked.await, Ok(BudgetDecision::Allowed));

        let large = waits(&accountant, request("b")).await;
        // It would fit beside the first, and doesn't pass the large one.
        let small = waits(&accountant, request_named("c")).await;
        let asks = accountant
            .ask(ReserveIfRoom(request_named("d"), Under::default()))
            .await;
        assert!(matches!(asks, Ok(BudgetDecision::OthersOnTheirWay(_))));
        assert_eq!(queued(&accountant).await, ["b", "c"]);
        // The file knows only what may have been sent.
        assert_eq!(held_on_disk(&path).await, [first.to_string()]);

        ends(&accountant, &first, RoundOutcome::NotServed).await;
        assert_eq!(large.await.unwrap(), Ok(BudgetDecision::Allowed));
        assert!(held_on_disk(&path).await.contains(&"b".to_owned()));
        assert_eq!(small.await.unwrap(), Ok(BudgetDecision::Allowed));
        assert_eq!(held_on_disk(&path).await, ["b", "c"]);
        stop_in_order(&app.broker(), &accountant, &journal).await;
        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_request_on_a_ledger_that_does_not_fit_alone_is_refused_and_not_left_waiting() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let budget = crate::accounting::Budget::usd(0.65).provider("other", 0.1);
        let (accountant, _) = on_file(&mut app, &dir.path().join("spend.db"), budget).await;
        let elsewhere = ReserveBudget {
            provider: "other".to_owned(),
            ..request("large")
        };
        for refused in [
            accountant
                .ask(ReserveIfRoom(elsewhere.clone(), Under::default()))
                .await,
            accountant
                .ask(ReserveInTurn(elsewhere, Under::default()))
                .await,
        ] {
            assert!(
                matches!(
                    refused,
                    Ok(BudgetDecision::WouldExceed {
                        limit_microusd: 100_000,
                        committed_microusd: 0,
                        ..
                    })
                ),
                "{refused:?}"
            );
        }

        // One that fits alone waits until so much is spent that it doesn't.
        // The cap itself is not reached.
        let used = report("claude", "sonnet", 200_000, 0);
        let first = request(&used.correlation_id.to_string());
        assert_eq!(accountant.ask(first).await, Ok(BudgetDecision::Allowed));
        let waiting = waits(&accountant, request("b")).await;
        accountant.send(used.clone()).await;
        ends(&accountant, &used.correlation_id, RoundOutcome::Served).await;
        assert_eq!(
            waiting.await.unwrap(),
            Ok(BudgetDecision::WouldExceed {
                scope: BudgetScope::Total,
                limit_microusd: 650_000,
                committed_microusd: 600_000,
                request_microusd: WORST_CASE,
            })
        );
        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn requests_on_a_ledger_wait_for_room_under_a_token_cap() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let budget = crate::accounting::Budget::for_provider_tokens("claude", 200_000);
        let (accountant, _) = on_file(&mut app, &dir.path().join("spend.db"), budget).await;
        let first = CorrelationId::new();
        let asked = accountant.ask(request(&first.to_string())).await;
        assert_eq!(asked, Ok(BudgetDecision::Allowed));

        let asks = accountant
            .ask(ReserveIfRoom(request("b"), Under::default()))
            .await;
        let Ok(BudgetDecision::OthersOnTheirWay(taken)) = asks else {
            panic!("the first is in its way: {asks:?}");
        };
        assert_eq!((taken.on_their_way, taken.request), (110_000, 110_000));

        // The whole hold is charged for a request that was cut short, so
        // there is no room any more.
        let waiting = waits(&accountant, request("b")).await;
        ends(&accountant, &first, RoundOutcome::Unknown).await;
        assert!(matches!(
            waiting.await.unwrap(),
            Ok(BudgetDecision::TokensWouldExceed {
                committed_tokens: 110_000,
                ..
            })
        ));
        app.shutdown_all().await.unwrap();
    }

    /// A request that waits when everything stops was never sent, and what is
    /// next charged from the file doesn't include it.
    #[tokio::test]
    async fn a_request_that_waits_when_a_ledger_closes_leaves_nothing_in_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;
        let budget = crate::accounting::Budget::usd(0.65);
        let (accountant, journal) = on_file(&mut app, &path, budget).await;
        let first = CorrelationId::new();
        let asked = accountant.ask(request(&first.to_string())).await;
        assert_eq!(asked, Ok(BudgetDecision::Allowed));
        let given_up = waits(&accountant, request("b")).await;
        let waiting = waits(&accountant, request("c")).await;
        let key = "b".to_owned();
        accountant.send(ReleaseBudget { key }).await;
        assert_eq!(given_up.await.unwrap(), Err(AskError::NoReply));

        // The first ends just before, so there would be room for the other.
        ends(&accountant, &first, RoundOutcome::NotServed).await;
        stop_in_order(&app.broker(), &accountant, &journal).await;
        let answer = waiting.await.unwrap();
        app.shutdown_all().await.unwrap();

        let reopened = SpendJournal::open(&path).await.unwrap();
        let charged: Vec<_> = reopened.records.iter().map(|record| &*record.key).collect();
        match answer {
            Err(AskError::NoReply) => assert!(charged.is_empty(), "{charged:?}"),
            // The hold was on disk in time, and so it could have been sent.
            Ok(BudgetDecision::Allowed) => assert_eq!(charged, ["c"]),
            other => panic!("{other:?}"),
        }
    }

    #[tokio::test]
    async fn holds_that_nobody_was_told_of_are_taken_back_at_the_end() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut books = reserving(&mut app, &dir.path().join("spend.db"), 1.0).await;
        let asker = || book_keeper(&books).create_envelope(None);
        let (one, other) = (asker(), asker());

        // The first hold is with the journal, the second still queued.
        let due = books.answer_in_turn(&request("a"), &Under::default(), one, 0);
        assert!(due.batch.is_some() && due.answers.is_empty());
        let due = books.answer_in_turn(&request("b"), &Under::default(), other, 0);
        assert!(due.batch.is_none() && due.answers.is_empty());

        let mut writes = books.ledger.as_ref().unwrap().last_writes();
        writes.sort_by(|one, other| one.key().cmp(other.key()));
        let taken_back = ["a", "b"].map(|key| JournalWrite::Drop(key.to_owned()));
        assert_eq!(writes, taken_back);
        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn requests_that_wait_are_refused_once_the_ledger_cannot_be_written() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = ActonApp::launch_async().await;
        let mut books = reserving(&mut app, &dir.path().join("spend.db"), 0.5).await;
        let asker = || book_keeper(&books).create_envelope(None);
        let askers = [asker(), asker(), asker()];
        for (key, asker) in ["a", "b", "c"].into_iter().zip(askers) {
            let due = books.answer_in_turn(&request(key), &Under::default(), asker, 0);
            assert!(due.answers.is_empty(), "{key} has no answer yet");
        }
        assert_eq!(books.waiting.len(), 2);

        books.ledger.as_mut().unwrap().failure = Some("the disk is full".to_owned());
        let due = books.due(None, 0);

        assert_eq!(due.answers.len(), 2);
        for (_, decision) in due.answers {
            assert!(matches!(decision, BudgetDecision::LedgerUnavailable { .. }));
        }
        assert!(books.waiting.is_empty());
        app.shutdown_all().await.unwrap();
    }

    fn book_keeper(accountant: &CostAccountant) -> &ActorHandle {
        &accountant.ledger.as_ref().unwrap().journal
    }

    #[tokio::test]
    async fn an_allowed_request_already_has_its_hold_in_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;
        let ledger = ledger_at(&mut app, &path, &claude_pricing(), false).await;
        let budget = crate::accounting::Budget::usd(1.0).to_config().unwrap();
        let accountant = spawn_with_ledger(
            &mut app,
            claude_pricing(),
            Some(budget),
            Some(ledger),
            SpendCarried::default(),
        )
        .await;

        let decision = accountant.ask(request("a")).await.unwrap();
        assert_eq!(decision, BudgetDecision::Allowed);

        // Read through a second connection, as a process starting after a
        // kill would: the hold is there the moment the answer is.
        {
            let database = libsql::Builder::new_local(&path).build().await.unwrap();
            let mut rows = database
                .connect()
                .unwrap()
                .query("SELECT key, bound_microusd FROM holds", ())
                .await
                .unwrap();
            let row = rows.next().await.unwrap().expect("one hold");
            assert_eq!(row.get::<String>(0).unwrap(), "a");
            assert_eq!(
                row.get::<i64>(1).unwrap(),
                i64::try_from(WORST_CASE).unwrap()
            );
        }

        // The process ends without the request reporting back. The next one
        // to open the file counts the hold in full.
        app.shutdown_all().await.unwrap();
        let reopened = SpendJournal::open(&path).await.unwrap();
        assert_eq!(reopened.records.len(), 1);
        assert!(reopened.records[0].unsettled_hold);
        assert_eq!(reopened.records[0].cost_microusd, Some(WORST_CASE));
    }

    #[tokio::test]
    async fn a_released_request_leaves_no_hold_in_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;
        let ledger = ledger_at(&mut app, &path, &claude_pricing(), false).await;
        let budget = crate::accounting::Budget::usd(0.5).to_config().unwrap();
        let accountant = spawn_with_ledger(
            &mut app,
            claude_pricing(),
            Some(budget),
            Some(ledger),
            SpendCarried::default(),
        )
        .await;

        assert_eq!(
            accountant.ask(request("a")).await.unwrap(),
            BudgetDecision::Allowed
        );
        assert!(matches!(
            accountant.ask(request("b")).await.unwrap(),
            BudgetDecision::WouldExceed { .. }
        ));
        accountant
            .send(ReleaseBudget {
                key: "a".to_owned(),
            })
            .await;
        assert_eq!(
            accountant.ask(request("b")).await.unwrap(),
            BudgetDecision::Allowed
        );
        accountant
            .send(ReleaseBudget {
                key: "b".to_owned(),
            })
            .await;
        // Mailboxes are first in, first out: this answer comes after the
        // release before it was handled.
        accountant.ask(GetUsage).await.unwrap();
        app.shutdown_all().await.unwrap();

        let reopened = SpendJournal::open(&path).await.unwrap();
        assert!(reopened.records.is_empty(), "{:?}", reopened.records);
    }

    #[tokio::test]
    async fn a_hold_that_cannot_be_written_refuses_the_request() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;
        let ledger = ledger_at(&mut app, &path, &claude_pricing(), true).await;
        let budget = crate::accounting::Budget::usd(1.0).to_config().unwrap();
        let accountant = spawn_with_ledger(
            &mut app,
            claude_pricing(),
            Some(budget),
            Some(ledger),
            SpendCarried::default(),
        )
        .await;

        let decision = accountant.ask(request("a")).await.unwrap();

        assert!(
            matches!(decision, BudgetDecision::LedgerUnavailable { .. }),
            "{decision:?}"
        );
        app.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_caller_that_leaves_before_dispatch_gives_its_hold_back() {
        use crate::messages::{LLMRequest, Message};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;
        let ledger = ledger_at(&mut app, &path, &claude_pricing(), false).await;
        // Room for one request's $0.15 of output and not for two.
        let budget = crate::accounting::Budget::usd(0.2).to_config().unwrap();
        let accountant = spawn_with_ledger(
            &mut app,
            claude_pricing(),
            Some(budget),
            Some(ledger),
            SpendCarried::default(),
        )
        .await;
        let request = || LLMRequest {
            correlation_id: CorrelationId::new(),
            agent_id: AgentId::new(),
            messages: vec![Message::user("hi")],
            tools: None,
            sampling: None,
            tool_choice: None,
            max_tokens: None,
            own_call_ids: false,
            context_window: None,
        };
        let books = Books {
            accountant: accountant.clone(),
            relay: None,
            allowances: Arc::default(),
            roster: RosterView::new(tokio::sync::watch::channel(Arc::default()).1),
        };

        let hold = crate::prompt::reserve_budget(&books, "claude", "sonnet", &request(), None)
            .await
            .expect("the first request fits");
        let refused = crate::prompt::reserve_budget(&books, "claude", "sonnet", &request(), None)
            .await
            .err()
            .expect("a second does not fit beside it");
        assert!(refused.is_budget_exceeded());

        // The caller is stopped before the request is handed to a provider.
        drop(hold);

        let mut again = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                match crate::prompt::reserve_budget(&books, "claude", "sonnet", &request(), None)
                    .await
                {
                    Ok(hold) => return hold,
                    Err(_) => tokio::task::yield_now().await,
                }
            }
        })
        .await
        .expect("the hold was never given back");

        // Handed to a provider, the hold is the provider's to settle.
        again.handed_over();
        assert!(matches!(
            accountant.ask(request_named("after")).await.unwrap(),
            BudgetDecision::WouldExceed { .. }
        ));
        app.shutdown_all().await.unwrap();
    }

    fn request_named(key: &str) -> ReserveBudget {
        ReserveBudget {
            input_tokens: 1,
            ..request(key)
        }
    }

    /// Reserves and settles `rounds` requests from each of `callers` tasks
    /// at once, and returns how many requests were settled as a cost.
    ///
    /// Every third request ends without being served, so its hold is
    /// dropped; the others end unknown and are charged.
    async fn burst(accountant: &ActorHandle, callers: usize, rounds: usize) -> usize {
        let tasks: Vec<_> = (0..callers)
            .map(|caller| {
                let accountant = accountant.clone();
                tokio::spawn(async move {
                    let mut charged = 0;
                    for round in 0..rounds {
                        let id = CorrelationId::new();
                        let decision = accountant
                            .ask(request_named(&id.to_string()))
                            .await
                            .expect("the accountant answers");
                        assert_eq!(decision, BudgetDecision::Allowed);
                        let outcome = if (caller + round) % 3 == 0 {
                            RoundOutcome::NotServed
                        } else {
                            charged += 1;
                            RoundOutcome::Unknown
                        };
                        accountant
                            .send(RoundSettled {
                                correlation_id: id,
                                outcome,
                            })
                            .await;
                    }
                    charged
                })
            })
            .collect();
        let mut charged = 0;
        for task in tasks {
            charged += task.await.expect("no caller panicked");
        }
        charged
    }

    /// Far more requests at once than either mailbox holds. Before the
    /// accountant sent one batch at a time, it and the journal could each
    /// end up waiting for room in the other's mailbox, and neither answered
    /// again.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn fifteen_hundred_requests_at_once_are_all_answered_and_all_stored() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;
        let ledger = ledger_at(&mut app, &path, &claude_pricing(), false).await;
        let journal = ledger.journal.clone();
        let budget = crate::accounting::Budget::usd(100_000.0)
            .to_config()
            .unwrap();
        let accountant = spawn_with_ledger(
            &mut app,
            claude_pricing(),
            Some(budget),
            Some(ledger),
            SpendCarried::default(),
        )
        .await;

        let charged = tokio::time::timeout(
            std::time::Duration::from_secs(120),
            burst(&accountant, 1_500, 2),
        )
        .await
        .expect("the accountant and the journal stopped answering");

        // Nothing was dropped on the way to the file: stopping sends what is
        // still queued, and the file then holds one record for each request
        // that was charged. A lost settlement would leave a hold, which
        // opening the file turns into one record too many.
        stop_in_order(&app.broker(), &accountant, &journal).await;
        app.shutdown_all().await.unwrap();
        let reopened = SpendJournal::open(&path).await.unwrap();
        assert_eq!(charged, 2_000);
        assert_eq!(reopened.records.len(), charged);
    }

    /// Settlements still in the accountant's mailbox when the runtime stops
    /// must reach the file. Stopped side by side with the accountant, the
    /// journal saw an empty mailbox and was gone before the accountant had
    /// sent it all but the first of them: 199 of these 200 holds were left.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn settlements_handled_while_stopping_still_reach_the_file() {
        const REQUESTS: usize = 200;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut app = ActonApp::launch_async().await;
        let ledger = ledger_at(&mut app, &path, &claude_pricing(), false).await;
        let journal = ledger.journal.clone();
        let budget = crate::accounting::Budget::usd(100_000.0)
            .to_config()
            .unwrap();
        let accountant = spawn_with_ledger(
            &mut app,
            claude_pricing(),
            Some(budget),
            Some(ledger),
            SpendCarried::default(),
        )
        .await;

        let mut sent = Vec::new();
        for _ in 0..REQUESTS {
            let id = CorrelationId::new();
            let decision = accountant.ask(request_named(&id.to_string())).await;
            assert_eq!(decision.unwrap(), BudgetDecision::Allowed);
            sent.push(id);
        }
        // Every request ends at once without having been served, and the
        // runtime stops straight after.
        for correlation_id in sent {
            accountant
                .send(RoundSettled {
                    correlation_id,
                    outcome: RoundOutcome::NotServed,
                })
                .await;
        }
        stop_in_order(&app.broker(), &accountant, &journal).await;
        app.shutdown_all().await.unwrap();

        // Nothing was spent, so the file holds nothing. A settlement that
        // did not reach it would have left its hold there, and opening the
        // file counts an abandoned hold as a charge.
        let reopened = SpendJournal::open(&path).await.unwrap();
        assert_eq!(
            reopened.records.len(),
            0,
            "{} holds were left",
            reopened.records.len()
        );
    }

    #[test]
    fn writes_decided_while_the_journal_is_busy_go_out_together_and_in_order() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let mut app = ActonApp::launch_async().await;
            let mut ledger = ledger_at(
                &mut app,
                &dir.path().join("spend.db"),
                &claude_pricing(),
                false,
            )
            .await;
            let drop_of = |key: &str| Some(JournalWrite::Drop(key.to_owned()));

            let (_, first) = ledger
                .dispatch(drop_of("a"))
                .expect("nothing is outstanding");
            assert_eq!(first.writes, [JournalWrite::Drop("a".to_owned())]);

            // The journal has not answered, so these wait.
            assert!(ledger.dispatch(drop_of("b")).is_none());
            assert!(ledger.dispatch(drop_of("c")).is_none());
            assert!(ledger.dispatch(None).is_none());

            // The answer arrives.
            ledger.awaiting_journal = false;
            let (_, second) = ledger.dispatch(None).expect("two writes are queued");
            assert_eq!(
                second.writes,
                [
                    JournalWrite::Drop("b".to_owned()),
                    JournalWrite::Drop("c".to_owned())
                ]
            );
            assert!(ledger.dispatch(None).is_none(), "nothing is left to send");
            app.shutdown_all().await.unwrap();
        });
    }
}
