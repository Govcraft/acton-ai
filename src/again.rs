//! Running a turn of a conversation again, several times, beside it.
//!
//! One answer is an anecdote. [`RunsAgain`] runs a recorded turn as often
//! as asked and says how often it went the same way. It decides what may
//! run and what needs a yes; a front end shows a [`RunPlan`], asks its
//! person, and starts it.
//!
//! 1. [`PlanRuns`] is answered with a [`RunPlan`]: what the runs are given,
//!    what they are not, how their tools are ruled on, and
//!    [`needs_yes`](RunPlan::needs_yes), what the person has to agree to.
//! 2. [`StartRuns`] starts that plan. It is refused until every reason in
//!    `needs_yes` is agreed to. A plan starts once.
//! 3. Each run is reported as a [`RunFinished`], and all of them with one
//!    [`RunsFinished`]. [`StopRuns`] ends them early.
//!
//! A run must not disturb the conversation it is made beside, so each has
//! a runtime of its own:
//!
//! - It works on its own copy of the files: a separate clone of the
//!   workspace's git repository with no remote, removed when the run ends.
//!   A workspace that is not in a git repository, or that git ignores, has
//!   no copy; its runs work in place, and every call that could change something is refused.
//! - It starts no MCP server and no skill. Those act outside the copy, so
//!   five runs would do a real thing five times.
//! - It has no session, no project memory and nobody to ask. Commands and
//!   file tools run unasked only in a copy, and only where a test write
//!   showed that the run's own sandbox refuses a write in the person's real
//!   folder. A sandbox that is only configured proves nothing: on some
//!   systems it confines no process. Anywhere else a call that could change
//!   something is refused unless the tool policy's allowlist names it.
//! - The sandbox does not confine the network. `web_fetch` can post to any
//!   address, so it is never run unasked, and a command that runs unasked
//!   can still reach the network. That is why such runs
//!   [need a yes](NeedsYes::UnaskedCommands).
//! - It is sent what the turn was sent: the system prompt, the sampling
//!   settings and the limit on tool rounds come from the turn's record.
//!   What the record lacks is [named](RunPlan::not_on_record).
//! - It asks the model that the turn asked, where that was. When the runtime
//!   has no such provider any more, the plan says whom it asks instead, and
//!   that [needs a yes](NeedsYes::GoesElsewhere). No other provider or model
//!   stands in when the one in the plan cannot answer: the run then did not
//!   finish.
//! - Its spend goes on the books of the runtime it is made beside
//!   ([`spend_on`](crate::facade::ActonAIBuilder::spend_on)), so one cap
//!   holds for the conversation and every run together.
//!
//! A turn can also be run as a chat is set now, to see whether another
//! model, prompt or effort does better: [`PlanTurn::compared_with`] takes
//! what an open chat [says](crate::session::next::NextIsSentWith) its next
//! question is sent with. There are then as many runs of each set, one of
//! the one after one of the other. [`RunPlan::compared`] says how the second
//! set differs, a yes covers both, and [`RunsFinished::change`] says how far
//! the pass rates are apart and whether so few runs show a difference at
//! all. What a run can't have, such as a skill or an MCP server, neither set
//! has. Facts are those in the chat's prompt: a change to the project's
//! memory that the model was told of since is not in it.
//!
//! ```rust,ignore
//! use acton_ai::again::{PlanTurn, RunsAgain, RunsConfig, StartRuns};
//!
//! // `records` and `cases` are the handles of `TurnRecords` and `Cases`.
//! let how = RunsConfig::new(data.join("again"), config).reading(&records, &cases);
//! let again = RunsAgain::start(&ai, how).await;
//! let plan = again
//!     .ask(PlanTurn::last(conversation).times(5))
//!     .await?
//!     .result?;
//! // Show the plan, and ask the person about each of `plan.needs_yes`.
//! let start = StartRuns::new(plan.batch.clone(), &screen).agreeing_to(agreed);
//! again.ask(start).await?.result?;
//! // `screen` now hears each `RunFinished`, then one `RunsFinished`.
//! ```

pub(crate) mod bench;
mod cases_file;
mod compared;
mod error;
pub(crate) mod files;
pub mod follow;
pub(crate) mod kept;
mod launch;
mod plan;
pub(crate) mod rate;
mod runs;
mod sent;
mod whom;

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::runtime::sync::CancellationToken;
use acton_reactive::prelude::*;

use crate::case::{CheckFailure, Expect, ReadCheck};
use crate::config::ActonAIConfig;
use crate::facade::{ActonAI, ActonAIBuilder};
use crate::memory::SessionDeleted;
use crate::messages::Usage;
use crate::providers::ProviderLocation;
use crate::record::shelf::{self, OpenMark};
use crate::record::{ReadRecord, RecordsErrorKind, RunRecord, StoredRecord};
use crate::types::{BatchId, ConversationId, TurnId};

pub use cases_file::CasesFile;
pub use compared::{Compared, Difference, PromptChange};
pub use error::{AgainError, AgainErrorKind};
pub use files::WhyNoCopy;
pub use rate::{Doubt, PassRate, RateChange};
pub use sent::{PromptFrom, PromptPart, SentWith};
pub use whom::TurnAsked;

/// The most runs one plan can hold.
pub const MOST_RUNS: usize = 20;

/// How many runs [`PlanTurn`] plans unless it says otherwise.
pub const USUAL_RUNS: usize = 3;

/// What an application adds to the builder of each run's runtime.
type Adds = dyn Fn(ActonAIBuilder) -> ActonAIBuilder + Send + Sync;

/// What the runs are launched from, and where their records go.
#[derive(Clone)]
#[must_use]
pub struct RunsConfig {
    folder: PathBuf,
    config: ActonAIConfig,
    file: Option<PathBuf>,
    adds: Option<Arc<Adds>>,
    limit_mb: Option<u64>,
    reads: Option<Reads>,
}

/// Who knows the turns that [`PlanTurn`] names.
#[derive(Debug, Clone)]
struct Reads {
    records: ActorHandle,
    cases: ActorHandle,
}

impl RunsConfig {
    /// Runs launched from `config`, the configuration the conversation's
    /// runtime was launched from. Their records go under `folder`, in
    /// `<conversation>/<turn>/<batch>/records`.
    pub fn new(folder: impl Into<PathBuf>, config: ActonAIConfig) -> Self {
        Self {
            folder: folder.into(),
            config,
            file: None,
            adds: None,
            limit_mb: None,
            reads: None,
        }
    }

    /// Reads the turns that [`PlanTurn`] names from `records` and their
    /// checks from `cases`: the handles that
    /// [`TurnRecords::start`](crate::record::TurnRecords::start) and
    /// [`Cases::start`](crate::case::Cases::start) returned.
    pub fn reading(mut self, records: &ActorHandle, cases: &ActorHandle) -> Self {
        self.reads = Some(Reads {
            records: records.clone(),
            cases: cases.clone(),
        });
        self
    }

    /// Removes the oldest batches once the records of all runs together take
    /// more than this, in MiB. 0 is no limit, which is what there is without
    /// this. It is looked at as each batch ends, and neither that batch nor
    /// one that still runs is removed.
    pub const fn with_limit_mb(mut self, limit_mb: u64) -> Self {
        self.limit_mb = if limit_mb == 0 { None } else { Some(limit_mb) };
        self
    }

    /// Names the file the configuration was read from. The runs' records
    /// say so.
    pub fn config_file(mut self, file: impl Into<PathBuf>) -> Self {
        self.file = Some(file.into());
        self
    }

    /// Adds to the builder of each run's runtime what the configuration
    /// cannot hold, such as a model client of the application's own.
    ///
    /// It is called first, so what keeps a run apart is set after it. A
    /// tool added here runs in every run: the test write says nothing about
    /// what it reaches.
    pub fn building<F>(mut self, adds: F) -> Self
    where
        F: Fn(ActonAIBuilder) -> ActonAIBuilder + Send + Sync + 'static,
    {
        self.adds = Some(Arc::new(adds));
        self
    }
}

// Not derived: the configuration holds the providers' keys.
impl fmt::Debug for RunsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunsConfig")
            .field("folder", &self.folder)
            .field("file", &self.file)
            .field("adds", &self.adds.is_some())
            .finish_non_exhaustive()
    }
}

/// Asks what running a turn again would do. Answered with [`RunsPlanned`].
///
/// Nothing is sent to a model. Where commands could run unasked, one copy
/// of the files is made and a test write tried in it. A newer plan for the
/// same conversation takes the place of one that was not started.
#[acton_message]
#[non_exhaustive]
pub struct PlanRuns {
    /// The conversation the turn is of.
    pub conversation: ConversationId,
    /// The turn.
    pub turn: TurnId,
    /// Its record.
    pub record: Arc<RunRecord>,
    /// The folder the conversation's tools work in.
    pub workspace: PathBuf,
    /// How many runs to make, from 1 to [`MOST_RUNS`].
    pub times: usize,
    /// What each answer is held to. Without a check there is no pass or
    /// fail, only the answers to compare.
    pub expect: Option<Expect>,
    /// The system prompt to send when the turn's record holds none.
    pub system: Option<String>,
    /// What a second set of runs is sent the turn with.
    pub compared: Option<SentWith>,
}

impl PlanRuns {
    /// Plans `times` runs of the turn that `record` is of, without a check.
    #[must_use]
    pub fn new(
        conversation: ConversationId,
        turn: TurnId,
        record: Arc<RunRecord>,
        workspace: impl Into<PathBuf>,
        times: usize,
    ) -> Self {
        Self {
            conversation,
            turn,
            record,
            workspace: workspace.into(),
            times,
            expect: None,
            system: None,
            compared: None,
        }
    }

    /// Holds each answer to `expect`.
    #[must_use]
    pub fn checking(mut self, expect: Option<Expect>) -> Self {
        self.expect = expect;
        self
    }

    /// Sends `system` when the turn's record holds no system prompt.
    #[must_use]
    pub fn system_if_missing(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }

    /// Runs the turn as often again as a chat is set now, which `now` says,
    /// beside the runs as recorded. Each set then has at most half of
    /// [`MOST_RUNS`]. See [`RunPlan::compared`].
    #[must_use]
    pub fn compared_with(mut self, now: SentWith) -> Self {
        self.compared = Some(now);
        self
    }
}

impl Request for PlanRuns {
    type Response = RunsPlanned;
}

/// Asks what running a recorded turn again would do. Answered with
/// [`RunsPlanned`], as [`PlanRuns`] is.
///
/// The turn's record, the folder its tools worked in and its check are read
/// from the actors that [`RunsConfig::reading`] named. The check is the one
/// proposed or kept for the turn last. When it is another one by the time
/// the runs are to start, they do not
/// ([`AgainErrorKind::CheckChanged`]).
#[acton_message]
#[non_exhaustive]
pub struct PlanTurn {
    /// The conversation the turn is of.
    pub conversation: ConversationId,
    /// The turn. `None` for the last one on record.
    pub turn: Option<TurnId>,
    /// How many runs to make, from 1 to [`MOST_RUNS`].
    pub times: usize,
    /// The system prompt to send when the turn's record holds none.
    pub system: Option<String>,
    /// What a second set of runs is sent the turn with.
    pub compared: Option<SentWith>,
}

impl PlanTurn {
    /// Plans [`USUAL_RUNS`] runs of the conversation's last recorded turn.
    #[must_use]
    pub const fn last(conversation: ConversationId) -> Self {
        Self {
            conversation,
            turn: None,
            times: USUAL_RUNS,
            system: None,
            compared: None,
        }
    }

    /// Plans [`USUAL_RUNS`] runs of `turn`.
    #[must_use]
    pub const fn of(conversation: ConversationId, turn: TurnId) -> Self {
        Self {
            conversation,
            turn: Some(turn),
            times: USUAL_RUNS,
            system: None,
            compared: None,
        }
    }

    /// Plans this many runs, from 1 to [`MOST_RUNS`].
    #[must_use]
    pub const fn times(mut self, times: usize) -> Self {
        self.times = times;
        self
    }

    /// Sends `system` when the turn's record holds no system prompt.
    #[must_use]
    pub fn system_if_missing(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }

    /// Runs the turn as often again as a chat is set now, which `now` says,
    /// beside the runs as recorded. Each set then has at most half of
    /// [`MOST_RUNS`]. See [`RunPlan::compared`].
    #[must_use]
    pub fn compared_with(mut self, now: SentWith) -> Self {
        self.compared = Some(now);
        self
    }
}

impl Request for PlanTurn {
    type Response = RunsPlanned;
}

/// The answer to [`PlanRuns`] and [`PlanTurn`].
#[acton_message]
#[non_exhaustive]
pub struct RunsPlanned {
    /// The conversation the turn is of.
    pub conversation: ConversationId,
    /// What the runs would do, or why there can be none.
    pub result: Result<RunPlan, AgainError>,
}

/// What running a turn again would do, for a front end to show before it
/// starts the runs.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RunPlan {
    /// The runs' own ID, which starts and stops them.
    pub batch: BatchId,
    /// The turn.
    pub turn: TurnId,
    /// How many runs there will be, of each set when the plan
    /// [compares](Self::compared) two.
    pub times: usize,
    /// How many are out at once. A model that is not priced may be on this
    /// machine, where it answers one request at a time.
    pub at_once: usize,
    /// The folder the turn's tools worked in, or the one [`PlanRuns`] was
    /// given.
    pub workspace: PathBuf,
    /// Whether each run has its own copy of the files.
    pub copies: bool,
    /// Why not, when it has none.
    pub no_copy: Option<WhyNoCopy>,
    /// How the runs' tools are ruled on.
    pub tools: ToolsRun,
    /// What the person has to agree to before the runs start. Empty when
    /// they can start at once.
    pub needs_yes: Vec<NeedsYes>,
    /// What each answer is held to.
    pub expect: Option<Expect>,
    /// The provider the runs ask: the one that serves the turn's model where
    /// the turn was sent, or else the one of the same name, or else the
    /// default. Nothing stands in for it.
    pub provider: String,
    /// The model the runs ask.
    pub model: String,
    /// Where the runs send the turn.
    pub location: ProviderLocation,
    /// What the turn itself asked, to be shown beside those when it isn't
    /// the same.
    pub turn_asked: TurnAsked,
    /// The tools the turn called whose answers change from day to day,
    /// which the runs do not have.
    pub live_tools: Vec<String>,
    /// The other tools the turn called that the runs do not have, each once.
    pub left_out: Vec<String>,
    /// The skills the model read for the turn, by name. The runs cannot read
    /// one, neither as recorded nor as set now.
    pub skills: Vec<String>,
    /// How many images the turn was sent, which the runs are not.
    pub images: usize,
    /// What the turn was sent that its record does not hold, so that the
    /// runs may differ from it.
    pub not_on_record: Vec<NotOnRecord>,
    /// Whether a credential in the turn's system prompt was replaced in its
    /// record, so that the runs are sent the replacement.
    pub credential_replaced: bool,
    /// Whether the provider has a price for its tokens.
    pub priced: bool,
    /// What the turn cost, in millionths of a dollar, when it could be
    /// priced.
    pub turn_cost_microusd: Option<u64>,
    /// What is left of the cap on spending, in millionths of a dollar, when
    /// there is one.
    pub left_of_cap_microusd: Option<u64>,
    /// The folder the runs write to: their records are in `records`, and
    /// those of a second set in `now/records`.
    pub folder: PathBuf,
    /// The second set of runs, which are sent the turn as a chat is set now.
    /// `None` unless [they were asked for](PlanTurn::compared_with).
    pub compared: Option<Compared>,
}

impl RunPlan {
    /// How many sets of runs there are.
    const fn sets(&self) -> usize {
        if self.compared.is_some() {
            2
        } else {
            1
        }
    }

    /// How many runs there will be in all.
    #[must_use]
    pub const fn runs(&self) -> usize {
        self.times * self.sets()
    }
}

/// How a run's tools are ruled on, with nobody there to ask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ToolsRun {
    /// Commands and file tools run without asking: the run is on a copy and
    /// its sandbox was shown to refuse a write outside it.
    Unasked,
    /// The tool policy's allowlist decides, as it does for the conversation.
    Allowlist,
    /// The conversation refuses changes, which comes before any list.
    Refused,
    /// A sandbox is configured and was not shown to keep a command's writes
    /// to the copy, so a call that could change something is refused.
    Unproven,
    /// No sandbox, so a call that could change something is refused.
    #[default]
    NoSandbox,
}

/// Something the person has to agree to before runs start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NeedsYes {
    /// The provider is paid for what the runs send and receive.
    Cost,
    /// Commands run with nobody asked, and the conversation asks. They
    /// cannot write to the person's files and can reach the network.
    UnaskedCommands,
    /// The runs send the turn, with the conversation before it, to a service
    /// that the turn was not sent to, or the record doesn't say. It is not
    /// on this machine. [`RunPlan::location`] says where it is.
    GoesElsewhere,
    /// The runs ask another model than the turn did, so they say nothing of
    /// how steady that one is. [`RunPlan::turn_asked`] names it.
    AnotherModel,
}

impl fmt::Display for NeedsYes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Cost => "the model is paid for by use",
            Self::UnaskedCommands => {
                "commands run without asking, and can reach the network from the copies"
            }
            Self::GoesElsewhere => {
                "the conversation goes to a service that this turn did not go to"
            }
            Self::AnotherModel => "another model is asked than the one that answered",
        })
    }
}

/// A part of a turn's request that its record does not hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NotOnRecord {
    /// The system prompt. The runs are sent [`PlanRuns::system`].
    SystemPrompt,
    /// The sampling settings. The runs use the provider's.
    ModelSettings,
    /// The limit on tool rounds. The runs use the configuration's.
    ToolRounds,
}

impl fmt::Display for NotOnRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::SystemPrompt => "what its system prompt was",
            Self::ModelSettings => "which model settings it had",
            Self::ToolRounds => "how many tool rounds it could take",
        })
    }
}

/// Starts the runs of a plan. Answered with [`RunsStarted`].
#[acton_message]
#[non_exhaustive]
pub struct StartRuns {
    /// The plan, by [`RunPlan::batch`].
    pub batch: BatchId,
    /// What the person agreed to. It has to hold every one of the plan's
    /// [`needs_yes`](RunPlan::needs_yes), and whatever came to need a yes
    /// since the plan was made.
    pub agreed: Vec<NeedsYes>,
    /// What the chat's next question would be sent with at this moment, for
    /// a plan that [compares](RunPlan::compared) with that.
    pub set_as: Option<SentWith>,
    /// Who hears each [`RunFinished`], then one [`RunsFinished`].
    pub report_to: ActorHandle,
}

impl StartRuns {
    /// Starts the plan `batch` and reports to `report_to`, with nothing
    /// agreed to.
    #[must_use]
    pub fn new(batch: BatchId, report_to: &ActorHandle) -> Self {
        Self {
            batch,
            agreed: Vec::new(),
            set_as: None,
            report_to: report_to.clone(),
        }
    }

    /// Says what the person agreed to.
    #[must_use]
    pub fn agreeing_to(mut self, agreed: impl IntoIterator<Item = NeedsYes>) -> Self {
        self.agreed.extend(agreed);
        self
    }

    /// Says how the chat is set now. When that isn't what a compared plan
    /// was made with, nothing starts
    /// ([`AgainErrorKind::SetupChanged`]).
    #[must_use]
    pub fn set_as(mut self, now: SentWith) -> Self {
        self.set_as = Some(now);
        self
    }
}

impl Request for StartRuns {
    type Response = RunsStarted;
}

/// The answer to [`StartRuns`]. It comes before the first [`RunFinished`].
#[acton_message]
#[non_exhaustive]
pub struct RunsStarted {
    /// The plan.
    pub batch: BatchId,
    /// Whether the runs started, or why not. A plan refused for want of a
    /// yes can still be started.
    pub result: Result<(), AgainError>,
}

/// Stops the runs of a batch. Runs that are out end as
/// [`RunEnding::Stopped`], and so do those that had not begun. The batch
/// still ends with a [`RunsFinished`].
#[acton_message]
#[non_exhaustive]
pub struct StopRuns {
    /// The batch.
    pub batch: BatchId,
}

impl StopRuns {
    /// Stops the batch `batch`.
    #[must_use]
    pub const fn new(batch: BatchId) -> Self {
        Self { batch }
    }
}

/// One run ended.
#[acton_message]
#[non_exhaustive]
pub struct RunFinished {
    /// The batch it was of.
    pub batch: BatchId,
    /// How it went.
    pub run: Run,
}

/// Every run of a batch ended.
#[acton_message]
#[derive(PartialEq)]
#[non_exhaustive]
pub struct RunsFinished {
    /// The batch.
    pub batch: BatchId,
    /// Every run, in the order of its set and its number. Empty when the runtime went
    /// down under them.
    pub runs: Vec<Run>,
    /// How many of the runs as recorded that answered passed the check.
    /// An answer that the token limit [cut off](Run::cut_off) is left out:
    /// it can miss a check for want of room. `None` without a check, and
    /// when no run answered in full.
    pub rate: Option<PassRate>,
    /// The same of the runs as set now.
    pub rate_now: Option<PassRate>,
    /// From the one rate to the other, when there are both.
    pub change: Option<RateChange>,
    /// The folder the runs wrote to.
    pub folder: PathBuf,
    /// How many records of older runs were removed to keep to the
    /// [limit](RunsConfig::with_limit_mb).
    pub removed: usize,
    /// How many bytes they took.
    pub removed_bytes: u64,
}

impl RunsFinished {
    /// What the runs add up to, of both sets together where there are two.
    #[must_use]
    pub fn tally(&self) -> Tally {
        Self::tally_of(self.runs.iter())
    }

    /// What the runs of `set` add up to.
    #[must_use]
    pub fn tally_in(&self, set: RunSet) -> Tally {
        Self::tally_of(self.runs.iter().filter(|run| run.set == set))
    }

    fn tally_of<'a>(runs: impl Iterator<Item = &'a Run>) -> Tally {
        let mut tally = Tally::default();
        // Set by a run that used tokens and has no price for them.
        let mut unpriced = false;
        let mut starts: HashMap<&str, usize> = HashMap::new();
        for run in runs {
            // Whatever came of it, it was paid for.
            tally.usage += run.usage;
            tally.unreported += usize::from(run.unreported);
            match run.cost_microusd {
                Some(cost) => {
                    let sum = tally.cost_microusd.unwrap_or_default();
                    tally.cost_microusd = Some(sum.saturating_add(cost));
                }
                None => unpriced |= !run.unreported && !run.usage.is_empty(),
            }
            match run.ending {
                RunEnding::Answered | RunEnding::Passed | RunEnding::Failed(_) => {}
                RunEnding::Broke { .. } => {
                    tally.broke += 1;
                    continue;
                }
                RunEnding::Stopped => {
                    tally.stopped += 1;
                    continue;
                }
            }
            tally.answered += 1;
            tally.cut_off += usize::from(run.cut_off);
            if let Some(line) = run.first_line() {
                let alike = starts.entry(line).or_default();
                *alike += 1;
                tally.began_alike = tally.began_alike.max(*alike);
            }
        }
        if unpriced {
            tally.cost_microusd = None;
        }
        tally
    }
}

/// What the runs of a batch add up to: [`RunsFinished::tally`].
///
/// A run that did not finish or was stopped says nothing about the answer,
/// so it is counted apart. What it used was paid for, so it is in the tokens
/// and the cost.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Tally {
    /// How many runs answered, whatever the check said.
    pub answered: usize,
    /// How many of those answers the token limit (`max_tokens`) cut off.
    pub cut_off: usize,
    /// How many did not finish.
    pub broke: usize,
    /// How many were stopped.
    pub stopped: usize,
    /// The most answers that share their first line. Without a check, this
    /// is what can be said of how alike the runs were.
    pub began_alike: usize,
    /// The tokens of every run, however it ended.
    pub usage: Usage,
    /// What they cost, in millionths of a dollar. `None` when one of them
    /// could not be priced, and when none asked a model anything.
    pub cost_microusd: Option<u64>,
    /// How many runs made a request whose tokens the provider did not
    /// report, as when it was stopped halfway. With one of them, `usage` and
    /// `cost_microusd` are the least it can have been.
    pub unreported: usize,
}

/// Which set a run is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[non_exhaustive]
pub enum RunSet {
    /// It was sent the turn as it is recorded.
    #[default]
    Recorded,
    /// It was sent the turn as the chat is set now.
    Now,
}

/// How one run went.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Run {
    /// Which set it is of.
    pub set: RunSet,
    /// Which run of its set it was, counted from 1.
    pub number: usize,
    /// How it ended.
    pub ending: RunEnding,
    /// What it answered, when it did.
    pub answer: Option<String>,
    /// Whether the token limit (`max_tokens`) cut the answer off, so that a
    /// check may have failed for want of room.
    pub cut_off: bool,
    /// The tools it called, in order.
    pub tool_calls: Vec<String>,
    /// How long it took, with making its copy of the files.
    pub took: Duration,
    /// The tokens it used.
    pub usage: Usage,
    /// What it cost, in millionths of a dollar, when every request in it
    /// could be priced.
    pub cost_microusd: Option<u64>,
    /// Whether it made a request whose tokens the provider did not report,
    /// so that `usage` is not all it used.
    pub unreported: bool,
    /// Its record, when one was written.
    pub record: Option<PathBuf>,
}

impl Run {
    /// Run `number` as recorded, which ended in `ending` and did nothing.
    #[must_use]
    pub fn new(number: usize, ending: RunEnding) -> Self {
        Self {
            set: RunSet::default(),
            number,
            ending,
            answer: None,
            cut_off: false,
            tool_calls: Vec::new(),
            took: Duration::ZERO,
            usage: Usage::default(),
            cost_microusd: None,
            unreported: false,
            record: None,
        }
    }

    /// The first line of the answer that holds anything.
    #[must_use]
    pub fn first_line(&self) -> Option<&str> {
        let mut lines = self.answer.as_deref()?.lines().map(str::trim);
        lines.find(|line| !line.is_empty())
    }
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum RunEnding {
    /// It answered, and there was no check.
    Answered,
    /// It answered, and the answer met the check.
    Passed,
    /// It answered, and the check found this wrong.
    Failed(Vec<CheckFailure>),
    /// It did not finish.
    Broke {
        /// Why.
        why: String,
    },
    /// It was stopped.
    Stopped,
}

/// Runs turns again. See [`RunsAgain::start`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct RunsAgain;

/// The actor's state: the plans that wait for a start, and the batches
/// that run.
#[acton_actor]
struct Batches {
    /// The runtime the runs are made beside. Set before the actor starts.
    ai: Option<ActonAI>,
    how: Option<Arc<RunsConfig>>,
    planned: HashMap<BatchId, Arc<plan::Ready>>,
    /// How many plans were asked for, and which of them was the last for
    /// each conversation.
    asked: u64,
    last_asked: HashMap<ConversationId, u64>,
    /// The batches that run, or are about to.
    running: HashMap<BatchId, Out>,
    /// Keeps the records of runs within their limit, when there is one.
    shelf: Option<ActorHandle>,
    /// Told when the actor stops, for a plan that is being made.
    stopping: CancellationToken,
}

/// A batch from the moment its start is asked for.
#[derive(Debug)]
struct Out {
    conversation: ConversationId,
    /// Stops its runs.
    stop: CancellationToken,
    /// Whether it was let start.
    started: bool,
}

impl RunsAgain {
    /// Starts the actor that runs turns of `ai`'s conversations again. Send
    /// the returned handle [`PlanRuns`], [`StartRuns`] and [`StopRuns`].
    ///
    /// One serves every conversation of the runtime, and it stops with the
    /// runtime. Stopped sooner, it stops every run that is out. Deleting a
    /// session in its runtime stops the runs of that conversation. A
    /// [`TurnRecords`](crate::record::TurnRecords) or a
    /// [`RecordsRemover`](crate::record::RecordsRemover) then removes their
    /// records, when it was told of
    /// [their folder](crate::record::RecordsConfig::with_runs).
    ///
    /// The runs use a process sandbox where the runtime does, so `main` has
    /// to begin as [`safe_defaults`](crate::safe_defaults) says.
    pub async fn start(ai: &ActonAI, how: RunsConfig) -> ActorHandle {
        let mut runtime = ai.runtime().clone();
        let shelf = match how.limit_mb {
            Some(limit) => {
                Some(shelf::shelf(&mut runtime, how.folder.clone(), limit, kept::sweep).await)
            }
            None => None,
        };
        let mut actor = runtime.new_actor::<Batches>();
        actor.model.shelf = shelf;
        actor.model.ai = Some(ai.clone());
        actor.model.how = Some(Arc::new(how));
        handlers(&mut actor);
        // Before it starts, so that no deletion is missed.
        actor.handle().subscribe::<SessionDeleted>().await;
        actor.start().await
    }
}

/// A plan was made, or could not be.
#[acton_message]
struct Planned {
    conversation: ConversationId,
    /// Which plan it is, counted from 1 as they were asked for.
    number: u64,
    result: Result<Arc<plan::Ready>, AgainError>,
    asker: OutboundEnvelope,
}

/// A start was asked for, and this is how things stand now.
#[acton_message]
struct Begin {
    start: StartRuns,
    /// Whether the turn has another check than the plan.
    check_changed: bool,
    /// Whether the chat is set otherwise than the plan compares with.
    setup_changed: bool,
    needs_yes: Vec<NeedsYes>,
    asker: OutboundEnvelope,
}

/// The last run of a batch ended.
#[acton_message]
struct Over {
    batch: BatchId,
}

/// Gives the actor its handlers.
fn handlers(actor: &mut ManagedActor<Idle, Batches>) {
    actor.mutate_on_sync::<PlanRuns>(|actor, ctx| {
        let conversation = ctx.message().conversation.clone();
        let asked = Asked::With(Box::new(ctx.message().clone()));
        plan(actor, conversation, asked, ctx.reply_envelope());
    });

    actor.mutate_on_sync::<PlanTurn>(|actor, ctx| {
        let conversation = ctx.message().conversation.clone();
        let asked = Asked::Named(Box::new(ctx.message().clone()));
        plan(actor, conversation, asked, ctx.reply_envelope());
    });

    actor.mutate_on::<Planned>(|actor, ctx| {
        let Planned {
            conversation,
            number,
            result,
            asker,
        } = ctx.message().clone();
        // The person sees one plan for a conversation: the one asked for
        // last, whichever was ready first.
        let last = actor.model.last_asked.get(&conversation) == Some(&number);
        let result = result.map(|ready| {
            let plan = ready.plan.clone();
            if last {
                let planned = &mut actor.model.planned;
                planned.retain(|_, other| other.conversation != conversation);
                planned.insert(plan.batch.clone(), ready);
            }
            plan
        });
        Reply::pending(async move {
            asker
                .send(RunsPlanned {
                    conversation,
                    result,
                })
                .await;
        })
    });

    actor.mutate_on::<StartRuns>(|actor, ctx| {
        let start = ctx.message().clone();
        let asker = ctx.reply_envelope();
        let me = actor.handle().clone();
        let ready = actor.model.planned.get(&start.batch).cloned();
        if let Some(ready) = &ready {
            // From here on, so that a stop sent right after is heard.
            let batch = start.batch.clone();
            actor.model.running.entry(batch).or_insert_with(|| Out {
                conversation: ready.conversation.clone(),
                stop: CancellationToken::new(),
                started: false,
            });
        }
        let reads = actor.model.how.as_ref().and_then(|how| how.reads.clone());
        // What needs a yes is asked again. The person can have changed how
        // the conversation rules on its calls since the plan was made, or
        // what the turn is held to.
        actor.handle().tracker().spawn(async move {
            let (needs_yes, check_changed, setup_changed) = match ready {
                Some(ready) => (
                    ready.needs_yes_now().await,
                    ready.check_changed(reads.as_ref()).await,
                    ready.setup_changed(start.set_as.as_ref()),
                ),
                None => (Vec::new(), false, false),
            };
            me.send(Begin {
                start,
                check_changed,
                setup_changed,
                needs_yes,
                asker,
            })
            .await;
        });
        Reply::ready()
    });

    actor.mutate_on::<Begin>(|actor, ctx| {
        let Begin {
            start,
            check_changed,
            setup_changed,
            needs_yes,
            asker,
        } = ctx.message().clone();
        let StartRuns {
            batch,
            agreed,
            report_to,
            ..
        } = start;
        let planned = &mut actor.model.planned;
        let stale = match (check_changed, setup_changed) {
            (true, _) => Some(AgainErrorKind::CheckChanged),
            (false, true) => Some(AgainErrorKind::SetupChanged),
            (false, false) => None,
        };
        let ready = match stale {
            Some(why) if planned.remove(&batch).is_some() => Err(why),
            _ => to_start(planned, &batch, &needs_yes, &agreed),
        };
        let ready = match ready {
            Ok(ready) => ready,
            Err(kind) => {
                // A second start of one that runs is refused, and it runs on.
                let running = &mut actor.model.running;
                running.retain(|id, out| *id != batch || out.started);
                let result = Err(kind.into());
                return Reply::pending(async move {
                    asker.send(RunsStarted { batch, result }).await;
                });
            }
        };
        let out = actor.model.running.entry(batch.clone());
        let out = out.or_insert_with(|| Out {
            conversation: ready.conversation.clone(),
            stop: CancellationToken::new(),
            started: true,
        });
        out.started = true;
        let stop = out.stop.clone();
        let shelf = actor.model.shelf.clone();
        let me = actor.handle().clone();
        actor.handle().tracker().spawn(async move {
            // Before the first run can be reported.
            let started = RunsStarted {
                batch: batch.clone(),
                result: Ok(()),
            };
            asker.send(started).await;
            let folder = &ready.plan.folder;
            let mark = marked(folder.clone()).await;
            let mut finished = runs::all(&ready, stop, &report_to).await;
            if let Some(mark) = mark {
                unmarked(folder.clone(), mark).await;
            }
            if let Some(shelf) = shelf {
                let tidied = shelf::tidy(&shelf, vec![folder.clone()]).await;
                finished.removed = tidied.removed;
                finished.removed_bytes = tidied.bytes;
            }
            me.send(Over { batch }).await;
            report_to.send(finished).await;
        });
        Reply::ready()
    });

    actor.act_on_sync::<StopRuns>(|actor, ctx| {
        if let Some(out) = actor.model.running.get(&ctx.message().batch) {
            out.stop.cancel();
        }
    });

    actor.mutate_on_sync::<SessionDeleted>(|actor, ctx| {
        let gone = &ctx.message().conversation;
        let batches = &mut actor.model;
        // A plan that is still being made is not the last one any more, so
        // it is not kept when it comes in.
        batches.last_asked.remove(gone);
        batches.planned.retain(|_, plan| plan.conversation != *gone);
        for out in batches.running.values() {
            if out.conversation == *gone {
                out.stop.cancel();
            }
        }
    });

    actor.mutate_on_sync::<Over>(|actor, ctx| {
        actor.model.running.remove(&ctx.message().batch);
    });

    actor.before_stop(|actor| {
        actor.model.stopping.cancel();
        for out in actor.model.running.values() {
            out.stop.cancel();
        }
        Reply::ready()
    });
}

/// What a plan was asked for with.
#[derive(Debug)]
enum Asked {
    /// The turn's record, its workspace and a check.
    With(Box<PlanRuns>),
    /// The turn's name. The rest is read.
    Named(Box<PlanTurn>),
}

/// Makes the plan that was `asked` for, and hears of it as [`Planned`].
fn plan(
    actor: &mut ManagedActor<Started, Batches>,
    conversation: ConversationId,
    asked: Asked,
    asker: OutboundEnvelope,
) {
    let (Some(ai), Some(how)) = (actor.model.ai.clone(), actor.model.how.clone()) else {
        return;
    };
    actor.model.asked += 1;
    let number = actor.model.asked;
    let of = conversation.clone();
    actor.model.last_asked.insert(of, number);
    let stopping = actor.model.stopping.clone();
    let me = actor.handle().clone();
    // Copying the files and trying a write in the copy take seconds. The
    // mailbox stays open for a stop meanwhile.
    actor.handle().tracker().spawn(async move {
        let making = async {
            let (asked, named) = match asked {
                Asked::With(asked) => (*asked, false),
                Asked::Named(asked) => (read(how.reads.as_ref(), *asked).await?, true),
            };
            plan::make(&ai, &how, asked, named).await
        };
        let result = tokio::select! {
            made = making => made.map(Arc::new),
            () = stopping.cancelled() => {
                let result = Err(AgainErrorKind::Stopped.into());
                asker.send(RunsPlanned { conversation, result }).await;
                return;
            }
        };
        me.send(Planned {
            conversation,
            number,
            result,
            asker,
        })
        .await;
    });
}

/// Reads what is on record of the turn that was named.
async fn read(reads: Option<&Reads>, asked: PlanTurn) -> Result<PlanRuns, AgainError> {
    let PlanTurn {
        conversation,
        turn,
        times,
        system,
        compared,
    } = asked;
    let reads = reads.ok_or(AgainErrorKind::NothingToRead)?;
    let unread = |why: String| AgainErrorKind::RecordNotRead { why };
    let mut wanted = ReadRecord::last(conversation.clone());
    wanted.turn = turn;
    let read = reads.records.ask(wanted).await;
    let read = read.map_err(|error| unread(error.to_string()))?.result;
    let StoredRecord {
        turn,
        record,
        running,
        ..
    } = read
        .map_err(|error| match error.kind {
            RecordsErrorKind::JustBegan => AgainErrorKind::StillRuns,
            _ => unread(error.to_string()),
        })?
        .ok_or(AgainErrorKind::NotOnRecord)?;
    if running {
        return Err(AgainErrorKind::StillRuns.into());
    }
    let workspace = record.meta["settings"]["workspace"].as_str();
    let workspace = workspace
        .map(PathBuf::from)
        .ok_or(AgainErrorKind::NoWorkspace)?;
    let is_there = tokio::fs::metadata(&workspace).await;
    if !is_there.is_ok_and(|found| found.is_dir()) {
        return Err(AgainErrorKind::WorkspaceGone { workspace }.into());
    }
    let wanted = ReadCheck::new(conversation.clone(), turn.clone());
    let check = reads.cases.ask(wanted).await;
    let expect = check
        .map_err(|error| AgainErrorKind::CheckNotRead {
            why: error.to_string(),
        })?
        .expect;
    let mut plan = PlanRuns::new(conversation, turn, record, workspace, times).checking(expect);
    plan.system = system;
    plan.compared = compared;
    Ok(plan)
}

/// Marks the folder of a batch as in use, so that nothing removes what its
/// runs write, here or in another program.
async fn marked(folder: PathBuf) -> Option<OpenMark> {
    tokio::task::spawn_blocking(move || OpenMark::take(&folder))
        .await
        .ok()
        .flatten()
}

/// Takes the mark off again.
async fn unmarked(folder: PathBuf, mark: OpenMark) {
    let _ = tokio::task::spawn_blocking(move || shelf::unmark(&folder, mark)).await;
}

/// Takes the plan `batch` out of `planned` to start it, or says why it
/// cannot start. A yes is needed for what the plan said, and for what
/// `needs_yes` says now. A plan that waits for one stays.
fn to_start(
    planned: &mut HashMap<BatchId, Arc<plan::Ready>>,
    batch: &BatchId,
    needs_yes: &[NeedsYes],
    agreed: &[NeedsYes],
) -> Result<Arc<plan::Ready>, AgainErrorKind> {
    let ready = planned.get(batch).ok_or(AgainErrorKind::NoPlan)?;
    let later = needs_yes
        .iter()
        .filter(|reason| !ready.plan.needs_yes.contains(reason));
    let missing: Vec<NeedsYes> = ready
        .plan
        .needs_yes
        .iter()
        .chain(later)
        .filter(|reason| !agreed.contains(reason))
        .copied()
        .collect();
    if !missing.is_empty() {
        return Err(AgainErrorKind::NotAgreed { missing });
    }
    planned.remove(batch).ok_or(AgainErrorKind::NoPlan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(ending: RunEnding, answer: &str, cost_microusd: Option<u64>) -> Run {
        Run {
            answer: Some(answer.to_string()),
            cost_microusd,
            usage: Usage {
                input_tokens: 10,
                cache_read_tokens: 5,
                output_tokens: 1,
                ..Usage::default()
            },
            ..Run::new(1, ending)
        }
    }

    fn tally(runs: Vec<Run>) -> Tally {
        let finished = RunsFinished {
            batch: BatchId::new(),
            runs,
            rate: None,
            rate_now: None,
            change: None,
            folder: PathBuf::new(),
            removed: 0,
            removed_bytes: 0,
        };
        finished.tally()
    }

    #[test]
    fn a_tally_counts_the_runs_that_say_nothing_of_the_answer_apart() {
        let why = String::new();
        let all = tally(vec![
            run(RunEnding::Passed, "\n 15 lines \nmore", Some(4)),
            run(RunEnding::Failed(Vec::new()), "16 lines", Some(4)),
            run(RunEnding::Answered, "15 lines", Some(2)),
            run(RunEnding::Broke { why }, "15 lines", Some(7)),
            run(RunEnding::Stopped, "15 lines", Some(100)),
        ]);
        assert_eq!((all.answered, all.broke, all.stopped), (3, 1, 1));
        assert_eq!(all.began_alike, 2);
        // What those used was paid for all the same.
        assert_eq!(all.cost_microusd, Some(117));
        assert_eq!(all.usage.sent_tokens(), 75);
        assert_eq!(all.usage.output_tokens, 5);
        assert_eq!(all.unreported, 0);

        // One without a price leaves the sum unknown, not smaller.
        let unpriced = tally(vec![
            run(RunEnding::Answered, "a", Some(4)),
            run(RunEnding::Answered, "b", None),
        ]);
        assert_eq!(unpriced.cost_microusd, None);
    }

    #[test]
    fn a_request_nobody_knows_the_tokens_of_leaves_the_sum_a_least() {
        let halfway = Run {
            unreported: true,
            ..Run::new(2, RunEnding::Stopped)
        };
        // This one never asked a model anything.
        let never = Run::new(3, RunEnding::Stopped);
        let known = run(RunEnding::Answered, "a", Some(4));

        let sum = tally(vec![known, halfway.clone(), never]);
        assert_eq!((sum.cost_microusd, sum.unreported), (Some(4), 1));

        // Without a price anywhere there is no cost to speak of.
        assert_eq!(tally(vec![halfway]).cost_microusd, None);
    }
}
