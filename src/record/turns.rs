//! The actor behind [`TurnRecords`], which keeps a record of every turn of
//! the conversations it is asked to.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;

use crate::agents::RanAs;
use crate::approval::desk::{Approvals, CallAnswered, DecidedBy};
use crate::audit::ContextSource;
use crate::config::keeper::{ConfigNow, ReadConfig};
use crate::config::ApprovalMode;
use crate::facade::ActonAI;
use crate::memory::SessionDeleted;
use crate::messages::StopReason;
use crate::policy::Decider;
use crate::record::look::{self, ReadContext};
use crate::record::meta::{
    ConfigMeta, Input, MemoryUse, Platform, ProviderMeta, RunMeta, RunStatus, Settings,
};
use crate::record::shelf::{self, OpenMark, Tidied};
use crate::record::writer::{write_whole, Files, LiveSecrets, Recording, Taken};
use crate::record::{receipt, remover, setup, RunRecord, RunRecorder, Setup, TurnReceipt};
use crate::tell;
use crate::types::{ConversationId, TurnId};

/// How long the last write of a record may take before it is given up on.
/// What was written while the turn ran is then what is on disk.
const LONGEST_WRITE: Duration = Duration::from_secs(300);

/// How many of a conversation's newest records are read for the setup of
/// its last turn. A turn that asked no model names none.
const RECORDS_READ_FOR_A_SETUP: usize = 4;

/// How many conversations that were let go of are remembered, for whoever
/// asks after their last write. The question comes right after, and a
/// program that runs for long lets go of any number.
const GONE_REMEMBERED: usize = 64;

// -- What is asked ---------------------------------------------------------

/// What the records of every chat's turns may take together when a program's
/// person says nothing, in MiB: what the `acton-ai` command uses, and what
/// the [list of settings](crate::config::list) shows. A [`RecordsConfig`]
/// has no limit until it is [given](RecordsConfig::with_limit_mb) one.
pub const DEFAULT_RECORDS_LIMIT_MB: u64 = 1024;

/// Where records go, and how much room they may take.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RecordsConfig {
    /// The folder that holds a folder of records per conversation.
    pub folder: PathBuf,
    /// The most the records may take together, in MiB. `None` for no
    /// limit.
    pub limit_mb: Option<u64>,
    /// The folder that holds the [runs](crate::again) made of the
    /// conversations' turns, when there is one. They go with their
    /// conversation. The limit does not count them: see
    /// [`RunsConfig::with_limit_mb`](crate::again::RunsConfig::with_limit_mb).
    pub runs: Option<PathBuf>,
    /// The folder that holds the [files kept](crate::kept_files) for the
    /// conversations, when there is one that nobody else looks after. They
    /// go with their conversation.
    pub kept_files: Option<PathBuf>,
    /// The folder that holds what was [typed](crate::input::TypedMessages)
    /// in the conversations, when there is one that nobody else looks
    /// after. It goes with its conversation.
    pub typed: Option<PathBuf>,
}

impl RecordsConfig {
    /// Records in `folder`, without a limit.
    #[must_use]
    pub fn new(folder: impl Into<PathBuf>) -> Self {
        Self {
            folder: folder.into(),
            limit_mb: None,
            runs: None,
            kept_files: None,
            typed: None,
        }
    }

    /// Removes the oldest records once together they take more than this.
    /// 0 is no limit.
    #[must_use]
    pub const fn with_limit_mb(mut self, limit_mb: u64) -> Self {
        self.limit_mb = if limit_mb == 0 { None } else { Some(limit_mb) };
        self
    }

    /// Names the folder a [`RunsConfig`](crate::again::RunsConfig) was made
    /// with, so that the runs of a conversation's turns go when its session
    /// is deleted. They hold what was said as much as the turns do.
    #[must_use]
    pub fn with_runs(mut self, folder: impl Into<PathBuf>) -> Self {
        self.runs = Some(folder.into());
        self
    }

    /// Names the folder of a
    /// [`KeptFilesConfig`](crate::kept_files::KeptFilesConfig), so that what
    /// is kept for a conversation goes when its session is deleted.
    ///
    /// Leave it out where a [`KeptFiles`](crate::kept_files::KeptFiles) runs
    /// in the same runtime: that removes them itself.
    #[must_use]
    pub fn with_kept_files(mut self, folder: impl Into<PathBuf>) -> Self {
        self.kept_files = Some(folder.into());
        self
    }

    /// Names the folder of a [`TypedMessages`](crate::input::TypedMessages),
    /// so that what was typed in a conversation goes when its session is
    /// deleted.
    ///
    /// Leave it out where that actor runs in the same runtime: it removes
    /// them itself.
    #[must_use]
    pub fn with_typed(mut self, folder: impl Into<PathBuf>) -> Self {
        self.typed = Some(folder.into());
        self
    }
}

/// Keeps a record of each turn of a conversation from here on. Answered
/// with [`ConversationKept`].
///
/// The same conversation can be named again to change what is said of it.
#[acton_message]
#[non_exhaustive]
pub struct KeepConversation {
    /// The conversation, by the ID its messages are saved under: the
    /// session's when it has one, and
    /// [`Conversation::id`](crate::conversation::Conversation::id)
    /// otherwise. Its records are in the folder of this name.
    pub conversation: ConversationId,
    /// The folder its tools work in.
    pub workspace: PathBuf,
    /// The name it is saved under, when it is.
    pub session: Option<String>,
    /// Who is sent each [`TurnRecorded`] and [`RecordKept`].
    pub report_to: Option<ActorHandle>,
    /// What it was told of its project's memory.
    pub memory: Option<MemoryUse>,
    /// Whether later turns are sent what the tools of earlier ones
    /// returned.
    pub tool_history: Option<bool>,
    /// The approval mode of a runtime without an approval desk. With a
    /// desk, the desk is asked as each turn ends.
    pub approval: ApprovalMode,
    /// Whether its records are written to files. See
    /// [`in_memory`](Self::in_memory).
    pub on_disk: bool,
}

impl KeepConversation {
    /// Keeps `conversation`, whose tools work in `workspace`.
    #[must_use]
    pub fn new(conversation: ConversationId, workspace: impl Into<PathBuf>) -> Self {
        Self {
            conversation,
            workspace: workspace.into(),
            session: None,
            report_to: None,
            memory: None,
            tool_history: None,
            approval: ApprovalMode::Ask,
            on_disk: true,
        }
    }

    /// Writes nothing to disk. Each turn's record is in its
    /// [`TurnRecorded`], for whoever keeps that, and nowhere else. So
    /// whatever reads a record finds none: [`ListRecords`] lists nothing,
    /// [`ReadRecord`] and [`ReadContext`](super::ReadContext) answer with
    /// `None`, and a turn can be neither made a [case](crate::case) nor
    /// [run again](crate::again), which both say that it is not on record.
    /// While its turn runs, those two say that it still runs, and
    /// [`ReadRecord`] answers [`RecordsErrorKind::JustBegan`].
    /// What a turn sent is shown with
    /// [`ContextAt::of`](super::ContextAt::of), from the record you keep.
    ///
    /// For a conversation the person wants no records of, whose front end
    /// still shows what a turn sent. This counts from the first request
    /// for a conversation until it is [let go](LetGo) of.
    #[must_use]
    pub const fn in_memory(mut self) -> Self {
        self.on_disk = false;
        self
    }

    /// The name the conversation is saved under.
    #[must_use]
    pub fn in_session(mut self, session: impl Into<String>) -> Self {
        self.session = Some(session.into());
        self
    }

    /// Sends each [`TurnRecorded`] and [`RecordKept`] to `actor`, whoever
    /// asked for the turn.
    #[must_use]
    pub fn report_to(mut self, actor: &ActorHandle) -> Self {
        self.report_to = Some(actor.clone());
        self
    }

    /// What the conversation was told of its project's memory.
    #[must_use]
    pub fn told(mut self, memory: Option<MemoryUse>) -> Self {
        self.memory = memory;
        self
    }

    /// Whether later turns are sent what the tools of earlier ones
    /// returned.
    #[must_use]
    pub const fn keeps_tool_history(mut self, keeps: bool) -> Self {
        self.tool_history = Some(keeps);
        self
    }

    /// How calls are approved in a runtime without an approval desk.
    #[must_use]
    pub const fn approving(mut self, mode: ApprovalMode) -> Self {
        self.approval = mode;
        self
    }
}

impl Request for KeepConversation {
    type Response = ConversationKept;
}

/// A conversation's turns are recorded from now on.
#[acton_message]
#[non_exhaustive]
pub struct ConversationKept {
    /// The conversation.
    pub conversation: ConversationId,
    /// The folder its records are in. `None` when they are
    /// [in memory](KeepConversation::in_memory).
    pub folder: Option<PathBuf>,
    /// The setup of its last recorded turn, which the next turn's is held
    /// against. `None` when it has no record, or none that asked a model.
    pub last_setup: Option<Setup>,
}

/// Lets go of a conversation: its turns are no longer recorded, and its
/// records count as anyone's when room is made. Answered with [`LetGone`]
/// once the last of its records is written.
///
/// A turn still running keeps the record it has so far.
#[acton_message]
#[non_exhaustive]
pub struct LetGo {
    /// The conversation.
    pub conversation: ConversationId,
}

impl LetGo {
    /// Lets go of `conversation`.
    #[must_use]
    pub const fn new(conversation: ConversationId) -> Self {
        Self { conversation }
    }
}

impl Request for LetGo {
    type Response = LetGone;
}

/// A conversation was let go of, or was not kept.
#[acton_message]
#[non_exhaustive]
pub struct LetGone {
    /// The conversation.
    pub conversation: ConversationId,
}

/// A turn is about to start. Sent before its first request, and answered
/// with the [`TurnRecorder`] to give it.
#[acton_message]
#[non_exhaustive]
pub struct TurnBegan {
    /// The conversation, which has to be kept.
    pub conversation: ConversationId,
    /// The turn, by the ID it is given in
    /// [`TurnOptions::turn_id`](crate::conversation::TurnOptions::turn_id).
    pub turn: TurnId,
    /// What the person wrote.
    pub message: String,
    /// The provider that is asked, by its configured name. `None` for the
    /// runtime's default.
    pub provider: Option<String>,
    /// The instruction files the turn is told of.
    pub context_sources: Vec<ContextSource>,
    /// The agent the conversation runs as.
    pub agent: Option<RanAs>,
}

impl TurnBegan {
    /// The turn that `message` opens.
    #[must_use]
    pub fn new(conversation: ConversationId, turn: TurnId, message: impl Into<String>) -> Self {
        Self {
            conversation,
            turn,
            message: message.into(),
            provider: None,
            context_sources: Vec::new(),
            agent: None,
        }
    }

    /// The agent the conversation runs as.
    #[must_use]
    pub fn running_as(mut self, agent: Option<RanAs>) -> Self {
        self.agent = agent;
        self
    }

    /// The provider that is asked, when it is not the runtime's default.
    #[must_use]
    pub fn asking(mut self, provider: Option<String>) -> Self {
        self.provider = provider;
        self
    }

    /// The instruction files the turn is told of.
    #[must_use]
    pub fn context_sources(mut self, sources: impl IntoIterator<Item = ContextSource>) -> Self {
        self.context_sources = sources.into_iter().collect();
        self
    }
}

impl Request for TurnBegan {
    type Response = TurnRecorder;
}

/// The recorder of one turn.
#[acton_message]
#[non_exhaustive]
pub struct TurnRecorder {
    /// The turn.
    pub turn: TurnId,
    /// What to give it with
    /// [`TurnOptions::record`](crate::conversation::TurnOptions::record). A
    /// turn can go on without one, and is then not recorded.
    pub recorder: Result<RunRecorder, RecordsError>,
}

/// How a turn ended.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TurnEnding {
    /// The model answered.
    Answered {
        /// The answer.
        text: String,
        /// Why the model stopped there.
        stop_reason: StopReason,
    },
    /// The turn failed.
    Failed {
        /// What went wrong.
        why: String,
    },
    /// The person stopped it.
    Stopped,
}

impl TurnEnding {
    /// The model answered with this.
    #[must_use]
    pub fn answered(response: &crate::stream::CollectedResponse) -> Self {
        Self::Answered {
            text: response.text.clone(),
            stop_reason: response.stop_reason,
        }
    }
}

/// A turn is over, and so is the last of its tool calls. Answered with
/// [`TurnRecorded`].
///
/// A stopped turn can still be winding down. Wait for that first, or the
/// record misses how its last call ended:
/// [`Conversation::sync`](crate::conversation::Conversation::sync) does.
#[acton_message]
#[non_exhaustive]
pub struct TurnOver {
    /// The conversation.
    pub conversation: ConversationId,
    /// The turn.
    pub turn: TurnId,
    /// How it ended.
    pub ending: TurnEnding,
    /// Whom it ran as, when somebody said so.
    ran_as: RanAsInTheEnd,
}

/// Whom a turn ran as, by who says that it is over.
#[derive(Clone, Debug, Default)]
enum RanAsInTheEnd {
    /// As it [began](TurnBegan::agent).
    #[default]
    AsItBegan,
    /// As this agent, or as none.
    As(Option<RanAs>),
}

impl TurnOver {
    /// `turn` ended so.
    #[must_use]
    pub const fn new(conversation: ConversationId, turn: TurnId, ending: TurnEnding) -> Self {
        Self {
            conversation,
            turn,
            ending,
            ran_as: RanAsInTheEnd::AsItBegan,
        }
    }

    /// The agent it ran as, or none, for a conversation whose person can
    /// choose another one between [`TurnBegan`] and the first request.
    #[must_use]
    pub fn that_ran_as(mut self, agent: Option<RanAs>) -> Self {
        self.ran_as = RanAsInTheEnd::As(agent);
        self
    }
}

impl Request for TurnOver {
    type Response = TurnRecorded;
}

/// What a turn's record says. Sent before the record's last write.
#[acton_message]
#[non_exhaustive]
pub struct TurnRecorded {
    /// The conversation.
    pub conversation: ConversationId,
    /// The turn.
    pub turn: TurnId,
    /// The record and what is read from it, or why there is none.
    pub result: Result<Recorded, RecordsError>,
}

/// A turn's record, with what a front end shows of it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Recorded {
    /// The record, as it is being written.
    pub record: Arc<RunRecord>,
    /// What the turn took.
    pub receipt: TurnReceipt,
    /// The setup of the conversation's turn before this one, when that is
    /// known. Compare it with [`TurnReceipt::setups`].
    pub earlier_setup: Option<Setup>,
    /// The file the record is written to. `None` when the conversation's
    /// records are [in memory](KeepConversation::in_memory).
    pub file: Option<PathBuf>,
}

/// Asks to hear when the record of a turn has been written. Answered with
/// [`RecordKept`], at once when it already is.
///
/// Only the record of the turn that began last is remembered. About an older
/// one that is written the answer is [`RecordsErrorKind::NotBegun`]: read it
/// with [`ReadRecord`]. The last is still known once the conversation was let
/// go of: a front end can ask while it closes the chat.
#[acton_message]
#[non_exhaustive]
pub struct WhenKept {
    /// The conversation.
    pub conversation: ConversationId,
    /// The turn.
    pub turn: TurnId,
}

impl WhenKept {
    /// Asks about `turn`.
    #[must_use]
    pub const fn new(conversation: ConversationId, turn: TurnId) -> Self {
        Self { conversation, turn }
    }
}

impl Request for WhenKept {
    type Response = RecordKept;
}

/// The last write of a turn's record is over, and room was made for it.
#[acton_message]
#[non_exhaustive]
pub struct RecordKept {
    /// The conversation.
    pub conversation: ConversationId,
    /// The turn.
    pub turn: TurnId,
    /// The file, or why the record was not kept. Without a file its
    /// records are [in memory](KeepConversation::in_memory).
    pub result: Result<Option<PathBuf>, RecordsError>,
    /// How many older records were removed to stay within the limit.
    pub removed: usize,
    /// How many bytes those took.
    pub removed_bytes: u64,
}

impl RecordKept {
    /// No record was kept, for this reason.
    const fn not(conversation: ConversationId, turn: TurnId, why: RecordsErrorKind) -> Self {
        Self {
            conversation,
            turn,
            result: Err(RecordsError::new(why)),
            removed: 0,
            removed_bytes: 0,
        }
    }
}

/// A session was deleted, and this became of the records of its
/// conversation. Broadcast. Tell the person when they could not all be
/// removed: what is left still holds what was said.
#[acton_message]
#[non_exhaustive]
pub struct RecordsRemoved {
    /// The conversation.
    pub conversation: ConversationId,
    /// How many records of [runs](RecordsConfig::with_runs) are gone.
    pub runs: usize,
    /// How many turns had [files kept](RecordsConfig::with_kept_files) that
    /// are gone.
    pub kept_files: usize,
    /// Whether there was a file of [typed](RecordsConfig::with_typed)
    /// messages, sent or not, that is gone.
    pub typed: bool,
    /// How many records of turns there were, or why something is left. This
    /// is the first of [`left`](Self::left) then.
    pub result: Result<usize, RecordsError>,
    /// Everything that is left, each with its path and the reason: turns,
    /// runs, kept files and typed messages. The session is gone, so nothing
    /// comes back for it.
    pub left: Vec<RecordsError>,
}

/// Asks for the records of a conversation, kept or not. Answered with
/// [`RecordsListed`].
#[acton_message]
#[non_exhaustive]
pub struct ListRecords {
    /// The conversation.
    pub conversation: ConversationId,
}

impl ListRecords {
    /// The records of `conversation`.
    #[must_use]
    pub const fn new(conversation: ConversationId) -> Self {
        Self { conversation }
    }
}

impl Request for ListRecords {
    type Response = RecordsListed;
}

/// The records of a conversation.
#[acton_message]
#[non_exhaustive]
pub struct RecordsListed {
    /// The conversation.
    pub conversation: ConversationId,
    /// Its records, oldest first. Empty when it has none.
    pub records: Vec<RecordFile>,
}

/// One record on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RecordFile {
    /// The turn.
    pub turn: TurnId,
    /// Where its record is.
    pub file: PathBuf,
    /// Whether the turn still runs, so that the file holds what it did so
    /// far. `false` for a turn that was cut off when its program ended, also
    /// while its record still says `running`.
    pub running: bool,
}

/// Asks for one record of a conversation, kept or not. Answered with
/// [`RecordRead`]. A turn that just ended is waited for until its record is
/// written, and one that still runs is given as far as it is, and
/// [says so](StoredRecord::running). One that has just begun has nothing on
/// disk yet, which is [`RecordsErrorKind::JustBegan`].
#[acton_message]
#[non_exhaustive]
pub struct ReadRecord {
    /// The conversation.
    pub conversation: ConversationId,
    /// The turn, or `None` for the last one, also when it still runs.
    pub turn: Option<TurnId>,
}

impl ReadRecord {
    /// The record of `turn`.
    #[must_use]
    pub const fn of(conversation: ConversationId, turn: TurnId) -> Self {
        Self {
            conversation,
            turn: Some(turn),
        }
    }

    /// The record of the conversation's last turn.
    #[must_use]
    pub const fn last(conversation: ConversationId) -> Self {
        Self {
            conversation,
            turn: None,
        }
    }
}

impl Request for ReadRecord {
    type Response = RecordRead;
}

/// A record that was asked for.
#[acton_message]
#[non_exhaustive]
pub struct RecordRead {
    /// The conversation.
    pub conversation: ConversationId,
    /// The record, `None` when there is none, or why it cannot be read.
    pub result: Result<Option<StoredRecord>, RecordsError>,
}

/// A record read back from disk.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StoredRecord {
    /// The turn.
    pub turn: TurnId,
    /// Its record.
    pub record: Arc<RunRecord>,
    /// Where the record is.
    pub file: PathBuf,
    /// Whether the turn still runs, so that this is what it did so far.
    /// `false` for a turn that was cut off when its program ended, also while
    /// its record still says `running`.
    pub running: bool,
}

impl StoredRecord {
    /// Whether the record was written while the turn ran and never after:
    /// the turn still runs, or it was cut off.
    fn is_unfinished(&self) -> bool {
        self.record.meta["status"] == serde_json::json!(RunStatus::Running)
    }
}

/// Why a record cannot be made, read or kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordsError {
    /// What went wrong.
    pub kind: RecordsErrorKind,
}

/// What can go wrong with a turn's record.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RecordsErrorKind {
    /// Nobody asked to keep the conversation.
    ConversationNotKept,
    /// The turn already has a recorder.
    AlreadyBegun,
    /// The turn has no recorder: it did not begin, or it is over.
    NotBegun,
    /// The turn still runs, and nothing of it is on disk yet.
    JustBegan,
    /// The record could not be taken from the turn.
    NotTaken {
        /// Why.
        why: String,
    },
    /// The record could not be written.
    NotWritten {
        /// Why.
        why: String,
    },
    /// The records of a deleted session could not all be removed.
    NotRemoved {
        /// The folder that is left, or the file of typed messages.
        folder: PathBuf,
        /// Why.
        why: String,
    },
    /// A stored record could not be read.
    NotRead {
        /// The file.
        file: PathBuf,
        /// Why.
        why: String,
    },
}

impl RecordsError {
    pub(super) const fn new(kind: RecordsErrorKind) -> Self {
        Self { kind }
    }
}

impl From<RecordsErrorKind> for RecordsError {
    fn from(kind: RecordsErrorKind) -> Self {
        Self::new(kind)
    }
}

impl std::fmt::Display for RecordsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            RecordsErrorKind::ConversationNotKept => {
                f.write_str("the conversation's turns are not recorded")
            }
            RecordsErrorKind::AlreadyBegun => f.write_str("the turn is already being recorded"),
            RecordsErrorKind::NotBegun => f.write_str("the turn is not being recorded"),
            RecordsErrorKind::JustBegan => {
                f.write_str("the turn still runs, and nothing of it is recorded yet")
            }
            RecordsErrorKind::NotTaken { why } | RecordsErrorKind::NotWritten { why } => {
                f.write_str(why)
            }
            RecordsErrorKind::NotRemoved { folder, why } => {
                write!(f, "'{}' could not be removed: {why}", folder.display())
            }
            RecordsErrorKind::NotRead { file, why } => {
                write!(f, "'{}' could not be read: {why}", file.display())
            }
        }
    }
}

impl std::error::Error for RecordsError {}

// -- The actor -------------------------------------------------------------

/// Keeps a record of every turn of the conversations it is asked to.
///
/// One actor for one folder of records. A front end
/// tells it which conversations to keep with [`KeepConversation`]; nothing
/// is recorded before that. Whoever runs a turn asks for its recorder with
/// [`TurnBegan`], hands the recorder to the turn, and says with
/// [`TurnOver`] how the turn ended. The answer, [`TurnRecorded`], has the
/// record, the receipt and what changed about the setup. It does not wait
/// for the disk. [`RecordKept`] follows when the file is written.
///
/// ```rust,no_run
/// use acton_ai::prelude::*;
/// use acton_ai::record::{
///     KeepConversation, RecordsConfig, TurnBegan, TurnEnding, TurnOver, TurnRecords,
/// };
///
/// # async fn example(ai: ActonAI) -> Result<(), Box<dyn std::error::Error>> {
/// let config = RecordsConfig::new("/home/me/app/turns").with_limit_mb(500);
/// let records = TurnRecords::start(&ai, config).await;
///
/// let chat = ai.conversation().build().await;
/// let id = chat.id().clone();
/// records.ask(KeepConversation::new(id.clone(), "/work/project")).await?;
///
/// let turn = TurnId::new();
/// let ready = records.ask(TurnBegan::new(id.clone(), turn.clone(), "hello")).await?;
/// let options = TurnOptions::new().turn_id(turn.clone()).record(&ready.recorder?);
/// let ending = match chat.send_with("hello", options).await {
///     Ok(response) => TurnEnding::answered(&response),
///     Err(error) => TurnEnding::Failed { why: error.to_string() },
/// };
/// let recorded = records.ask(TurnOver::new(id, turn, ending)).await?;
/// println!("{} requests", recorded.result?.receipt.requests);
/// # Ok(())
/// # }
/// ```
///
/// # Files
///
/// A record is `<folder>/<conversation>/<turn>.json`, readable by its owner
/// only. It is written while the turn runs, so a program that is killed
/// leaves the record as it stood, with the status `running`. That becomes
/// `cut_off` when the conversation is kept again. The keys the runtime calls
/// its services with are taken out of a record on the way to the disk.
///
/// Once the records take more than the limit, the oldest go, whichever
/// conversation they belong to. A conversation that is kept by this actor or
/// by another program is spared, for as long as it is.
///
/// When a `MemoryStore` of the same runtime deletes a session, the records
/// of its conversation are removed too, and [`RecordsRemoved`] is broadcast.
///
/// # Several conversations at once
///
/// No handler waits for a disk, a service or a person. Each turn has its own
/// writer, so a slow or failed write in one conversation does not hold up
/// another.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct TurnRecords;

/// What the actor needs of its runtime, for the work off its mailbox.
#[derive(Debug, Clone)]
struct Runtime {
    ai: ActonAI,
}

/// One conversation that is kept.
#[derive(Debug)]
struct Kept {
    about: KeepConversation,
    folder: PathBuf,
    /// What tells other programs that the conversation is open. `None`
    /// where the file system locks no files.
    mark: Option<Arc<OpenMark>>,
    last_setup: Option<Setup>,
    /// The turns whose record is not on disk yet.
    turns: HashMap<TurnId, Turn>,
    /// How many turns have begun.
    begun: u64,
    /// How the write went of the last turn whose write is over, with that
    /// turn's number.
    last_kept: Option<(u64, RecordKept)>,
    /// Who asked to let go, once nothing is being written.
    leaving: Vec<OutboundEnvelope>,
    /// Whether its session was deleted, and its records go with it.
    deleted: bool,
}

/// One turn, from the request for its recorder to its last write.
#[derive(Debug)]
struct Turn {
    began: TurnBegan,
    /// Which of its conversation's turns it is, counted as they begin.
    number: u64,
    stage: Stage,
    /// Who decided each of its calls, by the call's ID, as the approval
    /// desk said.
    answered: HashMap<String, Ruled>,
    /// Who asked to hear when its record is written.
    waiting: Vec<OutboundEnvelope>,
}

/// How far a turn is.
#[derive(Debug)]
enum Stage {
    /// Its recorder is being started.
    Preparing,
    /// It has its recorder, and ran under these settings from the start.
    Running(Recording, Now),
    /// It is over, and its record is being finished.
    Ending,
}

/// The state of [`TurnRecords`].
#[acton_actor]
struct Keeping {
    /// Set before the actor starts.
    config: Option<RecordsConfig>,
    runtime: Option<Runtime>,
    folder: PathBuf,
    /// What removes the oldest records, when there is a limit.
    shelf: Option<ActorHandle>,
    kept: HashMap<ConversationId, Kept>,
    /// How the last write went of the conversations let go of last, oldest
    /// first, for whoever asks late.
    last_of_gone: VecDeque<RecordKept>,
}

/// The conversation's folder is marked and its last setup is read.
#[acton_message]
struct Opened {
    about: KeepConversation,
    folder: PathBuf,
    mark: Option<Arc<OpenMark>>,
    last_setup: Option<Setup>,
    asked: OutboundEnvelope,
}

/// A turn's recorder is running.
#[acton_message]
struct Began {
    began: TurnBegan,
    recording: Recording,
    now: Now,
    asked: OutboundEnvelope,
}

/// What the approval desk said of one call.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Ruled {
    by: DecidedBy,
    /// What the person said with their no.
    words: Option<String>,
}

/// Asks who decided the calls of a turn that is over. Sent by the turn's
/// own task once everything the desk said has been delivered, so the answer
/// is complete.
#[acton_message]
struct WhoDecided {
    conversation: ConversationId,
    turn: TurnId,
}

impl Request for WhoDecided {
    type Response = Decided;
}

/// Who decided each call, by the call's ID.
#[acton_message]
#[derive(Default)]
struct Decided {
    calls: HashMap<String, Ruled>,
}

/// Asks which turns of a conversation have no finished record yet.
#[acton_message]
struct Unfinished {
    conversation: ConversationId,
}

impl Request for Unfinished {
    type Response = Going;
}

/// The turns of a conversation whose record is not finished.
#[acton_message]
#[derive(Default)]
struct Going {
    /// Those that run.
    running: Vec<TurnId>,
    /// Those that are over and are being written.
    ending: Vec<TurnId>,
}

/// Leaves the setup of a turn that is over, and asks for the one before.
#[acton_message]
struct MadeWith {
    conversation: ConversationId,
    setup: Option<Setup>,
}

impl Request for MadeWith {
    type Response = Earlier;
}

/// The setup of the turn before.
#[acton_message]
#[derive(Default)]
struct Earlier {
    setup: Option<Setup>,
}

/// The last write of a record is over.
#[acton_message]
struct Finished {
    kept: RecordKept,
}

/// The settings a turn ran under.
#[derive(Debug, Clone)]
struct Now {
    config: ConfigNow,
    approval: Option<ApprovalMode>,
}

impl TurnRecords {
    /// Starts keeping records in the folder `config` names, for the
    /// conversations of `ai`. Send the returned handle [`KeepConversation`].
    ///
    /// It stops with the runtime. [Let go](LetGo) of the conversations first
    /// to be sure that the last record is written.
    pub async fn start(ai: &ActonAI, config: RecordsConfig) -> ActorHandle {
        let mut runtime = ai.runtime().clone();
        let shelf = match config.limit_mb {
            Some(limit) => {
                Some(shelf::shelf(&mut runtime, config.folder.clone(), limit, shelf::sweep).await)
            }
            None => None,
        };
        let mut records = runtime.new_actor::<Keeping>();
        records.model.runtime = Some(Runtime { ai: ai.clone() });
        records.model.config = Some(config.clone());
        records.model.folder = config.folder;
        records.model.shelf = shelf;
        // Before it starts, so that no answer is missed.
        records.handle().subscribe::<CallAnswered>().await;
        records.handle().subscribe::<SessionDeleted>().await;

        records.mutate_on_sync::<KeepConversation>(|actor, ctx| {
            open(actor, ctx.message().clone(), ctx.reply_envelope());
        });
        records.mutate_on::<Opened>(|actor, ctx| {
            let opened = ctx.message().clone();
            let (answer, let_go) = actor.model.opened(&opened);
            for who in let_go {
                let conversation = answer.conversation.clone();
                tell::the_asker_meanwhile(actor.handle(), who, LetGone { conversation });
            }
            Reply::pending(async move { opened.asked.send(answer).await })
        });
        records.mutate_on::<TurnBegan>(|actor, ctx| {
            let asked = ctx.reply_envelope();
            let began = ctx.message().clone();
            let turn = began.turn.clone();
            match actor.model.begin(&began) {
                Ok((about, folder)) => {
                    prepare(actor, began, about, folder, asked);
                    Reply::ready()
                }
                Err(error) => Reply::pending(async move {
                    let recorder = Err(error);
                    asked.send(TurnRecorder { turn, recorder }).await;
                }),
            }
        });
        records.mutate_on::<Began>(|actor, ctx| {
            let Began {
                began,
                recording,
                now,
                asked,
            } = ctx.message().clone();
            let recorder = actor.model.recording(&began, &recording, &now);
            let turn = began.turn;
            if recorder.is_err() {
                actor.handle().tracker().spawn(recording.abandon());
            }
            Reply::pending(async move {
                asked.send(TurnRecorder { turn, recorder }).await;
            })
        });
        records.mutate_on_sync::<CallAnswered>(|actor, ctx| {
            actor.model.call_answered(ctx.message());
        });
        records.mutate_on::<TurnOver>(|actor, ctx| {
            let asked = ctx.reply_envelope();
            let over = ctx.message().clone();
            match actor.model.end(&over) {
                Ok(ending) => {
                    finish(actor, over, ending, asked);
                    Reply::ready()
                }
                Err(error) => Reply::pending(async move {
                    let answer = TurnRecorded {
                        conversation: over.conversation,
                        turn: over.turn,
                        result: Err(error),
                    };
                    asked.send(answer).await;
                }),
            }
        });
        records.mutate_on::<WhoDecided>(|actor, ctx| {
            let calls = actor.model.who_decided(ctx.message());
            let asked = ctx.reply_envelope();
            Reply::pending(async move { asked.send(Decided { calls }).await })
        });
        records.act_on::<Unfinished>(|actor, ctx| {
            let going = actor.model.going(&ctx.message().conversation);
            let asked = ctx.reply_envelope();
            Reply::pending(async move { asked.send(going).await })
        });
        records.mutate_on::<MadeWith>(|actor, ctx| {
            let setup = actor.model.made_with(ctx.message());
            let asked = ctx.reply_envelope();
            Reply::pending(async move { asked.send(Earlier { setup }).await })
        });
        records.mutate_on::<Finished>(|actor, ctx| {
            let kept = ctx.message().kept.clone();
            let (asked, left) = actor.model.finished(&kept);
            if let Some(left) = left {
                actor.handle().tracker().spawn(left.finish());
            }
            Reply::pending(async move {
                for who in asked {
                    who.send(kept.clone()).await;
                }
            })
        });
        records.mutate_on::<WhenKept>(|actor, ctx| {
            let asked = ctx.reply_envelope();
            match actor.model.when_kept(ctx.message(), &asked) {
                None => Reply::ready(),
                Some(kept) => Reply::pending(async move { asked.send(kept).await }),
            }
        });
        records.mutate_on_sync::<LetGo>(|actor, ctx| {
            let conversation = ctx.message().conversation.clone();
            let left = actor.model.let_go(&conversation, ctx.reply_envelope());
            if let Some(left) = left {
                actor.handle().tracker().spawn(left.finish());
            }
        });
        records.mutate_on_sync::<SessionDeleted>(|actor, ctx| {
            let conversation = &ctx.message().conversation;
            if let Some(left) = actor.model.deleted(conversation) {
                actor.handle().tracker().spawn(left.finish());
            }
        });
        records.act_on_sync::<ListRecords>(|actor, ctx| {
            let conversation = ctx.message().conversation.clone();
            let folder = actor.model.folder_of(&conversation);
            let asked = ctx.reply_envelope();
            let me = actor.handle().clone();
            actor.handle().tracker().spawn(async move {
                let records = on_record(&me, &conversation, &folder).await.files;
                let listed = RecordsListed {
                    conversation,
                    records,
                };
                asked.send(listed).await;
            });
        });
        records.act_on_sync::<ReadRecord>(|actor, ctx| {
            let ReadRecord { conversation, turn } = ctx.message().clone();
            let folder = actor.model.folder_of(&conversation);
            let asked = ctx.reply_envelope();
            let me = actor.handle().clone();
            actor.handle().tracker().spawn(async move {
                let result = read_whole(&me, &conversation, folder, turn).await;
                asked
                    .send(RecordRead {
                        conversation,
                        result,
                    })
                    .await;
            });
        });
        records.act_on_sync::<ReadContext>(|actor, ctx| {
            let wanted = ctx.message().clone();
            let folder = actor.model.folder_of(&wanted.conversation);
            let asked = ctx.reply_envelope();
            let me = actor.handle().clone();
            actor.handle().tracker().spawn(async move {
                asked.send(look::look(&me, folder, wanted).await).await;
            });
        });
        // A conversation that is still kept is let go of here, so that one
        // without a turn leaves no empty folder.
        records.after_stop(|actor| {
            for kept in actor.model.kept.values() {
                if let Some(mark) = &kept.mark {
                    shelf::leave(&kept.folder, mark);
                }
            }
            Reply::ready()
        });

        records.start().await
    }
}

/// A turn that is over, with what its last steps need.
struct Ending {
    began: TurnBegan,
    recording: Recording,
    now: Now,
    about: KeepConversation,
}

/// A conversation that was let go of, with what is still to do about it.
struct Left {
    conversation: ConversationId,
    folder: PathBuf,
    mark: Option<Arc<OpenMark>>,
    /// Turns that did not end first.
    turns: Vec<Turn>,
    asked: Vec<OutboundEnvelope>,
    /// Where the records are and whom to tell what became of them, when
    /// they are to go.
    remove: Option<(RecordsConfig, BrokerRef)>,
}

impl Left {
    async fn finish(self) {
        let Self {
            conversation,
            folder,
            mark,
            turns,
            asked,
            remove,
        } = self;
        for turn in turns {
            for who in turn.waiting {
                who.send(RecordKept::not(
                    conversation.clone(),
                    turn.began.turn.clone(),
                    RecordsErrorKind::ConversationNotKept,
                ))
                .await;
            }
            if let Stage::Running(recording, _) = turn.stage {
                recording.abandon().await;
            }
        }
        if let Some((config, broker)) = remove {
            remover::remove_and_tell(&config, &broker, conversation.clone(), mark).await;
        } else if let Some(mark) = mark {
            let _ = off_thread(move || shelf::leave(&folder, &mark)).await;
        }
        for who in asked {
            let conversation = conversation.clone();
            tell::the_asker(&who, LetGone { conversation }).await;
        }
    }
}

impl Keeping {
    fn folder_of(&self, conversation: &ConversationId) -> PathBuf {
        self.folder.join(conversation.to_string())
    }

    /// Notes that a conversation is kept. Returns the answer, and who had
    /// asked to let go of it and is overtaken by this.
    fn opened(&mut self, opened: &Opened) -> (ConversationKept, Vec<OutboundEnvelope>) {
        let conversation = opened.about.conversation.clone();
        let kept = self
            .kept
            .entry(conversation.clone())
            .or_insert_with(|| Kept {
                about: opened.about.clone(),
                folder: opened.folder.clone(),
                mark: None,
                last_setup: opened.last_setup.clone(),
                turns: HashMap::new(),
                begun: 0,
                last_kept: None,
                leaving: Vec::new(),
                deleted: false,
            });
        self.last_of_gone
            .retain(|last| last.conversation != conversation);
        let on_disk = kept.about.on_disk;
        kept.about = KeepConversation {
            on_disk,
            ..opened.about.clone()
        };
        // Marked by an earlier request already, unless that failed.
        if kept.mark.is_none() {
            kept.mark.clone_from(&opened.mark);
        }
        let answer = ConversationKept {
            conversation,
            folder: kept.about.on_disk.then(|| kept.folder.clone()),
            last_setup: kept.last_setup.clone(),
        };
        (answer, std::mem::take(&mut kept.leaving))
    }

    /// Takes a turn in, and says what is known of its conversation.
    fn begin(&mut self, began: &TurnBegan) -> Result<(KeepConversation, PathBuf), RecordsError> {
        let kept = self
            .kept
            .get_mut(&began.conversation)
            .filter(|kept| kept.leaving.is_empty() && !kept.deleted)
            .ok_or(RecordsError::new(RecordsErrorKind::ConversationNotKept))?;
        if kept.turns.contains_key(&began.turn) {
            return Err(RecordsError::new(RecordsErrorKind::AlreadyBegun));
        }
        kept.begun += 1;
        let turn = Turn {
            began: began.clone(),
            number: kept.begun,
            stage: Stage::Preparing,
            answered: HashMap::new(),
            waiting: Vec::new(),
        };
        kept.turns.insert(began.turn.clone(), turn);
        Ok((kept.about.clone(), kept.folder.clone()))
    }

    /// The turn's recorder runs. Refused when the conversation was let go
    /// of in the meantime.
    fn recording(
        &mut self,
        began: &TurnBegan,
        recording: &Recording,
        now: &Now,
    ) -> Result<RunRecorder, RecordsError> {
        let turn = self
            .turn(&began.conversation, &began.turn)
            .ok_or(RecordsError::new(RecordsErrorKind::ConversationNotKept))?;
        turn.stage = Stage::Running(recording.clone(), now.clone());
        Ok(recording.recorder.clone())
    }

    fn turn(&mut self, conversation: &ConversationId, turn: &TurnId) -> Option<&mut Turn> {
        self.kept.get_mut(conversation)?.turns.get_mut(turn)
    }

    /// Notes who decided a call. A turn's ID is its own whichever
    /// conversation it belongs to, so that is what it is found by.
    fn call_answered(&mut self, answered: &CallAnswered) {
        let turn = self
            .kept
            .values_mut()
            .find_map(|kept| kept.turns.get_mut(&answered.turn));
        if let Some(turn) = turn {
            turn.answered.insert(
                answered.call.clone(),
                Ruled {
                    by: answered.by,
                    words: answered.words.clone(),
                },
            );
        }
    }

    /// Takes the recorder of a turn that is over, if it has one.
    fn end(&mut self, over: &TurnOver) -> Result<Ending, RecordsError> {
        let kept = self
            .kept
            .get_mut(&over.conversation)
            .ok_or(RecordsError::new(RecordsErrorKind::ConversationNotKept))?;
        let turn = kept
            .turns
            .get_mut(&over.turn)
            .filter(|turn| matches!(turn.stage, Stage::Running(..)))
            .ok_or(RecordsError::new(RecordsErrorKind::NotBegun))?;
        if let RanAsInTheEnd::As(agent) = &over.ran_as {
            turn.began.agent.clone_from(agent);
        }
        match std::mem::replace(&mut turn.stage, Stage::Ending) {
            Stage::Running(recording, now) => Ok(Ending {
                began: turn.began.clone(),
                recording,
                now,
                about: kept.about.clone(),
            }),
            Stage::Preparing | Stage::Ending => Err(RecordsError::new(RecordsErrorKind::NotBegun)),
        }
    }

    fn going(&self, conversation: &ConversationId) -> Going {
        let turns = self.kept.get(conversation).map(|kept| &kept.turns);
        let mut going = Going::default();
        for (id, turn) in turns.into_iter().flatten() {
            match turn.stage {
                Stage::Preparing | Stage::Running(..) => going.running.push(id.clone()),
                Stage::Ending => going.ending.push(id.clone()),
            }
        }
        going
    }

    fn who_decided(&mut self, about: &WhoDecided) -> HashMap<String, Ruled> {
        self.turn(&about.conversation, &about.turn)
            .map(|turn| std::mem::take(&mut turn.answered))
            .unwrap_or_default()
    }

    /// Notes the setup of a turn that is over, and returns the one before.
    /// A turn that asked no model leaves none.
    fn made_with(&mut self, made: &MadeWith) -> Option<Setup> {
        let kept = self.kept.get_mut(&made.conversation)?;
        let earlier = kept.last_setup.clone();
        if made.setup.is_some() {
            kept.last_setup.clone_from(&made.setup);
        }
        earlier
    }

    /// Notes how a write went. Returns who asked about it, and the
    /// conversation when it was only waiting for this to be let go of.
    fn finished(&mut self, finished: &RecordKept) -> (Vec<OutboundEnvelope>, Option<Left>) {
        let Some(kept) = self.kept.get_mut(&finished.conversation) else {
            return (Vec::new(), None);
        };
        let mut asked = Vec::new();
        if let Some(turn) = kept.turns.remove(&finished.turn) {
            asked = turn.waiting;
            // Each turn has its own writer, so an earlier turn can be on
            // disk after a later one. It is not the last for that.
            let last = kept.last_kept.as_ref().map_or(0, |(number, _)| *number);
            if turn.number > last {
                kept.last_kept = Some((turn.number, finished.clone()));
            }
        }
        (asked, self.leave_if_ready(&finished.conversation))
    }

    /// The answer to [`WhenKept`], or `None` when it waits for the write.
    fn when_kept(&mut self, about: &WhenKept, asked: &OutboundEnvelope) -> Option<RecordKept> {
        let WhenKept { conversation, turn } = about;
        let refused = |kind| RecordKept::not(conversation.clone(), turn.clone(), kind);
        let Some(kept) = self.kept.get_mut(conversation) else {
            let mut gone = self.last_of_gone.iter();
            let last = gone.find(|last| last.conversation == *conversation && last.turn == *turn);
            let not_kept = || refused(RecordsErrorKind::ConversationNotKept);
            return Some(last.cloned().unwrap_or_else(not_kept));
        };
        if let Some(turn) = kept.turns.get_mut(turn) {
            turn.waiting.push(asked.clone());
            return None;
        }
        Some(
            kept.last_kept
                .as_ref()
                .map(|(_, kept)| kept.clone())
                .filter(|kept| kept.turn == *turn)
                .unwrap_or_else(|| refused(RecordsErrorKind::NotBegun)),
        )
    }

    fn let_go(&mut self, conversation: &ConversationId, asked: OutboundEnvelope) -> Option<Left> {
        if let Some(kept) = self.kept.get_mut(conversation) {
            kept.leaving.push(asked);
            return self.leave_if_ready(conversation);
        }
        Some(Left {
            conversation: conversation.clone(),
            folder: PathBuf::new(),
            mark: None,
            turns: Vec::new(),
            asked: vec![asked],
            remove: None,
        })
    }

    /// The conversation's session was deleted: it is let go of, and its
    /// records are removed once none is on its way to the disk.
    fn deleted(&mut self, conversation: &ConversationId) -> Option<Left> {
        if let Some(kept) = self.kept.get_mut(conversation) {
            kept.deleted = true;
            return self.leave_if_ready(conversation);
        }
        self.last_of_gone
            .retain(|last| last.conversation != *conversation);
        Some(Left {
            conversation: conversation.clone(),
            folder: self.folder_of(conversation),
            mark: None,
            turns: Vec::new(),
            asked: Vec::new(),
            remove: self.removal(),
        })
    }

    fn removal(&self) -> Option<(RecordsConfig, BrokerRef)> {
        let broker = self.runtime.as_ref()?.ai.runtime().broker();
        Some((self.config.clone()?, broker))
    }

    /// Takes out a conversation that is to be let go of and has no record
    /// on its way to the disk.
    fn leave_if_ready(&mut self, conversation: &ConversationId) -> Option<Left> {
        self.kept.get(conversation).filter(|kept| {
            (kept.deleted || !kept.leaving.is_empty())
                && !kept
                    .turns
                    .values()
                    .any(|turn| matches!(turn.stage, Stage::Ending))
        })?;
        let kept = self.kept.remove(conversation)?;
        if let Some((_, last)) = kept.last_kept.filter(|_| !kept.deleted) {
            remember(&mut self.last_of_gone, last);
        }
        Some(Left {
            conversation: conversation.clone(),
            folder: kept.folder,
            mark: kept.mark,
            turns: kept.turns.into_values().collect(),
            asked: kept.leaving,
            remove: kept.deleted.then(|| self.removal()).flatten(),
        })
    }
}

// -- The work off the mailbox ----------------------------------------------
//
// Each of these runs in a task the actor's stop waits for, and comes back
// as a message.

type Actor = ManagedActor<Started, Keeping>;

/// Marks the conversation as open and reads the setup of its last turn.
fn open(actor: &mut Actor, about: KeepConversation, asked: OutboundEnvelope) {
    let folder = actor.model.folder_of(&about.conversation);
    let looks = about.on_disk && !actor.model.kept.contains_key(&about.conversation);
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let at = folder.clone();
        let (mark, last_setup) = off_thread(move || {
            if !looks {
                return (None, None);
            }
            let mark = OpenMark::take(&at).map(Arc::new);
            if mark.is_some() {
                end_what_was_cut_off(&at);
            }
            (mark, last_setup(&at))
        })
        .await
        .unwrap_or((None, None));
        me.send(Opened {
            about,
            folder,
            mark,
            last_setup,
            asked,
        })
        .await;
    });
}

/// Starts the recorder and the writer of a turn.
fn prepare(
    actor: &mut Actor,
    began: TurnBegan,
    about: KeepConversation,
    folder: PathBuf,
    asked: OutboundEnvelope,
) {
    let Some(runtime) = actor.model.runtime.clone() else {
        return;
    };
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let secrets = runtime.ai.secrets().await.to_vec();
        let live = LiveSecrets::of(&runtime.ai);
        let files = Files {
            record: about.on_disk.then(|| file_of(&folder, &began.turn)),
            trajectory: None,
            secrets,
            live,
        };
        let recording = Recording::start(&runtime.ai, began.turn.clone(), files).await;
        let now = runtime.now().await;
        recording
            .keep_as_it_goes(&runtime.describe(&about, &began, &now, None))
            .await;
        // The turn is known to be recorded before anyone is told so.
        me.send(Began {
            began,
            recording,
            now,
            asked,
        })
        .await;
    });
}

/// Finishes the record of a turn that is over: reads it, says what it
/// holds, writes it and makes room for it.
fn finish(actor: &mut Actor, over: TurnOver, ending: Ending, asked: OutboundEnvelope) {
    let Some(runtime) = actor.model.runtime.clone() else {
        return;
    };
    let folder = actor.model.folder_of(&over.conversation);
    let on_disk = ending.about.on_disk;
    let file = on_disk.then(|| file_of(&folder, &over.turn));
    // Every conversation kept here is spared, one whose mark could not be
    // taken too.
    let spare: Vec<PathBuf> = actor
        .model
        .kept
        .values()
        .map(|kept| kept.folder.clone())
        .collect();
    let shelf = actor.model.shelf.clone();
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let report_to = ending.about.report_to.clone();
        let taken = runtime.take(&me, &over, ending).await;
        let result = match &taken {
            Ok(taken) => Ok(what_it_holds(&me, &over, taken, file.clone()).await),
            Err(error) => Err(error.clone()),
        };
        let TurnOver {
            conversation, turn, ..
        } = over;
        let recorded = TurnRecorded {
            conversation: conversation.clone(),
            turn: turn.clone(),
            result,
        };
        if let Some(report_to) = &report_to {
            report_to.send(recorded.clone()).await;
        }
        asked.send(recorded).await;

        let result = match taken {
            Ok(taken) => match taken.keep(LONGEST_WRITE).await {
                Ok(_) => Ok(file),
                Err(error) => Err(RecordsError::new(RecordsErrorKind::NotWritten {
                    why: error.to_string(),
                })),
            },
            Err(error) => Err(error),
        };
        let tidied = match (&shelf, &result) {
            (Some(shelf), Ok(Some(_))) => shelf::tidy(shelf, spare).await,
            _ => Tidied::default(),
        };
        let kept = RecordKept {
            conversation,
            turn,
            result,
            removed: tidied.removed,
            removed_bytes: tidied.bytes,
        };
        if let Some(report_to) = report_to {
            report_to.send(kept.clone()).await;
        }
        me.send(Finished { kept }).await;
    });
}

/// What a front end is told of a record.
async fn what_it_holds(
    records: &ActorHandle,
    over: &TurnOver,
    taken: &Taken,
    file: Option<PathBuf>,
) -> Recorded {
    let receipt = TurnReceipt::of(&over.turn, &taken.record);
    let made = MadeWith {
        conversation: over.conversation.clone(),
        setup: taken.setups.first().cloned(),
    };
    Recorded {
        record: Arc::new(taken.record.clone()),
        receipt,
        earlier_setup: records.ask(made).await.unwrap_or_default().setup,
        file,
    }
}

impl Runtime {
    /// Takes a turn's record from its recorder and completes it.
    async fn take(
        &self,
        records: &ActorHandle,
        over: &TurnOver,
        ending: Ending,
    ) -> Result<Taken, RecordsError> {
        // What the desk said of the turn's calls was broadcast. Once this
        // returns it is in the records' mailbox, ahead of the question.
        let _ = self.ai.runtime().broker().ask(FlushBroadcasts).await;
        let who = WhoDecided {
            conversation: over.conversation.clone(),
            turn: over.turn.clone(),
        };
        let decided = records.ask(who).await.unwrap_or_default();
        let Ending {
            began,
            recording,
            now,
            about,
        } = ending;
        let meta = self.describe(&about, &began, &now, Some(&over.ending));
        let mut taken = recording.take(&meta).await.map_err(|error| {
            RecordsError::new(RecordsErrorKind::NotTaken {
                why: error.to_string(),
            })
        })?;
        say_who_decided(&mut taken.record, &decided.calls, self.ai.approvals());
        Ok(taken)
    }

    /// The settings in force at this moment, read once for a turn, as it
    /// begins. The configuration is the keeper's and the approval mode the
    /// desk's: either can have changed since the runtime started, and
    /// either can change again before the turn is over.
    async fn now(&self) -> Now {
        let config = self.ai.config_keeper().ask(ReadConfig).await;
        Now {
            config: config.unwrap_or_else(|error| {
                tracing::debug!(%error, "the settings a turn ran under could not be read");
                ConfigNow {
                    config: Arc::default(),
                    file: None,
                }
            }),
            approval: match self.ai.approvals() {
                Some(approvals) => approvals.mode().await,
                None => None,
            },
        }
    }

    /// What the record says of the turn, at whatever point it is written.
    fn describe<'a>(
        &self,
        about: &'a KeepConversation,
        began: &'a TurnBegan,
        now: &Now,
        ending: Option<&TurnEnding>,
    ) -> RunMeta<'a> {
        let (status, error, stop_reason, answer) = match ending {
            None => (RunStatus::Running, None, None, None),
            Some(TurnEnding::Answered { text, stop_reason }) => (
                RunStatus::Completed,
                None,
                Some(*stop_reason),
                Some(serde_json::json!({ "text": text })),
            ),
            Some(TurnEnding::Failed { why }) => (RunStatus::Failed, Some(why.clone()), None, None),
            Some(TurnEnding::Stopped) => (RunStatus::Stopped, None, None, None),
        };
        let ai = &self.ai;
        let config = &now.config.config;
        let provider = began
            .provider
            .as_deref()
            .unwrap_or_else(|| ai.default_provider_name());
        RunMeta {
            id: began.turn.to_string(),
            acton_ai_version: env!("CARGO_PKG_VERSION"),
            command: "chat",
            job: "chat",
            session: about.session.as_deref(),
            agent: began.agent.as_ref(),
            status,
            error,
            stop_reason,
            answer,
            provider: ProviderMeta::from_config(ai, config, provider),
            settings: Settings {
                max_tool_rounds: ai.default_max_tool_rounds(),
                workspace: about.workspace.clone(),
                approval: now.approval.unwrap_or(about.approval),
                sandbox: ai.sandbox_config().is_some(),
                instruction_files: began.context_sources.clone(),
                memory: about.memory.clone(),
                tool_history: about.tool_history,
            },
            // The message is the turn's input, as a job's piped text is its
            // run's: a case made from the turn reads it from here.
            input: Input {
                params: std::collections::BTreeMap::new(),
                stdin: Some(&began.message),
            },
            eval: None,
            config: ConfigMeta {
                // Absolute, so the record still says which file after it has
                // been moved away from the directory the run started in.
                file: now
                    .config
                    .file
                    .as_ref()
                    .map(|file| std::path::absolute(file).unwrap_or_else(|_| file.clone())),
                effective: config.as_ref().clone(),
            },
            platform: Platform::current(),
        }
    }
}

/// Fills in who decided each call.
///
/// The desk said so of the calls it ruled on. A call that never reached it
/// was stopped or let through by the tool policy, or, in a runtime without
/// a desk, by the application's own hook.
fn say_who_decided(
    record: &mut RunRecord,
    answered: &HashMap<String, Ruled>,
    desk: Option<&Approvals>,
) {
    // What the person answered to a question of the tool's own comes before
    // who let the tool ask it.
    let calls = record.tool_calls.iter_mut();
    for call in calls.filter(|call| call.answered.is_none()) {
        let ruled = answered.get(&call.id);
        call.words = ruled.and_then(|ruled| ruled.words.clone());
        call.answered = ruled.map(|ruled| ruled.by).or_else(|| {
            let decider = Decider::named(&call.decided_by)?;
            let program = decider == Decider::Callback && desk.is_none();
            receipt::by_rule(decider).or(program.then_some(DecidedBy::Program))
        });
    }
}

/// Adds how a conversation's last write went, in the place of the oldest
/// once [`GONE_REMEMBERED`] are there.
fn remember(gone: &mut VecDeque<RecordKept>, last: RecordKept) {
    if gone.len() == GONE_REMEMBERED {
        gone.pop_front();
    }
    gone.push_back(last);
}

// -- The files -------------------------------------------------------------

/// Where the record of a turn goes. A turn's ID sorts by when the turn
/// began, so the files of a conversation list in the order its turns ran.
fn file_of(folder: &Path, turn: &TurnId) -> PathBuf {
    folder.join(format!("{turn}.json"))
}

/// The records in a conversation's folder, oldest first.
fn records_in(folder: &Path) -> Vec<RecordFile> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut records: Vec<RecordFile> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|kind| kind == "json"))
        .filter_map(|file| {
            let turn: TurnId = file.file_stem()?.to_str()?.parse().ok()?;
            Some(RecordFile {
                turn,
                file,
                running: false,
            })
        })
        .collect();
    records.sort_by(|a, b| a.file.cmp(&b.file));
    records
}

fn read_record(folder: &Path, turn: TurnId) -> Result<Option<StoredRecord>, RecordsError> {
    let file = file_of(folder, &turn);
    if !file.exists() {
        return Ok(None);
    }
    let unread = |why: String| {
        RecordsError::new(RecordsErrorKind::NotRead {
            file: file.clone(),
            why,
        })
    };
    let stored = std::fs::read(&file).map_err(|error| unread(error.to_string()))?;
    let record = serde_json::from_slice(&stored).map_err(|error| unread(error.to_string()))?;
    Ok(Some(StoredRecord {
        turn,
        record: Arc::new(record),
        file,
        running: false,
    }))
}

async fn still_going(records: &ActorHandle, conversation: &ConversationId) -> Going {
    let conversation = conversation.clone();
    // An actor that is stopping answers nothing, and its turns are over.
    let going = records.ask(Unfinished { conversation }).await;
    going.unwrap_or_default()
}

/// What a conversation has on record.
pub(super) struct OnRecord {
    /// Its records, oldest first, each with whether its turn still runs.
    pub(super) files: Vec<RecordFile>,
    /// The turns that still run. One that just began has no file yet.
    pub(super) running: Vec<TurnId>,
}

/// Lists a conversation's records. A turn that is over is among them, also
/// one that ended a moment ago: the first write of a quick turn can still be
/// on its way to the disk when everyone was told that the turn is over.
pub(super) async fn on_record(
    records: &ActorHandle,
    conversation: &ConversationId,
    folder: &Path,
) -> OnRecord {
    let list = || {
        let folder = folder.to_path_buf();
        async move {
            off_thread(move || records_in(&folder))
                .await
                .unwrap_or_default()
        }
    };
    // Asked before the files are listed: what is written by now is listed.
    let ending = still_going(records, conversation).await.ending;
    let mut files = list().await;
    let is_listed = |turn: &TurnId| files.iter().any(|file| file.turn == *turn);
    let unwritten: Vec<TurnId> = ending.into_iter().filter(|turn| !is_listed(turn)).collect();
    if !unwritten.is_empty() {
        for turn in unwritten {
            written(records, conversation, turn).await;
        }
        files = list().await;
    }
    // Asked after they were listed: a turn that ended in the meantime is no
    // longer running.
    let running = still_going(records, conversation).await.running;
    for file in &mut files {
        file.running = running.contains(&file.turn);
    }
    OnRecord { files, running }
}

/// Waits for the last write of a turn that is over. However it went, what is
/// on disk then is all there is.
async fn written(records: &ActorHandle, conversation: &ConversationId, turn: TurnId) {
    let _ = records.ask(WhenKept::new(conversation.clone(), turn)).await;
}

/// Reads a record, the last one unless `turn` is named, and says whether its
/// turn still runs.
///
/// A file that says `running` can be of a turn that runs, of one that ended
/// a moment ago, and of one whose program ended in the middle of it. Only
/// the actor can tell the first from the others. The second is read again
/// once it is written, and so is one that has no file yet.
pub(super) async fn read_whole(
    records: &ActorHandle,
    conversation: &ConversationId,
    folder: PathBuf,
    turn: Option<TurnId>,
) -> Result<Option<StoredRecord>, RecordsError> {
    let turn = match turn {
        Some(turn) => turn,
        None => {
            let OnRecord { mut files, running } = on_record(records, conversation, &folder).await;
            let is_listed = |turn: &TurnId| files.iter().any(|file| file.turn == *turn);
            if !running.iter().all(is_listed) {
                return Err(RecordsErrorKind::JustBegan.into());
            }
            match files.pop() {
                Some(last) => last.turn,
                None => return Ok(None),
            }
        }
    };
    let read = || {
        let (folder, turn) = (folder.clone(), turn.clone());
        async move {
            off_thread(move || read_record(&folder, turn))
                .await
                .unwrap_or_else(|why| Err(RecordsError::new(RecordsErrorKind::NotTaken { why })))
        }
    };
    let found = read().await?;
    if found.as_ref().is_some_and(|stored| !stored.is_unfinished()) {
        return Ok(found);
    }
    let going = still_going(records, conversation).await;
    if going.running.contains(&turn) {
        let mut stored = found.ok_or(RecordsErrorKind::JustBegan)?;
        stored.running = true;
        return Ok(Some(stored));
    }
    if going.ending.contains(&turn) {
        written(records, conversation, turn.clone()).await;
    }
    read().await
}

/// Ends the records in `folder` that say `running`. Call it with the
/// folder's [mark](OpenMark): then nobody runs those turns, so their program
/// ended first. Each keeps the time it was last written with as its end.
///
/// It goes back from the newest and no further than to one that is over,
/// because every record before that had a program after it.
fn end_what_was_cut_off(folder: &Path) {
    for RecordFile { file, .. } in records_in(folder).iter().rev() {
        let stored = std::fs::read(file).ok();
        // Read as what it is and not as a `RunRecord`, so that nothing is
        // lost of one that a later version wrote.
        let record = stored.and_then(|stored| serde_json::from_slice(&stored).ok());
        let Some(mut record) = record.filter(says_it_runs) else {
            return;
        };
        record["meta"]["status"] = serde_json::json!(RunStatus::CutOff);
        // Its secrets were taken out when it was written.
        if let Err(error) = write_whole(file, "run record", &record, &[]) {
            tracing::warn!(%error, "the record of a turn that was cut off still says it runs");
        }
    }
}

fn says_it_runs(record: &serde_json::Value) -> bool {
    record["meta"]["status"] == serde_json::json!(RunStatus::Running)
}

/// The setup the conversation's last recorded turn was made with.
fn last_setup(folder: &Path) -> Option<Setup> {
    records_in(folder)
        .iter()
        .rev()
        .take(RECORDS_READ_FOR_A_SETUP)
        .filter_map(|record| std::fs::read(&record.file).ok())
        .find_map(|stored| setup::read(&stored))
}

/// Runs work that waits on a disk where that holds up nothing else.
pub(super) async fn off_thread<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    runtime::task::spawn_blocking(work)
        .await
        .map_err(|error| format!("the work was cut short: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::ActorHost;
    use crate::record::{ContextSent, WhichTurn};

    /// Stands in for the actor at the moment a turn is over and its record
    /// is not on disk yet. The record is written when someone waits for it.
    #[acton_actor]
    struct StillWriting {
        folder: PathBuf,
        ending: Vec<TurnId>,
        running: Vec<TurnId>,
    }

    fn put(folder: &Path, turn: &TurnId, said: &str) {
        let record = serde_json::json!({
            "schemaVersion": crate::record::RUN_RECORD_SCHEMA_VERSION,
            "started_at": "2026-01-02T03:04:05.000Z",
            "finished_at": "2026-01-02T03:04:06.000Z",
            "duration_ms": 1,
            "meta": { "status": "completed", "input": { "stdin": said } },
            "usage": crate::messages::Usage::default(),
            "cost": null,
            "tools": [],
            "sampling": null,
            "messages": [],
            "rounds": [],
            "tool_calls": [],
        });
        std::fs::write(file_of(folder, turn), record.to_string()).expect("written");
    }

    async fn still_writing(
        app: &mut ActorRuntime,
        folder: &Path,
        ending: &TurnId,
        running: &TurnId,
    ) -> ActorHandle {
        let mut actor = app.new_actor::<StillWriting>();
        actor.model.folder = folder.to_path_buf();
        actor.model.ending = vec![ending.clone()];
        actor.model.running = vec![running.clone()];
        actor.act_on::<Unfinished>(|actor, ctx| {
            let going = Going {
                running: actor.model.running.clone(),
                ending: actor.model.ending.clone(),
            };
            let asked = ctx.reply_envelope();
            Reply::pending(async move { asked.send(going).await })
        });
        actor.mutate_on::<WhenKept>(|actor, ctx| {
            let WhenKept { conversation, turn } = ctx.message().clone();
            put(&actor.model.folder, &turn, "the last one");
            actor.model.ending.clear();
            let kept = RecordKept::not(conversation, turn, RecordsErrorKind::NotBegun);
            let asked = ctx.reply_envelope();
            Reply::pending(async move { asked.send(kept).await })
        });
        actor.start().await
    }

    /// What a person asks for right after a turn is that turn, however slow
    /// the disk is, and not the one before.
    #[tokio::test]
    async fn a_turn_that_just_ended_is_the_last_one_before_its_file_is_there() {
        let (_host, mut app) = ActorHost::launch().await.expect("up");
        let chat = ConversationId::new();
        let mut turns: Vec<TurnId> = (0..3).map(|_| TurnId::new()).collect();
        turns.sort_by_key(ToString::to_string);
        let [one, two, three] = &turns[..] else {
            panic!("three turns");
        };
        let folder = || {
            let folder = tempfile::tempdir().expect("a folder");
            put(folder.path(), one, "the first one");
            folder
        };

        let at = folder();
        let records = still_writing(&mut app, at.path(), two, three).await;
        let asked = ReadContext::last(chat.clone());
        let last = look::look(&records, at.path().to_path_buf(), asked).await;
        let last = last.at.expect("a turn");
        assert_eq!((&last.turn, last.earlier.as_ref()), (two, Some(one)));
        assert_eq!(last.message.as_deref(), Some("the last one"));

        let mut asked = ReadContext::last(chat.clone());
        asked.which = WhichTurn::This(three.clone());
        let running = look::look(&records, at.path().to_path_buf(), asked).await;
        let running = running.at.expect("it is known");
        assert_eq!(running.sent, ContextSent::StillRuns);

        let at = folder();
        let records = still_writing(&mut app, at.path(), two, three).await;
        let read = |named| read_whole(&records, &chat, at.path().to_path_buf(), named);
        let just_ended = read(Some(two.clone())).await;
        let just_ended = just_ended.expect("it reads").expect("it is on record");
        assert_eq!(&just_ended.turn, two);
        // The one after it has begun and has no file: the turn before it is
        // not given in its place.
        for named in [None, Some(three.clone())] {
            let began = read(named).await.expect_err("nothing of it is there");
            assert_eq!(began.kind, RecordsErrorKind::JustBegan);
        }

        let at = folder();
        let records = still_writing(&mut app, at.path(), two, three).await;
        let listed = on_record(&records, &chat, at.path()).await;
        let listed: Vec<_> = listed.files.into_iter().map(|file| file.turn).collect();
        assert_eq!(listed, [one.clone(), two.clone()]);
        app.shutdown_all().await.expect("a clean shutdown");
    }

    /// The desk let the tool ask. What the person then answered to the
    /// tool is the word the record keeps.
    #[test]
    fn an_answer_to_the_tool_itself_is_not_replaced_by_who_let_it_ask() {
        let call = |id: &str, answered: Option<DecidedBy>| {
            serde_json::json!({
                "turn_id": "turn", "round": 0, "id": id, "name": "asks", "arguments": {},
                "arguments_run": null, "decision": "refused", "decided_by": "callback",
                "answered": answered, "started_at": "2026-01-02T03:04:05.000Z",
                "duration_ms": 1, "result": { "ok": null },
            })
        };
        let folder = tempfile::tempdir().expect("a folder");
        let turn = TurnId::new();
        put(folder.path(), &turn, "hello");
        let text = std::fs::read_to_string(file_of(folder.path(), &turn)).expect("it reads");
        let mut record: RunRecord = serde_json::from_str(&text).expect("a record");
        record.tool_calls = [
            call("asked", Some(DecidedBy::Declined)),
            call("plain", None),
        ]
        .map(|call| serde_json::from_value(call).expect("a call"))
        .into();
        let listed = || Ruled {
            by: DecidedBy::Listed,
            words: None,
        };
        let ruled = ["asked", "plain"].map(|id| (id.to_string(), listed()));

        say_who_decided(&mut record, &ruled.into(), None);

        let who: Vec<_> = record.tool_calls.iter().map(|call| call.answered).collect();
        assert_eq!(who, [Some(DecidedBy::Declined), Some(DecidedBy::Listed)]);
    }

    /// Each turn has its own writer, so the disk can finish them in any
    /// order. The last is the one that began last.
    #[test]
    fn a_turn_written_late_does_not_take_the_place_of_the_last() {
        let chat = ConversationId::new();
        let mut keeping = Keeping::default();
        let kept = Kept {
            about: KeepConversation::new(chat.clone(), "work"),
            folder: PathBuf::new(),
            mark: None,
            last_setup: None,
            turns: HashMap::new(),
            begun: 0,
            last_kept: None,
            leaving: Vec::new(),
            deleted: false,
        };
        keeping.kept.insert(chat.clone(), kept);
        let [first, last] = [TurnId::new(), TurnId::new()];
        for turn in [&first, &last] {
            let began = TurnBegan::new(chat.clone(), turn.clone(), "hello");
            keeping.begin(&began).expect("it begins");
        }
        for turn in [&last, &first] {
            keeping.finished(&RecordKept {
                conversation: chat.clone(),
                turn: turn.clone(),
                result: Ok(None),
                removed: 0,
                removed_bytes: 0,
            });
        }
        let kept = keeping.kept[&chat].last_kept.as_ref();
        assert_eq!(kept.map(|(_, kept)| &kept.turn), Some(&last));
    }

    #[test]
    fn only_the_conversations_let_go_of_last_are_remembered() {
        let mut gone = VecDeque::new();
        let written = |_| RecordKept {
            conversation: ConversationId::new(),
            turn: TurnId::new(),
            result: Ok(None),
            removed: 0,
            removed_bytes: 0,
        };
        let all: Vec<_> = (0..GONE_REMEMBERED + 2).map(written).collect();
        for last in &all {
            remember(&mut gone, last.clone());
        }
        assert_eq!(gone.len(), GONE_REMEMBERED);
        assert_eq!(gone[0].conversation, all[2].conversation);
    }
}
