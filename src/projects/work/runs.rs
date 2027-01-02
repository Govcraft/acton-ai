//! One task at work: its worktree, its runtime and its chat, and the actor
//! that holds them.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;
use runtime::sync::watch;

use super::check::{times_sent_back, CheckBy, CheckCame, CheckStep, Checks};
use super::checker;
use super::coordinator::{self, CoordinatorTools};
use super::earlier::{self, EarlierChange};
use super::files::{Broke, ChangeTask, Changed, TaskKept};
use super::fitted;
use super::from_task::{self, Source};
use super::steps::Doer;
use super::task::{EndedBy, Task, TaskStage, COORDINATOR};
use super::{TaskError, TaskNow};
use crate::accounting::allowances::{
    AllowanceEnded, AllowanceOpened, CloseAllowance, OpenAllowance, Used,
};
use crate::accounting::{Allowance, SpendCarried};
use crate::agents::ChosenAgent;
use crate::approval::desk::{Allowed, Approvals};
use crate::clock::TimeSource;
use crate::config::conversation::Finds;
use crate::config::ActonAIConfig;
use crate::conversation::{Conversation, DEFAULT_SYSTEM_PROMPT};
use crate::facade::{ActonAI, ActonAIBuilder};
use crate::instructions::{
    AgentInstructions, InstructionFiles, InstructionFilesConfig, InstructionsView,
};
use crate::llm::SamplingParams;
use crate::memory::ReleaseSession;
use crate::projects::folders::Standing;
use crate::projects::ProjectFile;
use crate::prompt::{BackgroundTurn, CHAT_MAX_TOOL_ROUNDS};
use crate::record::{KeepConversation, RecordsConfig, TurnRecords};
use crate::safe_defaults::SafeStart;
use crate::session::asked::Presence;
use crate::session::chat::{Submit, TryAgain, CLOSE_LIMIT};
use crate::session::errand::{Errand, ErrandOver, StopErrand, YourTurn};
use crate::session::note::{AnsweredBy, Ending};
use crate::session::open::{OpenChat, OpenError, OpenErrorKind, OpenedChat};
use crate::session::row::{Answer, AskedBy, Question, Row, RowId, What};
use crate::session::sessions::{OpenSession, Session, Sessions};
use crate::session::view::{Retry, View};
use crate::shell::ShellOptions;
use crate::tell;
use crate::tools::builtins::BuiltinTools;
use crate::types::{AllowanceId, ChangeId, ProjectVisitId, WorktreeId};
use crate::worktrees::{
    AgentAnswered, AnswerNoted, ChangePutBack, FitToBranch, Fitted, ListWorktrees, LookAtChange,
    MakeWorktree, NotFitted, NotMade, NotMerged, PutChangeBack, RestWorktree, SwapVersions,
    UseWorktree, Worktree, WorktreesConfig,
};

/// The most characters of an answer that are kept with the task.
const MOST_SAID: usize = 4000;

/// The most characters that are left out of them to begin with a whole line.
const MOST_LEFT_OUT: usize = 200;

/// How often what a task uses is written down while it works. A program that
/// is killed forgets what was used since.
const KEPT_EVERY: Duration = Duration::from_secs(10);

/// The most messages after the first that are kept with a task.
const MOST_LATER: usize = 50;

/// The built-in tools that a task that only looks goes without.
const CHANGES_FILES: [&str; 3] = ["write_file", "edit_file", "bash"];

/// How long a task that stops waits for those who hold its runtime.
const HELD_FOR: Duration = Duration::from_secs(10);

/// How long a chat may need to take up what its agent did not finish.
const TAKES_UP_LIMIT: Duration = Duration::from_secs(10);

/// How long a task waits until an answer of its agent is noted.
const NOTED_WITHIN: Duration = Duration::from_secs(10);

/// How long a worktree's step may take: a merge waits for the ones before.
pub(super) const GIT_LIMIT: Duration = Duration::from_secs(30 * 60);

type Starts = dyn Fn(SafeStart) -> SafeStart + Send + Sync;
type Adds = dyn Fn(ActonAIBuilder) -> ActonAIBuilder + Send + Sync;

/// What of the `AGENTS.md` files an agent is told.
#[derive(Clone, Debug)]
enum Instructs {
    Nothing,
    /// Those that the person agreed to. They are asked about others.
    Asked(InstructionFilesConfig),
    /// All of them.
    Unasked,
}

/// What an application gives to the tasks of its projects.
#[derive(Clone)]
#[must_use]
pub struct WorkConfig {
    pub(super) ai: ActonAI,
    config: ActonAIConfig,
    pub(super) store: ActorHandle,
    pub(super) agents: ActorHandle,
    pub(super) tasks: PathBuf,
    worktrees: PathBuf,
    pub(super) home: PathBuf,
    /// Where it is kept what the person answered about commands.
    pub(super) agreed: Option<PathBuf>,
    /// The program in whose process a check runs, where it is not this one.
    pub(super) worker: Option<PathBuf>,
    system: String,
    records: Option<RecordsConfig>,
    instructions: Instructs,
    /// Whether somebody can answer what a task asks.
    is_attended: bool,
    starts: Option<Arc<Starts>>,
    adds: Option<Arc<Adds>>,
    pub(super) time: TimeSource,
}

impl fmt::Debug for WorkConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkConfig")
            .field("tasks", &self.tasks)
            .field("worktrees", &self.worktrees)
            .finish_non_exhaustive()
    }
}

impl WorkConfig {
    /// Tasks whose runtimes are launched beside `ai` from `config`, which is
    /// its own configuration, with the sandbox, the tool rules and the MCP
    /// servers that the tasks go by.
    ///
    /// Their chats are saved in `store`, a
    /// [`MemoryStore`](crate::memory::MemoryStore), and `agents` is the
    /// [`AgentKeeper`](crate::agents::AgentKeeper) that knows who there is.
    /// `tasks` and `worktrees` are where both are kept: give all programs of
    /// a person the same, [`default_place`](super::default_place) and
    /// [`WorktreesConfig::default_place`], and a store of
    /// [`chats_of`](super::chats_of) the tasks.
    pub fn new(
        ai: &ActonAI,
        config: ActonAIConfig,
        store: &ActorHandle,
        agents: &ActorHandle,
        tasks: impl Into<PathBuf>,
        worktrees: impl Into<PathBuf>,
    ) -> Self {
        Self {
            ai: ai.clone(),
            config,
            store: store.clone(),
            agents: agents.clone(),
            tasks: tasks.into(),
            worktrees: worktrees.into(),
            home: dirs::home_dir().unwrap_or_default(),
            agreed: None,
            worker: None,
            system: DEFAULT_SYSTEM_PROMPT.to_string(),
            records: None,
            instructions: Instructs::Nothing,
            is_attended: true,
            starts: None,
            adds: None,
            time: ai.time_source().clone(),
        }
    }

    /// What stands for `~` in the folders of a project.
    pub fn home(mut self, folder: impl Into<PathBuf>) -> Self {
        self.home = folder.into();
        self
    }

    /// Keeps in `file` what the person answers about the commands that
    /// [check](super::TaskCheck) the tasks' work. Programs that share it, as
    /// with [`shared_file`](crate::agreements::shared_file), ask once.
    /// Without this nobody can agree to one, and none runs.
    pub fn agreed_in(mut self, file: impl Into<PathBuf>) -> Self {
        self.agreed = Some(file.into());
        self
    }

    /// Runs the commands that check the tasks' work from `worker`, a program
    /// whose `main` begins with [`run_if_sandbox_child`]. That one stops the
    /// command when this program is killed.
    ///
    /// Without this it is a second copy of this program, if its own `main`
    /// does that. If not, and on other systems than Windows, nobody can see
    /// to it. A command that failed is then not run again
    /// [without the agent's change](super::Undecided::NotKnownWithout).
    ///
    /// [`run_if_sandbox_child`]: crate::tools::sandbox::process::runner::run_if_sandbox_child
    pub fn checks_run_by(mut self, worker: impl Into<PathBuf>) -> Self {
        self.worker = Some(worker.into());
        self
    }

    /// The system prompt that comes before what the project says. Without
    /// this it is the [default](DEFAULT_SYSTEM_PROMPT).
    pub fn system(mut self, prompt: impl Into<String>) -> Self {
        self.system = prompt.into();
        self
    }

    /// Records each turn, as [`TurnRecords`] does.
    pub fn records(mut self, config: RecordsConfig) -> Self {
        self.records = Some(config);
        self
    }

    /// Gives the agents what the project's folder has in its `AGENTS.md`
    /// files. Name no folder in `config`. The files that count are those of
    /// the project's own folder, also for an agent in a worktree, so that
    /// the person answers about each once.
    pub fn instructions(mut self, config: InstructionFilesConfig) -> Self {
        self.instructions = Instructs::Asked(config);
        self
    }

    /// The same without a question: the files are used as they are, as in a
    /// run that nobody watches. The last of the two that is called holds.
    pub fn instructions_unasked(mut self) -> Self {
        self.instructions = Instructs::Unasked;
        self
    }

    /// Says that nobody can answer what a task asks, as in a script. A call
    /// that would have to be asked about is refused, and the agent is told
    /// so. Without this, a question waits for the person in the task's chat.
    pub fn unattended(mut self) -> Self {
        self.is_attended = false;
        self
    }

    /// Says more about the safe start of each task, such as which files are
    /// the application's own. Its folder, its tools and who is asked are set.
    pub fn starting(
        mut self,
        change: impl Fn(SafeStart) -> SafeStart + Send + Sync + 'static,
    ) -> Self {
        self.starts = Some(Arc::new(change));
        self
    }

    /// Adds to the builder of each task's runtime what no configuration
    /// says, such as a client of the application's own. A provider that it
    /// adds is not held against those that may see the project.
    pub fn adding(
        mut self,
        change: impl Fn(ActonAIBuilder) -> ActonAIBuilder + Send + Sync + 'static,
    ) -> Self {
        self.adds = Some(Arc::new(change));
        self
    }

    /// Whether somebody can answer what is asked.
    pub(super) const fn is_attended(&self) -> bool {
        self.is_attended
    }

    /// The worktrees of the checkout that `folder` is in.
    pub(super) fn worktrees_of(&self, folder: &Path) -> WorktreesConfig {
        let config = WorktreesConfig::new(folder, &self.worktrees);
        let config = config.time_source(self.time.clone());
        let closed = self.kept_apart().into_iter();
        closed.fold(config, WorktreesConfig::closed)
    }

    /// Where a sign-in is, and what the application keeps for itself. No
    /// task works in there, and none gets a copy of it.
    pub(super) fn kept_apart(&self) -> Vec<PathBuf> {
        let start = SafeStart::new(&self.home);
        let start = match &self.starts {
            Some(change) => change(start),
            None => start,
        };
        let held = self.ai.safeguards();
        let mut apart = start.kept_apart();
        apart.extend(held.closed.into_iter().chain(held.shielded));
        apart.push(self.tasks.clone());
        apart.sort();
        apart.dedup();
        apart
    }

    /// What a command of the person's is tried in, in `folder`: as the agent
    /// of a task would have it there. Nobody answers anything in it, so it
    /// needs no server and no word of how large a model's window is.
    pub(super) async fn runtime_to_try_in(
        &self,
        folder: &Path,
        others: &[PathBuf],
    ) -> Result<ActonAI, TaskError> {
        let start = SafeStart::new(folder).unattended();
        let start = others.iter().fold(start, SafeStart::also_reads);
        let start = match &self.starts {
            Some(change) => change(start),
            None => start,
        };
        let mut config = started_in(self.config.clone(), folder, folder);
        config.mcp_servers.clear();
        let builder = ActonAI::builder().app_name("acton-ai");
        let builder = builder.safe_start(config, start).map_err(not_started)?;
        let builder = match &self.adds {
            Some(adds) => adds(builder),
            None => builder,
        };
        let builder = builder
            // Nobody asks it anything here.
            .default_provider(self.ai.default_provider_name())
            .without_context_window()
            .shield_from_tools(&self.tasks)
            .beside(&self.ai);
        builder.launch().await.map_err(not_started)
    }

    /// The configuration of one task, with the providers alone that may see
    /// the project.
    fn config_for(&self, project: &ProjectFile, writes: bool) -> ActonAIConfig {
        let mut config = self.config.clone();
        config.providers.retain(|entry, provider| {
            let is_whole = project.may_be_seen_by(entry);
            provider
                .models
                .retain(|model, _| project.may_be_seen_by(&format!("{entry}/{model}")));
            // One that may only be asked for a further model stays for that.
            is_whole || project.names_a_model_of(entry)
        });
        let is_there = |name: &String| config.providers.contains_key(name);
        config.default_provider = config.default_provider.take().filter(is_there);
        if !writes {
            // Nobody here knows what their tools do.
            config.mcp_servers.clear();
        }
        // A process has one of each, and the application has it.
        config.introspection = None;
        config.checkpoint = None;
        config
    }
}

/// A task that is open in this program.
///
/// Draw its chat from the [`session`](Self::session), and answer its
/// questions there. Leave closing it to [`StopTask`](super::StopTask).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TaskRuns {
    /// The task's own runtime.
    pub ai: ActonAI,
    /// The [`Sessions`] of that runtime.
    pub sessions: ActorHandle,
    /// Its chat.
    pub session: Session,
    /// What the model is given of it. Only the session sends to it.
    pub conversation: Conversation,
    /// The folder its tools work in.
    pub folder: PathBuf,
    /// The instruction files of the chat, which can ask the person something
    /// before the task goes on. `None` where the agents are given none.
    pub instructions: Option<TaskInstructions>,
    /// Whether somebody took the files of its worktree away before
    /// ([`Worktree::lost_files`]), so that the agent may speak of changes that
    /// aren't there.
    pub lost_files: bool,
    /// While somebody can answer what the task asks, its questions wait.
    _person: Option<Arc<Presence>>,
    /// Knows who [holds the runtime](Self::hold_runtime).
    held: Arc<tokio::sync::watch::Sender<()>>,
}

impl TaskRuns {
    /// Keeps the task's runtime until what this returns is dropped, though
    /// the task stops. That is for a front end with actors of its own in that
    /// runtime, which still have to draw how the task was left. It gets a
    /// few seconds for that.
    pub fn hold_runtime(&self) -> RuntimeHeld {
        RuntimeHeld {
            _held: self.held.subscribe(),
        }
    }

    /// Waits until nobody holds the runtime any more.
    async fn until_nobody_holds_it(&self) {
        let free = runtime::time::timeout(HELD_FOR, self.held.closed());
        if free.await.is_err() {
            tracing::warn!("a task's runtime is shut down while somebody holds it");
        }
    }
}

/// Holds the runtime of a task that stops. See [`TaskRuns::hold_runtime`].
#[derive(Debug)]
#[must_use = "the runtime is let go of when this is dropped"]
pub struct RuntimeHeld {
    _held: tokio::sync::watch::Receiver<()>,
}

/// The instruction files that an agent at a task is given.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TaskInstructions {
    /// The [`InstructionFiles`] of the task's chat, which takes the person's
    /// answers about them, as
    /// [`AnswerAbout`](crate::instructions::AnswerAbout).
    pub files: ActorHandle,
    /// The files as they stand, with their text.
    pub view: watch::Receiver<InstructionsView>,
}

/// On whose word an agent goes on with a task where it stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GoesOn {
    /// Nobody's: its program died.
    ByItself,
    ThePerson,
}

/// What one run of a task is given.
#[derive(Debug)]
pub(super) struct Setup {
    pub(super) how: Arc<WorkConfig>,
    /// The project's actor, which hears how it goes.
    pub(super) work: ActorHandle,
    pub(super) files: ActorHandle,
    pub(super) worktrees: ActorHandle,
    pub(super) project: Arc<ProjectFile>,
    pub(super) number: u32,
    /// Which run of the task this is.
    pub(super) run: usize,
    pub(super) agent: Option<ChosenAgent>,
    /// Who the coordinator is, as the project says it now.
    pub(super) coordinates: Option<Doer>,
    /// What it is told as soon as it is open.
    pub(super) words: Option<String>,
    /// Whether its agent takes up what it was asked last, and on whose word.
    pub(super) goes_on: Option<GoesOn>,
    /// Whether its chat was not begun when it was sent on its way.
    pub(super) is_first: bool,
    /// Whether the person agreed to where the chat goes.
    pub(super) agreed: bool,
    /// Whether it works in the project's folder itself.
    pub(super) in_folder: bool,
    /// Outlives a restart of the actor.
    pub(super) runs: watch::Sender<Option<TaskRuns>>,
    /// What the project may use, for the accountant. `None` when nobody
    /// counts.
    pub(super) project_may: Option<AllowanceId>,
    /// What this run uses, once somebody counts it.
    pub(super) counted: watch::Sender<Option<Counted>>,
    /// What checks its work, as the project says it now.
    pub(super) check_by: tokio::sync::watch::Receiver<Option<CheckBy>>,
    /// Where the change in its worktree clashed with the branch, when it was
    /// fitted to it.
    pub(super) fitted: tokio::sync::watch::Sender<Option<Fitted>>,
    /// Which program this is, for the task's file.
    pub(super) visit: ProjectVisitId,
    /// What the person allowed for the whole chat when this program had it
    /// open last.
    pub(super) allowed: Option<Allowed>,
}

/// What a run uses, and how much of that is in the task's file.
#[derive(Clone, Debug)]
pub(super) struct Counted {
    id: AllowanceId,
    used: tokio::sync::watch::Receiver<Used>,
    /// What the task had used when the run began.
    before: SpendCarried,
    kept: SpendCarried,
}

/// To the project's actor: the task is open, or why it isn't.
#[acton_message]
pub(super) struct TaskBegan {
    pub(super) number: u32,
    pub(super) run: usize,
    pub(super) result: Result<TaskRuns, TaskError>,
    /// What its file says, when that was read.
    pub(super) task: Option<Task>,
}

/// To the project's actor: what the task used, with what it used before.
#[acton_message]
pub(super) struct TaskUses {
    pub(super) number: u32,
    pub(super) run: usize,
    /// Whose limit it is for the accountant.
    pub(super) id: AllowanceId,
    /// What it had used when the run began.
    pub(super) before: SpendCarried,
    pub(super) used: Used,
}

/// To the project's actor: `more` was added to what the task's file says
/// that it used.
#[acton_message]
pub(super) struct TaskSpent {
    pub(super) more: SpendCarried,
    pub(super) task: Task,
}

/// To the project's actor: the task has heard [`CheckAgain`]. What it says
/// that it does is from after that.
#[acton_message]
pub(super) struct HeardToCheck {
    pub(super) number: u32,
    pub(super) run: usize,
}

/// To the project's actor: what the task does now.
#[acton_message]
pub(super) struct TaskIs {
    pub(super) number: u32,
    pub(super) run: usize,
    pub(super) now: TaskNow,
    pub(super) task: Option<Task>,
}

/// To the project's actor: nothing is left of this run.
#[acton_message]
pub(super) struct TaskEnded {
    pub(super) number: u32,
    pub(super) run: usize,
    pub(super) task: Option<Task>,
    /// What the person allowed for the whole chat.
    pub(super) allowed: Option<Allowed>,
}

/// To a task: tell the agent this.
#[acton_message]
pub(super) struct Say {
    pub(super) words: String,
}

#[acton_message]
pub(super) struct SaidToTask {
    pub(super) result: Result<(), TaskError>,
}

impl Request for Say {
    type Response = SaidToTask;
}

/// To a task: stop, and let go of everything. One that is at work is from
/// then on at `stage`.
#[acton_message]
pub(super) struct End {
    pub(super) stage: TaskStage,
}

/// To a task: let go of everything if there is nothing to do.
#[acton_message]
pub(super) struct LetGo;

impl Request for LetGo {
    type Response = LetsGo;
}

/// Reply to [`LetGo`]: whether it does.
#[acton_message]
pub(super) struct LetsGo(pub(super) bool);

/// To a task: the person wants its work checked again.
#[acton_message]
pub(super) struct CheckAgain;

/// To a task: put this version of its change in its worktree.
#[acton_message]
pub(super) struct Refit {
    pub(super) to: To,
}

/// Which version, and the change that the person looked at.
#[derive(Clone, Debug)]
pub(super) enum To {
    /// What there is, on the branch as it is now. The agent goes to work.
    Branch(ChangeId),
    /// The one before, or after.
    Other(ChangeId),
}

/// Reply to [`Refit`].
#[acton_message]
pub(super) struct Refitted {
    pub(super) result: Result<(), TaskError>,
}

impl Request for Refit {
    type Response = Refitted;
}

/// To itself: this came of the errand `row`, which was a [`Refit`].
#[acton_message]
struct RefitOver {
    row: RowId,
    result: Result<(), TaskError>,
}

/// To itself: the check `row` does this now.
#[acton_message]
struct CheckGoesOn {
    row: RowId,
    step: CheckStep,
}

/// To itself: this came of the check `row`.
#[acton_message]
struct CheckOver {
    row: RowId,
    check: CheckCame,
}

/// To itself: it is open, or not.
#[acton_message]
struct Opened {
    result: Result<TaskRuns, TaskError>,
    task: Option<Task>,
}

/// To itself: the chat does something else than before.
#[acton_message]
struct Seen(Pulse);

/// To itself: the task used something.
#[acton_message]
struct UsedMore;

/// To itself: what the task used goes into its file now.
#[acton_message]
struct KeepSpend;

/// What a chat does, as far as a task goes.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Pulse {
    Works,
    Asks(usize),
    /// Nothing, after this answer.
    Rests(Option<RowId>),
    /// Somebody closed it, or it is gone.
    Over,
}

impl Pulse {
    fn of(view: &View) -> Self {
        let asks = view.asked_calls.len() + view.asked_settings.len() + view.asked_files.len();
        if view.closing {
            Self::Over
        } else if asks > 0 {
            Self::Asks(asks)
        } else if view.turn.is_some() || view.command.is_some() {
            Self::Works
        } else {
            let answers = view.rows.iter().rev();
            let mut answers = answers.filter(|row| matches!(row.what, What::Answer(_)));
            Self::Rests(answers.next().map(|row| row.id.clone()))
        }
    }

    const fn now(&self) -> TaskNow {
        match self {
            Self::Works => TaskNow::Working,
            Self::Asks(questions) => TaskNow::Asks(*questions),
            Self::Rests(_) => TaskNow::Open,
            Self::Over => TaskNow::Stopping,
        }
    }

    /// How far the task is then.
    fn stage(&self, view: &View) -> Option<TaskStage> {
        match self {
            Self::Works | Self::Asks(_) => Some(TaskStage::Working),
            Self::Rests(Some(row)) => stage_after(view, row),
            Self::Rests(None) | Self::Over => None,
        }
    }
}

fn stage_after(view: &View, row: &RowId) -> Option<TaskStage> {
    let row = view.rows.iter().find(|one| one.id == *row)?;
    let What::Answer(answer) = &row.what else {
        return None;
    };
    Some(match answer.ending {
        Ending::Complete => TaskStage::Answered {
            said: said_at_the_end(answer),
        },
        Ending::Failed => TaskStage::Failed {
            why: answer.why.as_deref().unwrap_or("it failed").to_string(),
        },
        Ending::Stopped | Ending::Left => TaskStage::Stopped,
        _ => TaskStage::BrokenOff,
    })
}

/// What an agent said once it had called its last tool, which is where it says
/// what it did. What it wrote between its calls is in its chat. Only the end
/// of a long one is kept, from a whole line or word on.
fn said_at_the_end(answer: &Answer) -> String {
    let last = answer.tools.last().map_or(0, |tool| tool.at);
    let since = answer.text.get(last..).unwrap_or_default().trim();
    let text = match since.is_empty() {
        true => answer.text.trim(),
        false => since,
    };
    let Some((from, _)) = text.char_indices().rev().nth(MOST_SAID - 1) else {
        return text.to_string();
    };
    if from == 0 {
        return text.to_string();
    }
    let end = &text[from..];
    let begins = end.char_indices().take(MOST_LEFT_OUT);
    let line = begins.clone().find(|(_, letter)| *letter == '\n');
    let word = || begins.clone().find(|(_, letter)| letter.is_whitespace());
    let whole = line.or_else(word).map_or(0, |(at, _)| at);
    format!("… {}", end[whole..].trim_start())
}

/// A check of the task's work, which is an errand in its chat: nothing else
/// goes on there meanwhile, and what somebody writes waits.
#[derive(Debug)]
struct CheckAtHand {
    row: RowId,
    by: CheckBy,
    /// Whether somebody asked for it, so that it runs in any case.
    is_asked: bool,
    step: CheckStep,
    /// Says that it is to stop.
    stops: tokio::sync::watch::Sender<bool>,
    /// The check, once its turn has come.
    runs: Option<BackgroundTurn>,
}

/// Another version of the change that is put in the worktree. It is an errand
/// too, so that no agent works there meanwhile.
#[derive(Debug)]
struct RefitAtHand {
    row: RowId,
    to: To,
    asker: OutboundEnvelope,
    /// Whether its turn has come.
    has_begun: bool,
}

/// Holds one task while it is open.
#[acton_actor]
pub(super) struct TaskWork {
    setup: Option<Arc<Setup>>,
    opening: Option<BackgroundTurn>,
    watching: Option<BackgroundTurn>,
    /// What the chat did when it was last looked at.
    known: Option<Pulse>,
    checking: Option<CheckAtHand>,
    refitting: Option<RefitAtHand>,
    /// Whether it is to stop, and how far the task is then.
    ends: Option<TaskStage>,
    /// Whether it lets go of everything already.
    lets_go: bool,
    /// Waits until the task uses something.
    counting: Option<BackgroundTurn>,
    /// Keeps what it used in a moment.
    keeps: Option<ScheduledSend>,
}

type Running = ManagedActor<Started, TaskWork>;

impl TaskWork {
    pub(super) fn configure(task: &mut ManagedActor<Idle, Self>, setup: &Arc<Setup>) {
        task.model.setup = Some(Arc::clone(setup));
        task.after_start(|actor| {
            let me = actor.handle().clone();
            Reply::pending(async move { me.send(Begin).await })
        });
        task.mutate_on::<Begin>(|actor, _| {
            let Some(setup) = actor.model.setup.clone() else {
                return Reply::ready();
            };
            if setup.runs.borrow().is_some() {
                // It started again, and the chat went on meanwhile.
                watch_chat(actor, None);
                let me = actor.handle().clone();
                return Reply::pending(async move {
                    setup.forgets_its_check().await;
                    me.send(UsedMore).await;
                });
            }
            let opening = async move {
                let (result, task) = setup.open().await;
                Opened { result, task }
            };
            actor.model.opening = Some(BackgroundTurn::start(actor.handle(), opening));
            Reply::ready()
        })
        .mutate_on::<Opened>(|actor, ctx| {
            let Opened { result, task } = ctx.message().clone();
            let Some(setup) = actor.model.setup.clone() else {
                return Reply::ready();
            };
            actor.model.opening = None;
            let is_open = result.is_ok();
            if let Ok(runs) = &result {
                setup.runs.send_replace(Some(runs.clone()));
                let works = setup.has_work(task.as_ref());
                watch_chat(actor, works.then_some(Pulse::Works));
            } else {
                actor.model.lets_go = true;
            }
            let ends = actor.model.ends.clone().filter(|_| is_open);
            let me = actor.handle().clone();
            Reply::pending(async move {
                let (number, run) = (setup.number, setup.run);
                let began = TaskBegan {
                    number,
                    run,
                    result,
                    task,
                };
                tell::while_running(&setup.work, began).await;
                if is_open {
                    me.send(UsedMore).await;
                }
                if let Some(stage) = ends {
                    me.send(End { stage }).await;
                }
            })
        })
        .mutate_on::<Seen>(|actor, ctx| {
            let Seen(pulse) = ctx.message().clone();
            let Some(setup) = actor.model.setup.clone() else {
                return Reply::ready();
            };
            if actor.model.lets_go {
                return Reply::ready();
            }
            let was = actor.model.known.replace(pulse.clone());
            watch_chat(actor, Some(pulse.clone()));
            if pulse == Pulse::Over {
                let me = actor.handle().clone();
                let stage = TaskStage::Stopped;
                return Reply::pending(async move { me.send(End { stage }).await });
            }
            if was.as_ref() == Some(&pulse) {
                return Reply::ready();
            }
            let has_just_opened = was.is_none();
            let view = setup.runs.borrow().as_ref().map(|runs| runs.session.view());
            let stage = view.as_ref().and_then(|view| pulse.stage(view));
            let has_answered = matches!(stage, Some(TaskStage::Answered { .. }));
            if has_answered && matches!(was, Some(Pulse::Works | Pulse::Asks(_))) {
                let _ = asks_to_check(actor, &setup, false);
            }
            let at_hand = actor.model.checking.as_ref().filter(|_| has_answered);
            let step = at_hand.map(|check| check.step);
            // It has answered once that is over.
            let stage = stage.filter(|_| step.is_none());
            let now = step.map_or_else(|| pulse.now(), TaskNow::Checking);
            Reply::pending(async move {
                if let Some(view) = view.as_ref().filter(|_| has_answered) {
                    setup.has_answer(view).await;
                }
                let change = stage.map(|stage| match stage {
                    // The chat can't tell how it came to that, and the task
                    // says it.
                    TaskStage::Stopped | TaskStage::BrokenOff if has_just_opened => {
                        Changed::StageIfWorking(stage)
                    }
                    TaskStage::Answered { .. } if has_just_opened => Changed::FoundAnswered(stage),
                    stage => Changed::Stage(stage),
                });
                let mut task = match change {
                    Some(change) => setup.keep(change).await.ok(),
                    None => None,
                };
                let of_a_task = task.clone().filter(|_| !setup.is_the_coordinator());
                if let (Some(view), Some(known)) = (view, of_a_task) {
                    let later = setup.said_later(&known.words, &view).await;
                    if known.later != later {
                        task = setup.keep(Changed::Later(later)).await.ok().or(task);
                    }
                }
                let is = TaskIs {
                    number: setup.number,
                    run: setup.run,
                    now,
                    task,
                };
                tell::while_running(&setup.work, is).await;
            })
        })
        .mutate_on::<CheckAgain>(|actor, _| {
            let Some(setup) = actor.model.setup.clone() else {
                return Reply::ready();
            };
            let rests = matches!(actor.model.known, None | Some(Pulse::Rests(_)));
            let now = match rests && asks_to_check(actor, &setup, true) {
                true => TaskNow::Checking(CheckStep::Command),
                false => actor.model.known.as_ref().map_or(TaskNow::Open, Pulse::now),
            };
            Reply::pending(async move {
                let heard = HeardToCheck {
                    number: setup.number,
                    run: setup.run,
                };
                tell::while_running(&setup.work, heard).await;
                setup.is(now, None).await;
            })
        })
        .mutate_on::<Refit>(|actor, ctx| {
            let (to, asker) = (ctx.message().to.clone(), ctx.reply_envelope());
            let setup = actor.model.setup.clone();
            let runs = setup.and_then(|setup| setup.runs.borrow().clone());
            let rests = matches!(actor.model.known, None | Some(Pulse::Rests(_)));
            let is_free = actor.model.checking.is_none() && actor.model.refitting.is_none();
            let (Some(runs), true, true) = (runs, rests, is_free) else {
                let result = Err(TaskError::AtWork);
                return Reply::pending(async move {
                    tell::the_asker(&asker, Refitted { result }).await;
                });
            };
            let me = actor.handle().clone();
            let says = match &to {
                To::Branch(_) => "the change is fitted to the branch",
                To::Other(_) => "the other version of the change is put back",
            };
            let errand = Errand::new(says, &me).alone();
            let row = errand.row().clone();
            actor.model.refitting = Some(RefitAtHand {
                row: row.clone(),
                to,
                asker,
                has_begun: false,
            });
            has_room(
                actor,
                runs,
                errand,
                RefitOver {
                    row,
                    result: Err(TaskError::Stopping),
                },
            );
            Reply::ready()
        })
        .mutate_on::<RefitOver>(|actor, ctx| {
            let RefitOver { row, result } = ctx.message().clone();
            let ours = |at_hand: &mut RefitAtHand| at_hand.row == row;
            let Some(at_hand) = actor.model.refitting.take_if(ours) else {
                return Reply::ready();
            };
            let ends = actor.model.ends.take();
            let me = actor.handle().clone();
            Reply::pending(async move {
                let asker = at_hand.asker;
                tell::the_asker(&asker, Refitted { result }).await;
                if let Some(stage) = ends {
                    me.send(End { stage }).await;
                }
            })
        })
        .mutate_on::<YourTurn>(|actor, ctx| {
            let row = ctx.message().row.clone();
            let setup = actor.model.setup.clone();
            let refit = actor.model.refitting.as_mut();
            if let Some(refit) = refit.filter(|refit| refit.row == row) {
                refit.has_begun = true;
                let (to, me) = (refit.to.clone(), actor.handle().clone());
                let setup = setup.clone();
                // It ends by itself: what it moves is moved whole.
                actor.handle().tracker().spawn(async move {
                    let Some(setup) = setup else { return };
                    let result = setup.refits(to, &row).await;
                    tell::while_running(&me, RefitOver { row, result }).await;
                });
                return Reply::ready();
            }
            let runs = setup.clone().and_then(|setup| setup.runs.borrow().clone());
            let (Some(setup), Some(runs)) = (setup, runs) else {
                return Reply::ready();
            };
            let view = runs.session.view();
            let stage = Pulse::of(&view).stage(&view);
            let has_answered = matches!(stage, Some(TaskStage::Answered { .. }));
            let at_hand = actor.model.checking.take();
            let at_hand = at_hand.filter(|check| has_answered && check.row == row);
            let Some(mut at_hand) = at_hand else {
                // What was asked meanwhile got no answer, and there is
                // nothing to check.
                return Reply::pending(async move { is_over(&runs.session, row).await });
            };
            let tells = actor.handle().clone();
            let of = row.clone();
            let check = Checks {
                setup,
                runs,
                goes_on: Box::new(move |step| {
                    let (tells, row) = (tells.clone(), of.clone());
                    Box::pin(async move {
                        tell::while_running(&tells, CheckGoesOn { row, step }).await;
                    })
                }),
                by: at_hand.by.clone(),
                is_asked: at_hand.is_asked,
                sent_back: times_sent_back(&view),
                stops: at_hand.stops.subscribe(),
            };
            let check = async move {
                let check = check.check().await;
                CheckOver { row, check }
            };
            at_hand.runs = Some(BackgroundTurn::start(actor.handle(), check));
            actor.model.checking = Some(at_hand);
            Reply::ready()
        })
        .mutate_on::<CheckGoesOn>(|actor, ctx| {
            let CheckGoesOn { row, step } = ctx.message().clone();
            let at_hand = actor.model.checking.as_mut();
            let at_hand = at_hand.filter(|check| check.row == row);
            let (Some(at_hand), Some(setup)) = (at_hand, actor.model.setup.clone()) else {
                return Reply::ready();
            };
            at_hand.step = step;
            Reply::pending(async move { setup.is(TaskNow::Checking(step), None).await })
        })
        .mutate_on::<StopErrand>(|actor, ctx| {
            let at_hand = actor.model.checking.as_ref();
            if let Some(check) = at_hand.filter(|check| check.row == ctx.message().row) {
                check.stops.send_replace(true);
            }
            Reply::ready()
        })
        .mutate_on::<CheckOver>(|actor, ctx| {
            let CheckOver { row, check } = ctx.message().clone();
            let ours = |at_hand: &mut CheckAtHand| at_hand.row == row;
            let (Some(at_hand), Some(setup)) = (
                actor.model.checking.take_if(ours),
                actor.model.setup.clone(),
            ) else {
                return Reply::ready();
            };
            let Some(runs) = setup.runs.borrow().clone() else {
                return Reply::ready();
            };
            let ends = actor.model.ends.take();
            // What is known already sends nobody back once more.
            let new = match check {
                CheckCame::Now(check) => Some(check),
                CheckCame::AsBefore => None,
            };
            let tells = new.as_ref().filter(|check| {
                let may_go_back = check.sent_back < at_hand.by.tries;
                ends.is_none() && may_go_back
            });
            let tells = tells.and_then(|check| check.sends_back());
            let me = actor.handle().clone();
            Reply::pending(async move {
                let view = runs.session.view();
                let mut goes_back = false;
                if let Some(words) = tells {
                    let words = Question::of_their_check(words);
                    goes_back = match send(&runs.session, words).await {
                        Ok(()) => true,
                        Err(why) => {
                            tracing::warn!(%why, "an agent does not hear of a failed check");
                            false
                        }
                    };
                }
                let said = match Pulse::of(&view).stage(&view) {
                    Some(TaskStage::Answered { said }) if !goes_back => Some(said),
                    _ => None,
                };
                // It is checked again when the person comes back.
                let is_left = ends == Some(TaskStage::BrokenOff);
                let change = match is_left {
                    true => Changed::Nothing,
                    false => Changed::Checked { check: new, said },
                };
                let task = setup.keep(change).await.ok();
                is_over(&runs.session, row).await;
                let now = match goes_back {
                    true => TaskNow::Working,
                    false => TaskNow::Open,
                };
                setup.is(now, task).await;
                if let Some(stage) = ends {
                    me.send(End { stage }).await;
                }
            })
        })
        .mutate_on::<UsedMore>(|actor, _| {
            let Some(setup) = actor.model.setup.clone() else {
                return Reply::ready();
            };
            if actor.model.lets_go {
                return Reply::ready();
            }
            if actor.model.keeps.is_none() {
                actor.model.keeps = Some(actor.handle().send_after(KeepSpend, KEPT_EVERY));
            }
            watch_spend(actor, &setup);
            Reply::pending(async move { setup.says_what_it_uses().await })
        })
        .mutate_on::<KeepSpend>(|actor, _| {
            actor.model.keeps = None;
            let setup = actor.model.setup.clone().filter(|_| !actor.model.lets_go);
            Reply::pending(async move {
                if let Some(setup) = setup {
                    let used = setup.uses();
                    setup.keep_spend(used).await;
                }
            })
        })
        .mutate_on::<Say>(|actor, ctx| {
            let asker = ctx.reply_envelope();
            let words = ctx.message().words.clone();
            let setup = actor.model.setup.clone();
            let runs = setup.and_then(|setup| setup.runs.borrow().clone());
            Reply::pending(async move {
                let result = match runs {
                    Some(runs) => say(&runs.session, &words).await,
                    None => Err(TaskError::Stopping),
                };
                tell::the_asker(&asker, SaidToTask { result }).await;
            })
        })
        .mutate_on::<LetGo>(|actor, ctx| {
            let asker = ctx.reply_envelope();
            let model = &actor.model;
            let runs = model.setup.as_ref().and_then(|it| it.runs.borrow().clone());
            let is_free = model.checking.is_none() && model.refitting.is_none();
            let rests = runs.is_some_and(|runs| {
                let view = runs.session.view();
                matches!(Pulse::of(&view), Pulse::Rests(_))
                    && view.queue.is_empty()
                    && view.errand.is_none()
            });
            let lets_go = rests && is_free && !model.lets_go && model.ends.is_none();
            let me = actor.handle().clone();
            Reply::pending(async move {
                tell::the_asker(&asker, LetsGo(lets_go)).await;
                if lets_go {
                    let stage = TaskStage::Stopped;
                    me.send(End { stage }).await;
                }
            })
        })
        .mutate_on::<End>(|actor, ctx| {
            let stage = ctx.message().stage.clone();
            let Some(setup) = actor.model.setup.clone() else {
                return Reply::ready();
            };
            let runs = setup.runs.borrow().clone();
            let Some(runs) = runs.filter(|_| !actor.model.lets_go) else {
                // It is on its way, and stops as soon as it is there.
                actor.model.ends = Some(stage);
                return Reply::ready();
            };
            if let Some(refit) = &actor.model.refitting {
                // It is over in a moment, whether or not it has begun.
                let over = (!refit.has_begun).then(|| RefitOver {
                    row: refit.row.clone(),
                    result: Err(TaskError::Stopping),
                });
                actor.model.ends = Some(stage);
                let me = actor.handle().clone();
                return Reply::pending(async move {
                    if let Some(over) = over {
                        me.send(over).await;
                    }
                });
            }
            if let Some(check) = &actor.model.checking {
                // It puts the files back that it took away, and is over then.
                let waits = check.runs.is_none().then(|| CheckOver {
                    row: check.row.clone(),
                    check: CheckCame::stopped(&check.by),
                });
                check.stops.send_replace(true);
                actor.model.ends = Some(stage);
                let me = actor.handle().clone();
                return Reply::pending(async move {
                    if let Some(over) = waits {
                        me.send(over).await;
                    }
                });
            }
            actor.model.lets_go = true;
            actor.model.watching = None;
            actor.model.counting = None;
            Reply::pending(async move {
                // While the chat is still this program's.
                let ends = match stage {
                    TaskStage::BrokenOff => Changed::BreaksOff(EndedBy::ThePersonLeft),
                    stage => Changed::StageIfWorking(stage),
                };
                let mut task = setup.keep(ends).await.ok();
                if task.is_none() {
                    task = setup.keep(Changed::Nothing).await.ok();
                }
                let allowed = match runs.ai.approvals() {
                    Some(desk) => Some(desk.allowed_in(runs.conversation.id()).await),
                    None => None,
                };
                runs.session.close(CLOSE_LIMIT).await;
                setup.runs.send_replace(None);
                runs.until_nobody_holds_it().await;
                let spent = setup.let_go(Some(runs.ai), task.as_ref()).await;
                task = spent.or(task);
                let (number, run) = (setup.number, setup.run);
                let ended = TaskEnded {
                    number,
                    run,
                    task,
                    allowed,
                };
                tell::while_running(&setup.work, ended).await;
            })
        });
    }
}

/// The most characters of what a person is asked that somebody else is told.
const MOST_ASKED: usize = 200;

/// What the person is asked in a chat that waits for them, in a few words.
/// `None` when nothing is open there any more.
pub(super) fn asks_for(view: &View) -> Option<String> {
    let short = |text: &str| {
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        match text.char_indices().nth(MOST_ASKED) {
            Some((end, _)) => format!("{} …", &text[..end]),
            None => text,
        }
    };
    if let Some(asked) = view.asked_calls.first() {
        let said = match asked.arguments.get("command").and_then(|it| it.as_str()) {
            Some(command) => format!("their OK for the command `{}`", short(command)),
            None => {
                let with = short(&asked.arguments.to_string());
                format!("their OK for a call of `{}` with {with}", asked.tool)
            }
        };
        let more = view.asked_calls.len() - 1;
        return Some(match more {
            0 => said,
            more => format!("{said}, and {more} more"),
        });
    }
    if let Some(file) = view.asked_files.first() {
        let path = file.path.display();
        return Some(format!(
            "their word on whether {path} may instruct the agent"
        ));
    }
    let settings = !view.asked_settings.is_empty();
    settings.then(|| "their OK for a change to their settings".to_string())
}

#[acton_message]
struct Begin;

/// Waits until the chat does something else than `known`.
fn watch_chat(actor: &mut Running, known: Option<Pulse>) {
    let runs = actor
        .model
        .setup
        .as_ref()
        .and_then(|setup| setup.runs.borrow().clone());
    let Some(runs) = runs else { return };
    actor.model.known.clone_from(&known);
    let mut view = runs.session.watch();
    let changed = async move {
        let changed = view.wait_for(|view| Some(Pulse::of(view)) != known).await;
        Seen(changed.map_or(Pulse::Over, |view| Pulse::of(&view)))
    };
    actor.model.watching = Some(BackgroundTurn::start(actor.handle(), changed));
}

/// Has the chat leave room for a check of the work, when there is a command
/// for that and none is at hand. Says whether one is then.
fn asks_to_check(actor: &mut Running, setup: &Arc<Setup>, is_asked: bool) -> bool {
    if let Some(at_hand) = &mut actor.model.checking {
        at_hand.is_asked |= is_asked;
        return true;
    }
    let by = setup.check_by.borrow().clone();
    let runs = setup.runs.borrow().clone();
    let (Some(by), Some(runs)) = (by, runs) else {
        return false;
    };
    let me = actor.handle().clone();
    let errand = Errand::new(format!("check: {by}"), &me).alone();
    let over = CheckOver {
        row: errand.row().clone(),
        check: CheckCame::stopped(&by),
    };
    actor.model.checking = Some(CheckAtHand {
        row: errand.row().clone(),
        by,
        is_asked,
        step: CheckStep::Command,
        stops: tokio::sync::watch::Sender::new(false),
        runs: None,
    });
    has_room(actor, runs, errand, over);
    true
}

/// Asks the chat for a turn for `errand`. Where it takes none, because it
/// closes, this is `over`.
fn has_room<M: ActonMessage + 'static>(actor: &Running, runs: TaskRuns, errand: Errand, over: M) {
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let sent = match runs.session.running().await {
            Some(chat) => chat.ask(errand).await.ok(),
            None => None,
        };
        if sent.is_none_or(|sent| sent.refused.is_some()) {
            tell::while_running(&me, over).await;
        }
    });
}

/// Has the chat go on after the errand `row`.
async fn is_over(session: &Session, row: RowId) {
    if let Some(chat) = session.running().await {
        chat.send(ErrandOver { row }).await;
    }
}

/// Waits until the task uses something more. What it uses now is told after
/// this, so nothing is missed in between.
fn watch_spend(actor: &mut Running, setup: &Setup) {
    let used = setup.counted.borrow().as_ref().map(|it| it.used.clone());
    let Some(mut used) = used else { return };
    used.mark_unchanged();
    let changed = async move {
        if used.changed().await.is_err() {
            // Nobody counts any more. That is told when the run ends.
            std::future::pending::<()>().await;
        }
        UsedMore
    };
    actor.model.counting = Some(BackgroundTurn::start(actor.handle(), changed));
}

/// What an agent is told when its program ended before its chat had what the
/// task asks.
fn both_of(task: &str, then: &str) -> String {
    format!("{}\n\n{then}", task.trim())
}

pub(super) async fn say(session: &Session, words: &str) -> Result<(), TaskError> {
    send(session, Question::new(words)).await
}

async fn send(session: &Session, said: Question) -> Result<(), TaskError> {
    let chat = session.running().await.ok_or(TaskError::Stopping)?;
    let said = chat.ask(Submit::new(said)).await;
    let not_said = |why: String| TaskError::NotSaid { why };
    let said = said.map_err(|error| not_said(error.to_string()))?;
    match said.refused {
        Some(why) => Err(not_said(format!("{why:?}"))),
        None => Ok(()),
    }
}

pub(super) fn not_started(why: impl fmt::Display) -> TaskError {
    TaskError::NotStarted {
        why: why.to_string(),
    }
}

/// Lets go of a chat's name.
pub(super) async fn release(store: &ActorHandle, chat: &str) {
    let name = chat.to_string();
    if let Err(error) = store.ask(ReleaseSession { name }).await {
        tracing::warn!(%error, "a task's chat may stay claimed");
    }
}

impl Setup {
    /// Whether an agent is at work once the task is open.
    pub(super) fn has_work(&self, task: Option<&Task>) -> bool {
        let went_on =
            self.goes_on.is_some() && task.is_some_and(|task| task.stage == TaskStage::Working);
        self.words.is_some() || went_on
    }

    /// Why a task that would go on by itself has to wait for the person, now
    /// that it is known what it finds.
    fn is_as_it_was(
        &self,
        task: &Task,
        rows: &[Row],
        now: Option<&AnsweredBy>,
        lost_files: bool,
    ) -> Result<(), TaskError> {
        if self.goes_on != Some(GoesOn::ByItself) {
            return Ok(());
        }
        if lost_files {
            return Err(TaskError::LostFiles);
        }
        let mut answers = rows.iter().rev().filter_map(|row| match &row.what {
            What::Answer(answer) => answer.answered_by.as_deref(),
            _ => None,
        });
        // The person can have chosen another one in the chat since it began.
        let answered = answers.next();
        let (Some(was), Some(now)) = (task.worked_with.as_ref().or(answered), now) else {
            return Ok(());
        };
        let is_now = |by: &AnsweredBy| (&by.provider, &by.model) == (&now.provider, &now.model);
        if is_now(was) || answered.is_some_and(is_now) {
            return Ok(());
        }
        let named = |by: &AnsweredBy| format!("{} ({})", by.model, by.provider);
        Err(TaskError::OtherModel {
            was: named(was),
            now: named(now),
        })
    }

    /// Has the agent take up what it was asked last, where that got no whole
    /// answer.
    async fn takes_up(&self, session: &Session, task: &mut Task) -> Result<(), TaskError> {
        let Some(goes_on) = self.goes_on else {
            return Ok(());
        };
        let by_itself = goes_on == GoesOn::ByItself;
        let works = Changed::GoesOn { by_itself };
        let mut view = session.watch();
        let rested = Pulse::of(&session.view());
        match Retry::of(&session.view().rows) {
            Some(Retry::TryAgain) => {
                *task = self.keep(works).await?;
                let chat = session.running().await.ok_or(TaskError::Stopping)?;
                chat.send(TryAgain).await;
                // Before that it still looks like a chat that broke off.
                let begins = view.wait_for(|view| Pulse::of(view) != rested);
                if runtime::time::timeout(TAKES_UP_LIMIT, begins)
                    .await
                    .is_err()
                {
                    return Err(not_started("its chat did not take it up"));
                }
            }
            // It was answered, and the program ended before that was noted,
            // or before the answer was checked.
            Some(_) => *task = self.keep(works).await?,
            // The program ended before the chat had the message.
            None => {
                *task = self.keep(works).await?;
                say(session, &task.words).await?;
            }
        }
        Ok(())
    }

    /// What the chat was told after `first`, which was asked first.
    async fn said_later(&self, first: &str, view: &View) -> Vec<String> {
        let secrets = self.how.ai.secrets().await;
        let mut asked = view.rows.iter().filter_map(|row| match &row.what {
            What::Question(question) if question.by == AskedBy::ThePerson => {
                Some(question.text.trim())
            }
            _ => None,
        });
        // The first one can have both, see `both_of`.
        let with_first = asked
            .next()
            .and_then(|text| text.strip_prefix(first.trim()));
        let later = with_first.map(str::trim).into_iter().chain(asked);
        let later = later.filter(|text| !text.is_empty());
        let later = later.take(MOST_LATER).map(|text| {
            let cleaned = secrets.taken_out_of(text);
            cleaned.unwrap_or_else(|| text.to_string())
        });
        later.collect()
    }

    /// Tells the project's actor what the task does.
    async fn is(&self, now: TaskNow, task: Option<Task>) {
        let is = TaskIs {
            number: self.number,
            run: self.run,
            now,
            task,
        };
        tell::while_running(&self.work, is).await;
    }

    /// Puts another version of the change in the worktree, as the errand
    /// `row`, and has the agent go to work where there is something for it.
    async fn refits(&self, to: To, row: &RowId) -> Result<(), TaskError> {
        let runs = self.runs.borrow().clone().ok_or(TaskError::Stopping)?;
        let result = self.refit(to, &runs.session).await;
        is_over(&runs.session, row.clone()).await;
        let goes_on = matches!(result, Ok(true));
        let now = match goes_on {
            true => TaskNow::Working,
            false => TaskNow::Open,
        };
        self.is(now, self.task().await.ok()).await;
        result.map(drop)
    }

    /// Notes that the agent answered after it heard where its change clashes.
    /// Before the task says that it is answered, so that whoever looks at the
    /// change then finds it as it is.
    async fn has_answer(&self, view: &View) {
        let fitted = self.fitted.borrow().clone();
        let fitted = fitted.filter(|fitted| !fitted.has_answer);
        let Some(fitted) = fitted.filter(|fitted| fitted::knows(&view.rows, fitted)) else {
            return;
        };
        let worktree = self.task().await.ok().and_then(|task| task.worktree);
        let Some(worktree) = worktree else { return };
        let side = fitted.side.clone();
        let answered = AgentAnswered { worktree, side };
        // It is noted all the same when that takes longer.
        let noted = self.worktrees.ask_with_timeout(answered, NOTED_WITHIN);
        match noted.await {
            Ok(AnswerNoted { result: Ok(()) }) => {
                let has_answer = true;
                let fitted = Fitted {
                    has_answer,
                    ..fitted
                };
                self.fitted.send_replace(Some(fitted));
            }
            Ok(AnswerNoted { result: Err(error) }) => {
                tracing::warn!(%error, "a task's answer about a clash is not noted");
            }
            Err(error) => tracing::warn!(%error, "a task's answer about a clash is not noted"),
        }
    }

    /// Where its change clashed when it was fitted to the branch.
    async fn fitted_before(&self, worktree: &WorktreeId) -> Option<Fitted> {
        let worktree = worktree.clone();
        let look = LookAtChange { worktree };
        let looked = self.worktrees.ask_with_timeout(look, GIT_LIMIT).await;
        looked.ok()?.result.ok()?.fitted.clone()
    }

    /// The same without the errand. Says whether the agent goes to work.
    async fn refit(&self, to: To, session: &Session) -> Result<bool, TaskError> {
        let worktree = self.task().await?.worktree;
        let worktree = worktree.filter(|_| !self.in_folder);
        let worktree = worktree.ok_or(TaskError::NoWorktree)?;
        match to {
            To::Branch(change) => {
                let fit = FitToBranch {
                    worktree: worktree.clone(),
                    change,
                };
                let fitted = self.worktrees.ask_with_timeout(fit, GIT_LIMIT).await;
                let fitted = fitted
                    .map_err(|error| super::actor::no_answer(&error))?
                    .result;
                let fitted = match fitted {
                    Ok(fitted) => {
                        self.keep(Changed::Fitted).await?;
                        fitted
                    }
                    // The agent left some of it, or never heard of it.
                    Err(NotFitted::NotNow(why @ NotMerged::StillClashes(_))) => {
                        let again = self.fitted_before(&worktree).await;
                        again.ok_or(TaskError::NotFitted(why.into()))?
                    }
                    Err(why) => return Err(TaskError::NotFitted(why)),
                };
                self.fitted.send_replace(Some(fitted.clone()));
                let words = Question::of_their_branch(fitted::told(&fitted));
                send(session, words).await?;
                Ok(true)
            }
            To::Other(change) => {
                let swap = SwapVersions { worktree, change };
                let swapped = self.worktrees.ask_with_timeout(swap, GIT_LIMIT).await;
                let swapped = swapped
                    .map_err(|error| super::actor::no_answer(&error))?
                    .result;
                let fitted = swapped.map_err(TaskError::NotFitted)?;
                self.fitted.send_replace(fitted);
                self.keep(Changed::Swapped).await?;
                Ok(false)
            }
        }
    }

    /// Writes down how far a check of the work is.
    pub(super) async fn notes_a_check(&self, check: super::TaskCheck) -> Result<(), TaskError> {
        let so_far = Changed::CheckedSoFar(Box::new(check));
        self.keep(so_far).await.map(drop)
    }

    /// The task as its file says.
    pub(super) async fn task(&self) -> Result<Task, TaskError> {
        self.keep(Changed::Nothing).await
    }

    /// After this actor started again: what it checked is not known any more.
    async fn forgets_its_check(&self) {
        let runs = self.runs.borrow().clone();
        let errand = runs.as_ref().and_then(|runs| runs.session.view().errand);
        let (Some(runs), Some(errand)) = (runs, errand) else {
            return;
        };
        let worktree = self.task().await.ok().and_then(|task| task.worktree);
        if let Some(worktree) = worktree.filter(|_| !self.in_folder) {
            let put = PutChangeBack { worktree };
            match self.worktrees.ask_with_timeout(put, GIT_LIMIT).await {
                Ok(ChangePutBack { result: Ok(_) }) => {}
                Ok(ChangePutBack { result: Err(why) }) => {
                    tracing::warn!(%why, "a task's files are not back in its worktree");
                }
                Err(error) => tracing::warn!(%error, "nobody puts a task's files back"),
            }
        }
        is_over(&runs.session, errand.row).await;
    }

    async fn keep(&self, change: Changed) -> Result<Task, TaskError> {
        let number = self.number;
        let kept: Result<TaskKept, _> = self.files.ask(ChangeTask { number, change }).await;
        let kept = kept.map_err(|error| TaskError::NotKept {
            why: error.to_string(),
        })?;
        kept.result
    }

    /// Has the accountant count what this run uses, and returns what its
    /// requests count under.
    async fn count(&self, task: &Task) -> Result<Vec<AllowanceId>, TaskError> {
        let may_use = may_use(task, &self.project);
        let (Some(accountant), Some(project)) = (self.how.ai.accountant(), &self.project_may)
        else {
            let is_free = may_use.is_unlimited() && self.project.budget.is_unlimited();
            return is_free.then(Vec::new).ok_or(TaskError::NobodyCounts);
        };
        let open = OpenAllowance {
            name: match self.is_the_coordinator() {
                true => "the coordinator".to_string(),
                false => format!("task {}", task.number),
            },
            may_use,
            before: task.spent.clone(),
        };
        let opened: AllowanceOpened = accountant.ask(open).await.map_err(not_started)?;
        let counted = Counted {
            id: opened.id.clone(),
            used: opened.used,
            before: task.spent.clone(),
            kept: SpendCarried::new(),
        };
        self.counted.send_replace(Some(counted));
        self.says_what_it_uses().await;
        Ok(vec![opened.id, project.clone()])
    }

    fn uses(&self) -> Option<Used> {
        let counted = self.counted.borrow();
        counted
            .as_ref()
            .map(|counted| counted.used.borrow().clone())
    }

    async fn says_what_it_uses(&self) {
        let counted = self.counted.borrow().clone();
        if let Some(counted) = counted {
            let used = counted.used.borrow().clone();
            let uses = TaskUses {
                number: self.number,
                run: self.run,
                id: counted.id,
                before: counted.before,
                used,
            };
            tell::while_running(&self.work, uses).await;
        }
    }

    /// Adds to the task's file what the run used since it was last there.
    /// What can't be written is added the next time.
    async fn keep_spend(&self, used: Option<Used>) -> Option<Task> {
        let here = used?.here;
        let kept = self.counted.borrow().as_ref()?.kept.clone();
        let more = here.beyond(&kept);
        if more.is_empty() {
            return None;
        }
        let task = match self.keep(Changed::Spent(more.clone())).await {
            Ok(task) => task,
            Err(error) => {
                tracing::warn!(%error, number = self.number, "what a task used is not kept yet");
                return None;
            }
        };
        self.counted.send_modify(|counted| {
            if let Some(counted) = counted {
                counted.kept = here;
            }
        });
        let spent = TaskSpent {
            more,
            task: task.clone(),
        };
        tell::while_running(&self.work, spent).await;
        Some(task)
    }

    /// Lets go of what a run has beside its chat. Returns the task when what
    /// it used last was added to its file.
    async fn let_go(&self, ai: Option<ActonAI>, task: Option<&Task>) -> Option<Task> {
        if let Some(ai) = ai {
            if let Err(error) = ai.shutdown().await {
                tracing::warn!(%error, "a task's runtime did not stop cleanly");
            }
        }
        // Everything its runtime sent is counted by now.
        let id = self.counted.borrow().as_ref().map(|it| it.id.clone());
        let mut spent = None;
        if let (Some(id), Some(accountant)) = (id, self.how.ai.accountant()) {
            let ended: Result<AllowanceEnded, _> = accountant.ask(CloseAllowance { id }).await;
            let used = ended.ok().and_then(|ended| ended.used);
            spent = self.keep_spend(used.or_else(|| self.uses())).await;
            self.counted.send_replace(None);
        }
        let worktree = task.and_then(|task| task.worktree.clone());
        if let Some(worktree) = worktree.filter(|_| !self.in_folder) {
            let rest = RestWorktree { worktree };
            match self.worktrees.ask_with_timeout(rest, GIT_LIMIT).await {
                Ok(rests) => {
                    if let Err(error) = rests.result {
                        tracing::warn!(%error, "a task's worktree is not at rest");
                    }
                }
                Err(error) => tracing::warn!(%error, "a task's worktree is not at rest"),
            }
        }
        spent
    }

    /// Opens the task, and lets go of everything where that fails.
    async fn open(&self) -> (Result<TaskRuns, TaskError>, Option<Task>) {
        let task = match self.keep(Changed::Nothing).await {
            Ok(task) if task.stage.is_over() => return (Err(TaskError::IsOver), Some(task)),
            // Another program was first.
            Ok(task)
                if self.is_first && task.conversation.is_some() && !self.is_the_coordinator() =>
            {
                return (Err(TaskError::HasBegun), Some(task));
            }
            Ok(task) => task,
            Err(why) => return (Err(why), None),
        };
        let opened = match self.open_chat(&task).await {
            Ok(opened) => opened,
            Err(why) => return (Err(why), Some(task)),
        };
        // It is this program's from here on. Another may have had it since
        // its file was read.
        let mut task = match self.keep(Changed::Nothing).await {
            Ok(now) if now.revision == task.revision => now,
            Ok(now) => {
                release(&self.how.store, &task.chat).await;
                return (Err(TaskError::OpenElsewhere), Some(now));
            }
            Err(why) => {
                release(&self.how.store, &task.chat).await;
                return (Err(why), Some(task));
            }
        };
        // Another program that had it since has its own name in the file.
        let was_ours = task.opened_in.as_ref() == Some(&self.visit);
        let allowed = self.allowed.clone().filter(|_| was_ours);
        let is_new = task.conversation.is_none();
        let before = Broke::of(&task);
        let mut ai = None;
        let result = self.run(&mut task, opened, allowed, &mut ai).await;
        if let Err(why) = &result {
            // Without a worktree it begins again in the folder itself.
            let is_final = !matches!(why, TaskError::NotMade(why) if works_in_folder(why));
            if is_new && is_final {
                let why = why.to_string();
                if let Ok(failed) = self.keep(Changed::Stage(TaskStage::Failed { why })).await {
                    task = failed;
                }
            } else if !is_new {
                // Nobody works on it, whatever was noted on the way.
                if let Ok(waits) = self.keep(Changed::GoesBack(before)).await {
                    task = waits;
                }
            }
            if let Some(spent) = self.let_go(ai, Some(&task)).await {
                task = spent;
            }
            release(&self.how.store, &task.chat).await;
        } else if !was_ours {
            // Only now, so that what was allowed before the other program
            // had it can't come back after a start that failed.
            match self.keep(Changed::OpensIn(self.visit.clone())).await {
                Ok(now) => task = now,
                Err(why) => tracing::warn!(%why, "what is allowed for a task will be asked again"),
            }
        }
        (result, Some(task))
    }

    async fn open_chat(&self, task: &Task) -> Result<OpenedChat, TaskError> {
        let chat = OpenChat::named(&task.chat);
        let chat = match task.conversation {
            Some(_) if !self.is_the_coordinator() => chat,
            _ => chat.or_create(),
        };
        let opened = chat.ask(&self.how.store).await.map_err(not_opened)?;
        if self.is_the_coordinator() {
            // Its tasks are there without it, so it begins anew when somebody
            // deleted it.
            return Ok(opened);
        }
        let is_ours = match &task.conversation {
            Some(id) => opened.session.conversation_id == *id,
            // It can be there from when the task could not begin.
            None => opened.session.message_count == 0,
        };
        if is_ours {
            return Ok(opened);
        }
        // Somebody deleted it, and made another of its name.
        release(&self.how.store, &task.chat).await;
        Err(TaskError::ChatGone)
    }

    /// Who the coordinator's chat is to run as, when it has to change for
    /// that. An agent that the person chose in the chat stays until the
    /// project names another one.
    fn becomes(&self, task: &Task, opened: &OpenedChat) -> Option<&Doer> {
        let doer = self.coordinates.as_ref()?;
        let own = doer.agent.as_ref().map(|own| &own.agent);
        let now = opened.settings.agent();
        let is_new = task.conversation.as_ref() != Some(&opened.session.conversation_id);
        let is_other = own.map(|own| own.name.as_str()) != task.agent.as_deref();
        // Its file was changed.
        let is_changed =
            own.is_some_and(|own| now.is_some_and(|now| now.name == own.name && now != own));
        (is_new || is_other || is_changed).then_some(doer)
    }

    async fn run(
        &self,
        task: &mut Task,
        mut opened: OpenedChat,
        allowed: Option<Allowed>,
        started: &mut Option<ActonAI>,
    ) -> Result<TaskRuns, TaskError> {
        // One that looks at another's change has a copy with that.
        let has_own_folder = task.writes && !self.in_folder || task.from_task.is_some();
        let found = self.how.folders_of(&self.project).await;
        // A task goes on in a folder that the project doesn't name any more.
        let gone = found.iter().find(|one| one.path == task.folder);
        if let Some(Err(gone)) = gone.map(Standing::usable) {
            return Err(TaskError::FolderUnusable(gone));
        }
        let others = found.iter().filter(|one| one.is_usable());
        let others = others.filter(|one| !one.is_at(&task.folder));
        let others: Vec<PathBuf> = others.map(|one| one.path.clone()).collect();
        let mut lost_files = false;
        let mut began_with = Vec::new();
        let mut earlier = None;
        let folder = if has_own_folder {
            let worktree = self.worktree(task).await?;
            lost_files = worktree.lost_files;
            let seen = |file: &PathBuf| worktree.named_in_folder(file);
            began_with = worktree.began_with.iter().map(seen).collect();
            earlier = task.from_task.map(|of| EarlierChange {
                of,
                worktree: worktree.id.clone(),
                inside: worktree.inside(),
                worktrees: self.worktrees.clone(),
            });
            self.fitted.send_replace(worktree.fitted);
            if task.worktree.as_ref() != Some(&worktree.id) {
                *task = self.keep(Changed::Worktree(worktree.id)).await?;
            }
            worktree.folder
        } else {
            task.folder.clone()
        };
        let becomes = self.becomes(task, &opened);
        if let Some(becomes) = becomes {
            task.provider.clone_from(&becomes.provider);
        }
        let works_for = self.count(task).await?;
        let ai = self.launch(task, &folder, &others, works_for).await?;
        *started = Some(ai.clone());
        if let (Some(desk), Some(allowed)) = (ai.approvals(), allowed) {
            let conversation = &opened.session.conversation_id;
            desk.allows_again(conversation, allowed).await;
        }

        let providers = ai.providers();
        if task.conversation.is_none() {
            if let Some(agent) = self.agent.clone() {
                let ran = opened.run_as(agent, &providers);
                ran.map_err(not_started)?;
            }
        }
        if let Some(becomes) = becomes {
            match becomes.agent.clone() {
                Some(agent) => opened.run_as(agent, &providers).map_err(not_started)?,
                None => opened.run_as_nobody(),
            }
        }
        let mut settings = opened.settings.clone();
        let finds = Finds::new(&providers);
        let answering = finds.answering(&settings.opens_on(&finds));
        if let Some(provider) = answering.clone() {
            if !self.project.may_be_seen_by(&provider.name) {
                let provider = provider.name;
                return Err(TaskError::MayNotSee { provider });
            }
            if self.agreed {
                settings = settings.asked_for(Some(provider.name), SamplingParams::default());
            }
        }
        let new = opened.new_place(&self.how.store, &settings, &finds).await;
        if let Some(new) = new.map_err(not_opened)? {
            return Err(TaskError::NewPlace(Box::new(new)));
        }

        let mut runtime = ai.runtime().clone();
        let conversation = opened.conversation(&ai);
        let mut system = self.system(task, has_own_folder, &others);
        if let Some(from) = task.from_task {
            system.push_str(&from_task::told(from, &began_with, task.writes));
        }
        if self.goes_on.is_some() && !has_own_folder {
            system.push_str(
                "\n\nThe program ended while you worked on this, and you go on now. The user may \
                 have changed files since: look at them again before you rely on what you read.",
            );
        }
        let mut sources = Vec::new();
        if matches!(self.how.instructions, Instructs::Unasked) {
            // Those of the person's own folder, as where they are asked.
            let folder = task.folder.clone();
            let found = move || AgentInstructions::discover(folder);
            let found = runtime::task::spawn_blocking(found).await;
            let found = found.map_err(not_started)?.map_err(not_started)?;
            for file in found.left_out() {
                let path = file.path.display();
                tracing::warn!("{path} is not used: {}", file.reason);
            }
            system = found.after(&system);
            sources = found.context_sources();
        }
        let mut conversation = conversation
            .system(system)
            .wait_for_room()
            .read_before_replacing();
        if self.is_the_coordinator() {
            let tools = CoordinatorTools::start_in(&mut runtime, &self.how, &self.work).await;
            conversation = tools.install(conversation).map_err(not_started)?;
        }
        if let Some(earlier) = earlier {
            let tool = EarlierChange::definition();
            let given = conversation.with_tool_executor(tool, earlier);
            conversation = given.map_err(not_started)?;
        }
        let conversation = conversation.build().await;
        let rows = opened.rows(&self.how.store).await.map_err(not_opened)?;
        let is_question = |row: &Row| matches!(row.what, What::Question(_));
        let knows_the_task = task.conversation.is_none()
            || self.is_the_coordinator()
            || rows.iter().any(is_question);
        let model = answering.as_ref().map(AnsweredBy::of);
        self.is_as_it_was(task, &rows, model.as_ref(), lost_files)?;
        let mut session = OpenSession::new(&ai, &conversation)
            .saved_as(&opened, &self.how.store)
            .with_rows(rows)
            .with_settings(settings)
            .with_sources(sources);
        if !self.is_the_coordinator() {
            session = session.with_versions(self.fitted.subscribe());
        }
        if self.is_the_coordinator() {
            session = session.with_reports(&self.work);
        } else if self.how.is_attended {
            // The person's own, which they type.
            session = session.with_commands(ShellOptions::new().dir(&folder));
        }
        let mut instructions = None;
        if let Instructs::Asked(files) = self.how.instructions.clone() {
            let files = files.for_folder(&task.folder);
            let (feed, view) = watch::channel(InstructionsView::default());
            let files = files.publishing_to(feed);
            let files = InstructionFiles::start(&mut runtime, files).await;
            session = session.with_instructions(&files);
            instructions = Some(TaskInstructions { files, view });
        }
        if let Some(config) = self.how.records.clone() {
            let records = TurnRecords::start(&ai, config).await;
            let keep = KeepConversation::new(conversation.id().clone(), &folder);
            match records.ask(keep).await {
                Ok(_) => session = session.with_records(&records),
                Err(error) => tracing::warn!(%error, "a task is not on record"),
            }
        }
        let sessions = Sessions::start(&ai).await;
        let session = session.ask(&sessions).await.map_err(not_started)?;
        let person = match self.how.is_attended {
            true => Some(Arc::new(session.attend().await)),
            false => None,
        };
        if self.is_the_coordinator() {
            if let Some(Doer { agent, provider }) = becomes.cloned() {
                // Not before, so that it is the same again when the chat
                // could not be opened.
                let agent = agent.map(|agent| agent.agent.name);
                *task = self.keep(Changed::AnsweredBy(agent, provider)).await?;
            }
            let own = conversation.id();
            if task.conversation.as_ref() != Some(own) {
                *task = self.keep(Changed::Begins(own.clone())).await?;
            }
        }
        let works = self.words.is_some() || self.goes_on.is_some();
        if let Some(model) = model.filter(|_| works && !self.is_the_coordinator()) {
            if task.worked_with.as_ref() != Some(&model) {
                *task = self.keep(Changed::WorksWith(model)).await?;
            }
        }
        if let Some(words) = &self.words {
            if task.conversation.is_none() {
                let begins = Changed::Begins(conversation.id().clone());
                *task = self.keep(begins).await?;
            } else {
                *task = self.keep(Changed::Stage(TaskStage::Working)).await?;
            }
            let words = match knows_the_task {
                true => words.clone(),
                false => both_of(&task.words, words),
            };
            if let Err(why) = say(&session, &words).await {
                session.close(CLOSE_LIMIT).await;
                return Err(why);
            }
        } else if let Err(why) = self.takes_up(&session, task).await {
            session.close(CLOSE_LIMIT).await;
            return Err(why);
        }
        Ok(TaskRuns {
            ai,
            sessions,
            session,
            conversation,
            folder,
            instructions,
            lost_files,
            _person: person,
            held: Arc::new(tokio::sync::watch::Sender::new(())),
        })
    }

    /// The task's worktree, with its files.
    async fn worktree(&self, task: &Task) -> Result<Worktree, TaskError> {
        let gone = |error: AskError| not_started(format!("no worktree: {error}"));
        let made_for = task.id.to_string();
        let mut own = task.worktree.clone();
        if own.is_none() {
            // It may have been made just before a program ended.
            let list = ListWorktrees { with_room: false };
            let listed = self.worktrees.ask_with_timeout(list, GIT_LIMIT).await;
            let listed = listed.map_err(gone)?.result.unwrap_or_default();
            let of_this = listed.into_iter().find(|one| one.made_for == made_for);
            own = of_this.map(|one| one.id);
        }
        if let Some(worktree) = own {
            let take = UseWorktree { worktree };
            let used = self.worktrees.ask_with_timeout(take, GIT_LIMIT).await;
            return used.map_err(gone)?.result.map_err(TaskError::Worktree);
        }
        if let Some(from) = task.from_task {
            let source = Source::found(&self.files, &self.worktrees, from).await?;
            return source.worktree_for(task).await;
        }
        let make = MakeWorktree { made_for };
        let made = self.worktrees.ask_with_timeout(make, GIT_LIMIT).await;
        made.map_err(gone)?.result.map_err(TaskError::NotMade)
    }

    /// What is kept apart and lies in the worktree at `folder` all the same,
    /// because it is committed in the repository of the folder `of`.
    async fn copied_to(&self, folder: &Path, of: &Path) -> Vec<PathBuf> {
        let (apart, folder, of) = (
            self.how.kept_apart(),
            folder.to_path_buf(),
            of.to_path_buf(),
        );
        let looking = runtime::task::spawn_blocking(move || {
            let of = acton_sandbox::resolved(&of);
            let apart = apart.iter().map(|path| acton_sandbox::resolved(path));
            let copies = apart.filter_map(|path| Some(folder.join(path.strip_prefix(&of).ok()?)));
            copies.filter(|copy| copy.exists()).collect()
        });
        looking.await.unwrap_or_default()
    }

    /// The runtime of the task, whose tools work in `folder`.
    async fn launch(
        &self,
        task: &Task,
        folder: &Path,
        others: &[PathBuf],
        works_for: Vec<AllowanceId>,
    ) -> Result<ActonAI, TaskError> {
        let is_attended = self.how.is_attended;
        self.launch_for(task, folder, others, works_for, is_attended)
            .await
    }

    /// The runtime of the agent that checks the work of `task` in `copy`. Its
    /// tools ask nobody: one that would have to is refused.
    pub(super) async fn launch_checker(
        &self,
        task: &Task,
        doer: &Doer,
        copy: &Worktree,
        works_for: Vec<AllowanceId>,
    ) -> Result<ActonAI, TaskError> {
        let looks = Task {
            writes: false,
            from_task: Some(task.number),
            provider: doer.provider.clone(),
            ..task.clone()
        };
        let found = self.how.folders_of(&self.project).await;
        let others = found.iter().filter(|one| one.is_usable());
        let others = others.filter(|one| !one.is_at(&task.folder));
        let others: Vec<PathBuf> = others.map(|one| one.path.clone()).collect();
        self.launch_for(&looks, &copy.folder, &others, works_for, false)
            .await
    }

    /// What the requests of somebody else count under who works for this
    /// task: what is theirs alone, the task's limit and the project's.
    pub(super) fn counts_under(&self, own: Option<&AllowanceId>) -> Vec<AllowanceId> {
        let task = self.counted.borrow().as_ref().map(|it| it.id.clone());
        let project = self.project_may.clone();
        own.cloned()
            .into_iter()
            .chain(task)
            .chain(project)
            .collect()
    }

    /// What everybody who works on the project is told of it.
    pub(super) fn about_the_project(&self) -> String {
        let mut about = self.how.system.trim_end().to_string();
        let project = &self.project;
        about.push_str(&format!(
            "\n\n# The project\n\nIt is called {}.",
            project.name
        ));
        if let Some(goal) = &project.goal {
            about.push_str(&format!(" Its goal: {goal}"));
        }
        let instructions = project.instructions.trim();
        if !instructions.is_empty() {
            about.push_str(&format!("\n\n{instructions}"));
        }
        about
    }

    async fn launch_for(
        &self,
        task: &Task,
        folder: &Path,
        others: &[PathBuf],
        works_for: Vec<AllowanceId>,
        is_attended: bool,
    ) -> Result<ActonAI, TaskError> {
        let mut approvals = Approvals::as_configured();
        if task.writes && !self.in_folder {
            approvals = approvals.edits_freely_in(folder);
        }
        if self.is_the_coordinator() {
            // The project asks the person where they have to be asked.
            approvals = approvals.that_ask_themselves(coordinator::ASK_THEMSELVES);
        }
        if task.from_task.is_some() {
            approvals = approvals.that_ask_themselves(checker::ASK_THEMSELVES);
        }
        let start = SafeStart::new(folder);
        let mut start = others.iter().fold(start, SafeStart::also_reads);
        if folder != task.folder {
            let copied = self.copied_to(folder, &task.folder).await;
            start = copied.into_iter().fold(start, SafeStart::sign_in);
        }
        if !task.writes {
            let tools = BuiltinTools::available().into_iter();
            start = start.builtin_tools(tools.filter(|tool| !CHANGES_FILES.contains(tool)));
        }
        if !is_attended {
            start = start.unattended();
        }
        if let Some(change) = &self.how.starts {
            start = change(start);
        }
        let mut config = self.how.config_for(&self.project, task.writes);
        if self.is_the_coordinator() {
            // These and its own are all the tools it has. None of them
            // reaches the web: an address can carry a file out.
            start = start.builtin_tools(coordinator::LOOKS_WITH);
            config.skills = None;
            // A call of any other tool is refused without a question.
            let mut policy = config.tool_policy.take().unwrap_or_default();
            policy.allow = Some(coordinator::its_tools(policy.allow.as_deref()));
            config.tool_policy = Some(policy);
        }
        let policy = config.tool_policy.as_mut();
        let allow = policy.and_then(|policy| policy.allow.as_mut());
        if let Some(allow) = allow.filter(|_| task.from_task.is_some()) {
            allow.push(earlier::READ_EARLIER_CHANGE_TOOL.to_string());
            allow.push(checker::VERDICT_TOOL.to_string());
        }
        let config = started_in(config, folder, &task.folder);
        let builder = ActonAI::builder().app_name("acton-ai");
        let builder = builder.safe_start(config, start.ask_through(&approvals));
        let mut builder = builder
            .map_err(not_started)?
            .tool_rounds_unless_set(CHAT_MAX_TOOL_ROUNDS);
        if let Some(adds) = &self.how.adds {
            builder = adds(builder);
        }
        let entry = task.provider.split_once('/');
        let entry = entry.map_or(task.provider.as_str(), |(entry, _)| entry);
        let builder = builder
            .default_provider(entry)
            // The person was told who works on it.
            .no_stand_ins()
            .shield_from_tools(&self.how.tasks)
            .beside(&self.how.ai)
            .working_for(works_for);
        builder.launch().await.map_err(not_started)
    }

    /// Whether this is the project's coordinator and no task.
    const fn is_the_coordinator(&self) -> bool {
        self.number == COORDINATOR
    }

    fn system(&self, task: &Task, has_own_folder: bool, others: &[PathBuf]) -> String {
        let mut system = self.how.system.trim_end().to_string();
        system.push_str("\n\n# The project\n\n");
        let does = match self.is_the_coordinator() {
            true => "coordinate",
            false => "work on",
        };
        system.push_str(&format!("You {does} the project {}.", self.project.name));
        if let Some(goal) = &self.project.goal {
            system.push_str(&format!(" Its goal: {goal}"));
        }
        if self.is_the_coordinator() {
            system.push_str(coordinator::HOW_TO);
            if !others.is_empty() {
                system.push_str(&coordinator::of_folders(&task.folder, others));
            }
        } else if has_own_folder && task.writes {
            system.push_str(
                "\n\nThe folder you work in is a copy of the project that is yours alone. \
                 Change files there directly. It doesn't have what other tasks changed \
                 and the user has not merged yet. The user looks at what you changed and merges \
                 it, so don't commit, and don't make branches. Say at the end what you changed and \
                 how you checked it.",
            );
        } else if !task.writes {
            system.push_str(
                "\n\nYou were asked to look, not to change files. You see the project's files as \
                 they are now, without what other tasks changed and the user has not merged yet: \
                 if what you were asked about isn't there, say so. Say at the end what you found.",
            );
        }
        if !self.is_the_coordinator() && !others.is_empty() {
            let own = task.folder.display();
            system.push_str(&match has_own_folder {
                true => format!(
                    "\n\nThe project has several folders. Yours is a copy of {own}: work in the \
                     copy, not there."
                ),
                false => format!("\n\nThe project has several folders. You are in {own}."),
            });
            system.push_str(" The others you can read by their whole paths, and not change:\n\n");
            for other in others {
                system.push_str(&format!("- {}\n", other.display()));
            }
            system.push_str(
                "\nThey are as they are on the disk now, without what other tasks changed and the \
                 user has not merged yet. When something has to change there, say so at the end.",
            );
        }
        let instructions = self.project.instructions.trim();
        if !instructions.is_empty() {
            system.push_str(&format!("\n\n{instructions}"));
        }
        system
    }
}

/// What a task may use, and the coordinator, which has no limit but the
/// project's.
pub(super) fn may_use(task: &Task, project: &ProjectFile) -> Allowance {
    match task.budget {
        Some(budget) => budget,
        None if task.number == COORDINATOR => Allowance::default(),
        None => project.task_budget,
    }
}

/// Has what the configuration names without a folder start where the task
/// works: `folder` for a program, and the project's for skills, which the
/// person can have there without git knowing of them.
///
/// The process itself was started in a folder that has nothing to do with the
/// task.
fn started_in(mut config: ActonAIConfig, folder: &Path, project: &Path) -> ActonAIConfig {
    for server in config.mcp_servers.values_mut() {
        if server.command.is_some() && server.cwd.is_none() {
            server.cwd = Some(folder.to_path_buf());
        }
    }
    let skills = config.skills.iter_mut();
    for path in skills.flat_map(|skills| &mut skills.paths) {
        // An absolute one stays as it is.
        *path = project.join(&path);
    }
    config
}

fn not_opened(error: OpenError) -> TaskError {
    match error.kind.as_ref() {
        OpenErrorKind::NotFound { .. } => TaskError::ChatGone,
        OpenErrorKind::Open { here: true, .. } => TaskError::ChatOpenHere,
        OpenErrorKind::Open { here: false, .. } => TaskError::OpenElsewhere,
        _ => TaskError::ChatNotOpened {
            why: error.to_string(),
        },
    }
}

/// Whether agents work in the folder itself where this keeps a worktree from
/// being made. Anything else is for the person to put right first.
pub(super) const fn works_in_folder(why: &NotMade) -> bool {
    matches!(
        why,
        NotMade::NoGit
            | NotMade::GitTooOld { .. }
            | NotMade::NotInGit
            | NotMade::NoCommitYet
            | NotMade::LeftOutByGit
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::note::{Consent, Tool};

    fn answer(text: &str, called_at: usize) -> Answer {
        let args = serde_json::json!({});
        let mut tool = Tool::new("one", "read_file", args, Consent::NotAsked);
        tool.at = called_at;
        Answer {
            text: text.into(),
            tools: [tool].into(),
            ..Answer::default()
        }
    }

    #[test]
    fn what_an_agent_said_at_the_end_is_what_it_wrote_after_its_last_call() {
        let wrote = "Let me look. I kept both.";
        assert_eq!(said_at_the_end(&answer(wrote, 12)), "I kept both.");
        // One that only called something more has said it before.
        assert_eq!(said_at_the_end(&answer(wrote, wrote.len())), wrote);
    }

    #[test]
    fn a_long_answer_is_cut_where_a_line_or_a_word_begins() {
        let end = "é".repeat(MOST_SAID - 20);
        let lines = format!("{}cut off\n{end}", "x".repeat(MOST_SAID));
        assert_eq!(said_at_the_end(&answer(&lines, 0)), format!("… {end}"));
        let words = format!("{}cut off {end}", "x".repeat(MOST_SAID));
        assert_eq!(said_at_the_end(&answer(&words, 0)), format!("… off {end}"));
        let one = "x".repeat(MOST_SAID + 5);
        let said = said_at_the_end(&answer(&one, 0));
        assert_eq!(said.chars().count(), MOST_SAID + 2);
        let whole = "x".repeat(MOST_SAID);
        assert_eq!(said_at_the_end(&answer(&whole, 0)), whole);
    }

    #[test]
    fn what_names_no_folder_starts_where_the_task_works() {
        let config: ActonAIConfig = toml::from_str(
            r#"
            [skills]
            paths = ["skills", "/all/skills"]

            [mcp_servers.here]
            command = "server"

            [mcp_servers.elsewhere]
            command = "server"
            cwd = "/elsewhere"

            [mcp_servers.far]
            url = "https://example.invalid/mcp"
            "#,
        )
        .expect("it is a configuration");
        let (own, project) = (Path::new("/worktrees/1"), Path::new("/shop"));
        let config = started_in(config, own, project);
        let cwd = |name: &str| config.mcp_servers[name].cwd.clone();
        assert_eq!(cwd("here"), Some(own.to_path_buf()));
        assert_eq!(cwd("elsewhere"), Some(PathBuf::from("/elsewhere")));
        assert_eq!(cwd("far"), None);
        let paths = config.skills.expect("there are some").paths;
        assert_eq!(paths[0], project.join("skills"));
        assert_eq!(paths[1], PathBuf::from("/all/skills"));
    }
}
