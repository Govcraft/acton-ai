//! One task at work: its worktree, its runtime and its chat, and the actor
//! that holds them.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;
use runtime::sync::watch;

use super::files::{ChangeTask, Changed, TaskKept};
use super::task::{Task, TaskStage};
use super::{TaskError, TaskNow};
use crate::agents::ChosenAgent;
use crate::approval::desk::Approvals;
use crate::clock::TimeSource;
use crate::config::conversation::Finds;
use crate::config::ActonAIConfig;
use crate::conversation::DEFAULT_SYSTEM_PROMPT;
use crate::facade::{ActonAI, ActonAIBuilder};
use crate::instructions::{InstructionFiles, InstructionFilesConfig, InstructionsView};
use crate::llm::SamplingParams;
use crate::memory::ReleaseSession;
use crate::projects::ProjectFile;
use crate::prompt::BackgroundTurn;
use crate::record::{KeepConversation, RecordsConfig, TurnRecords};
use crate::safe_defaults::SafeStart;
use crate::session::asked::Presence;
use crate::session::chat::{Submit, CLOSE_LIMIT};
use crate::session::note::Ending;
use crate::session::open::{OpenChat, OpenError, OpenErrorKind, OpenedChat};
use crate::session::row::{Question, RowId, What};
use crate::session::sessions::{OpenSession, Session, Sessions};
use crate::session::view::View;
use crate::tell;
use crate::tools::builtins::BuiltinTools;
use crate::worktrees::{
    ListWorktrees, MakeWorktree, NotMade, RestWorktree, UseWorktree, Worktree, WorktreesConfig,
};

/// The most characters of an answer that are kept with the task.
const MOST_SAID: usize = 4000;

/// The built-in tools that a task that only looks goes without.
const CHANGES_FILES: [&str; 3] = ["write_file", "edit_file", "bash"];

/// How long a worktree's step may take: a merge waits for the ones before.
pub(super) const GIT_LIMIT: Duration = Duration::from_secs(30 * 60);

type Starts = dyn Fn(SafeStart) -> SafeStart + Send + Sync;
type Adds = dyn Fn(ActonAIBuilder) -> ActonAIBuilder + Send + Sync;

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
    system: String,
    records: Option<RecordsConfig>,
    instructions: Option<InstructionFilesConfig>,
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
            system: DEFAULT_SYSTEM_PROMPT.to_string(),
            records: None,
            instructions: None,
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
        self.instructions = Some(config);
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

    /// The worktrees of the checkout that `folder` is in.
    pub(super) fn worktrees_of(&self, folder: &Path) -> WorktreesConfig {
        let config = WorktreesConfig::new(folder, &self.worktrees);
        let config = config.time_source(self.time.clone());
        let held = self.ai.safeguards();
        let closed = held.closed.iter().chain(&held.shielded);
        closed.fold(config, |config, path| config.closed(path))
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
    /// The folder its tools work in.
    pub folder: PathBuf,
    /// The instruction files of the chat, which can ask the person something
    /// before the task goes on. `None` where the agents are given none.
    pub instructions: Option<TaskInstructions>,
    /// Whether somebody took the files of its worktree away before
    /// ([`Worktree::lost_files`]), so that the agent may speak of changes that
    /// aren't there.
    pub lost_files: bool,
    /// Somebody can answer what the task asks, so its questions wait.
    _person: Arc<Presence>,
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
    /// What it is told as soon as it is open.
    pub(super) words: Option<String>,
    /// Whether its chat was not begun when it was sent on its way.
    pub(super) is_first: bool,
    /// Whether the person agreed to where the chat goes.
    pub(super) agreed: bool,
    /// Whether it works in the project's folder itself.
    pub(super) in_folder: bool,
    /// Outlives a restart of the actor.
    pub(super) runs: watch::Sender<Option<TaskRuns>>,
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

/// To itself: it is open, or not.
#[acton_message]
struct Opened {
    result: Result<TaskRuns, TaskError>,
    task: Option<Task>,
}

/// To itself: the chat does something else than before.
#[acton_message]
struct Seen(Pulse);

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
            said: end_of(&answer.text),
        },
        Ending::Failed => TaskStage::Failed {
            why: answer.why.as_deref().unwrap_or("it failed").to_string(),
        },
        Ending::Stopped | Ending::Left => TaskStage::Stopped,
        _ => TaskStage::BrokenOff,
    })
}

/// The end of an answer, where an agent says what it did.
fn end_of(text: &str) -> String {
    let text = text.trim();
    let from = text.char_indices().rev().nth(MOST_SAID - 1);
    from.map_or(text, |(from, _)| &text[from..]).to_string()
}

/// Holds one task while it is open.
#[acton_actor]
pub(super) struct TaskWork {
    setup: Option<Arc<Setup>>,
    opening: Option<BackgroundTurn>,
    watching: Option<BackgroundTurn>,
    /// What the chat did when it was last looked at.
    known: Option<Pulse>,
    /// Whether it is to stop, and how far the task is then.
    ends: Option<TaskStage>,
    /// Whether it lets go of everything already.
    lets_go: bool,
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
                return Reply::ready();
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
                let has_words = setup.words.is_some();
                watch_chat(actor, has_words.then_some(Pulse::Works));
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
            Reply::pending(async move {
                let view = setup.runs.borrow().as_ref().map(|runs| runs.session.view());
                let stage = view.and_then(|view| pulse.stage(&view));
                let task = match stage {
                    Some(stage) => setup.keep(Changed::Stage(stage)).await.ok(),
                    None => None,
                };
                let is = TaskIs {
                    number: setup.number,
                    run: setup.run,
                    now: pulse.now(),
                    task,
                };
                tell::while_running(&setup.work, is).await;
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
            actor.model.lets_go = true;
            actor.model.watching = None;
            Reply::pending(async move {
                // While the chat is still this program's.
                let mut task = setup.keep(Changed::StageIfWorking(stage)).await.ok();
                if task.is_none() {
                    task = setup.keep(Changed::Nothing).await.ok();
                }
                runs.session.close(CLOSE_LIMIT).await;
                setup.runs.send_replace(None);
                setup.let_go(Some(runs.ai), task.as_ref()).await;
                let (number, run) = (setup.number, setup.run);
                tell::while_running(&setup.work, TaskEnded { number, run, task }).await;
            })
        });
    }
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

async fn say(session: &Session, words: &str) -> Result<(), TaskError> {
    let chat = session.running().await.ok_or(TaskError::Stopping)?;
    let said = chat.ask(Submit::new(Question::new(words))).await;
    let not_said = |why: String| TaskError::NotSaid { why };
    let said = said.map_err(|error| not_said(error.to_string()))?;
    match said.refused {
        Some(why) => Err(not_said(format!("{why:?}"))),
        None => Ok(()),
    }
}

fn not_started(why: impl fmt::Display) -> TaskError {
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
    async fn keep(&self, change: Changed) -> Result<Task, TaskError> {
        let number = self.number;
        let kept: Result<TaskKept, _> = self.files.ask(ChangeTask { number, change }).await;
        let kept = kept.map_err(|error| TaskError::NotKept {
            why: error.to_string(),
        })?;
        kept.result
    }

    /// Lets go of what a run has beside its chat.
    async fn let_go(&self, ai: Option<ActonAI>, task: Option<&Task>) {
        if let Some(ai) = ai {
            if let Err(error) = ai.shutdown().await {
                tracing::warn!(%error, "a task's runtime did not stop cleanly");
            }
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
    }

    /// Opens the task, and lets go of everything where that fails.
    async fn open(&self) -> (Result<TaskRuns, TaskError>, Option<Task>) {
        let task = match self.keep(Changed::Nothing).await {
            Ok(task) if task.stage.is_over() => return (Err(TaskError::IsOver), Some(task)),
            // Another program was first.
            Ok(task) if self.is_first && task.conversation.is_some() => {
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
        let is_new = task.conversation.is_none();
        let mut ai = None;
        let result = self.run(&mut task, opened, &mut ai).await;
        if let Err(why) = &result {
            // Without a worktree it begins again in the folder itself.
            let is_final = !matches!(why, TaskError::NotMade(why) if works_in_folder(why));
            if is_new && is_final {
                let why = why.to_string();
                if let Ok(failed) = self.keep(Changed::Stage(TaskStage::Failed { why })).await {
                    task = failed;
                }
            }
            self.let_go(ai, Some(&task)).await;
            release(&self.how.store, &task.chat).await;
        }
        (result, Some(task))
    }

    async fn open_chat(&self, task: &Task) -> Result<OpenedChat, TaskError> {
        let chat = OpenChat::named(&task.chat);
        let chat = match task.conversation {
            Some(_) => chat,
            None => chat.or_create(),
        };
        let opened = chat.ask(&self.how.store).await.map_err(not_opened)?;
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

    async fn run(
        &self,
        task: &mut Task,
        mut opened: OpenedChat,
        started: &mut Option<ActonAI>,
    ) -> Result<TaskRuns, TaskError> {
        let has_own_folder = task.writes && !self.in_folder;
        let mut lost_files = false;
        let folder = if has_own_folder {
            let worktree = self.worktree(task).await?;
            lost_files = worktree.lost_files;
            if task.worktree.as_ref() != Some(&worktree.id) {
                *task = self.keep(Changed::Worktree(worktree.id)).await?;
            }
            worktree.folder
        } else {
            task.folder.clone()
        };
        let ai = self.launch(task, &folder, has_own_folder).await?;
        *started = Some(ai.clone());

        let providers = ai.providers();
        if task.conversation.is_none() {
            if let Some(agent) = self.agent.clone() {
                let ran = opened.run_as(agent, &providers);
                ran.map_err(not_started)?;
            }
        }
        let mut settings = opened.settings.clone();
        let finds = Finds::new(&providers);
        if let Some(provider) = finds.answering(&settings.opens_on(&finds)) {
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
        let system = self.system(has_own_folder, task.writes);
        let conversation = conversation.system(system).wait_for_room().build().await;
        let rows = opened.rows(&self.how.store).await.map_err(not_opened)?;
        let mut session = OpenSession::new(&ai, &conversation)
            .saved_as(&opened, &self.how.store)
            .with_rows(rows)
            .with_settings(settings);
        let mut instructions = None;
        if let Some(files) = self.how.instructions.clone() {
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
        let person = Arc::new(session.attend().await);
        if let Some(words) = &self.words {
            if task.conversation.is_none() {
                let begins = Changed::Begins(conversation.id().clone());
                *task = self.keep(begins).await?;
            } else {
                *task = self.keep(Changed::Stage(TaskStage::Working)).await?;
            }
            if let Err(why) = say(&session, words).await {
                session.close(CLOSE_LIMIT).await;
                return Err(why);
            }
        }
        Ok(TaskRuns {
            ai,
            sessions,
            session,
            folder,
            instructions,
            lost_files,
            _person: person,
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
        let make = MakeWorktree { made_for };
        let made = self.worktrees.ask_with_timeout(make, GIT_LIMIT).await;
        made.map_err(gone)?.result.map_err(TaskError::NotMade)
    }

    /// The runtime of the task, whose tools work in `folder`.
    async fn launch(
        &self,
        task: &Task,
        folder: &Path,
        is_its_own: bool,
    ) -> Result<ActonAI, TaskError> {
        let approvals = match is_its_own {
            true => Approvals::as_configured().edits_freely_in(folder),
            false => Approvals::as_configured(),
        };
        let mut start = SafeStart::new(folder);
        if !task.writes {
            let tools = BuiltinTools::available().into_iter();
            start = start.builtin_tools(tools.filter(|tool| !CHANGES_FILES.contains(tool)));
        }
        if let Some(change) = &self.how.starts {
            start = change(start);
        }
        let config = self.how.config_for(&self.project, task.writes);
        let config = started_in(config, folder, &task.folder);
        let builder = ActonAI::builder().app_name("acton-ai");
        let builder = builder.safe_start(config, start.ask_through(&approvals));
        let mut builder = builder.map_err(not_started)?;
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
            .beside(&self.how.ai);
        builder.launch().await.map_err(not_started)
    }

    fn system(&self, has_own_folder: bool, writes: bool) -> String {
        let mut system = self.how.system.trim_end().to_string();
        system.push_str("\n\n# The project\n\n");
        system.push_str(&format!("You work on the project {}.", self.project.name));
        if let Some(goal) = &self.project.goal {
            system.push_str(&format!(" Its goal: {goal}"));
        }
        if has_own_folder {
            system.push_str(
                "\n\nThe folder you work in is a copy of the project that is yours alone. \
                 Change files there directly. The user looks at what you changed and merges it, \
                 so don't commit, and don't make branches. Say at the end what you changed and \
                 how you checked it.",
            );
        } else if !writes {
            system.push_str(
                "\n\nYou were asked to look, not to change files. Say at the end what you found.",
            );
        }
        let instructions = self.project.instructions.trim();
        if !instructions.is_empty() {
            system.push_str(&format!("\n\n{instructions}"));
        }
        system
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
