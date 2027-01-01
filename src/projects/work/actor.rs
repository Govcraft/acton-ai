//! The actor that has the tasks of one project.
//!
//! It keeps the list and says which task may begin. Everything that takes
//! time is done beside its mailbox and comes back as a message: each open
//! task has a [`TaskWork`] of its own under this one, git steps are the
//! [`Worktrees`]'s, and files the [`TaskFiles`]'s.

mod again;
mod checks;
mod fits;
mod gate;
mod lead;
mod others;
mod rests;
mod trying;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use acton_reactive::prelude::*;
use tokio::sync::watch;

use super::check::CheckBy;
use super::coordinator::CoordinatorOpened;
use super::files::{Changed, ReadTasks, TaskFiles, TaskList, TasksRead, UnreadableTask};
use super::from_task::{NotFromTask, Numbers, Source};
use super::runs::{
    may_use, works_in_folder, End, GoesOn, HeardToCheck, SaidToTask, Say, Setup, TaskBegan,
    TaskEnded, TaskIs, TaskSpent, TaskUses, TaskWork, GIT_LIMIT,
};
use super::steps::{change, hand_out, who_does, Doer};
use super::task::{title_of, Task, TaskStage, COORDINATOR};
use super::{
    FolderView, HandedOutBy, ProjectView, QueuedFor, Settle, Spending, TaskError, TaskNow,
    TaskRuns, TaskView, WorkConfig,
};
use super::{
    FollowUp, FollowedUp, HandOut, HandedOut, LeaveProject, LookAtTask, LookAtTasks, OpenTask,
    ProjectLeft, ReadTaskDiff, RenameTask, SetTaskBudget, SettleTask, StartTask, StopTask,
    TaskChangeLooked, TaskDiffRead, TaskOpened, TaskSaid, TasksLooked, WatchTasks, WatchingTasks,
};
use crate::accounting::allowances::{
    AllowanceOpened, ChangeAllowance, CloseAllowance, OpenAllowance, Used,
};
use crate::accounting::{Allowance, SpendCarried};
use crate::agents::ChosenAgent;
use crate::approval::desk::Allowed;
use crate::config::conversation::OpensOn;
use crate::projects::folders::Standing;
use crate::projects::{FolderTrouble, FoundProject, ProjectsChanged};
use crate::prompt::BackgroundTurn;
use crate::providers::ProviderLocation;
use crate::tell;
use crate::types::{AllowanceId, ProjectVisitId, WorktreeId};
use crate::worktrees::{LookAtChange, NotMade, ReadDiff, Worktrees};

/// How many tasks are at work at once where the project doesn't say.
const AT_ONCE: usize = 3;

/// To itself: what a task's file says now.
#[acton_message]
struct IsNow(Task);

/// To itself: a task was handed out, or not.
#[acton_message]
struct Added {
    result: Result<(Task, Option<ChosenAgent>), TaskError>,
    words: String,
    /// How often everything had been stopped when it was asked for.
    stops: usize,
    asker: OutboundEnvelope,
}

/// To itself: what a look found.
#[acton_message]
struct Looked {
    result: Result<Found, TaskError>,
    /// Who asked for it, unless it was the actor itself.
    asker: Option<OutboundEnvelope>,
}

#[derive(Clone, Debug)]
pub(super) struct Found {
    pub(super) list: Arc<TaskList>,
    /// The project's folders.
    pub(super) folders: Vec<Standing>,
    /// Those that another program has open, by number.
    pub(super) elsewhere: Vec<u32>,
    /// Those whose chat is gone.
    pub(super) without_chat: Vec<u32>,
}

/// To itself: what became of a decision.
#[acton_message]
struct Settled {
    number: u32,
    result: Result<Task, TaskError>,
    asker: OutboundEnvelope,
}

/// To itself: there is somebody for the worktrees of this folder.
#[acton_message]
pub(super) struct HasWorktrees {
    pub(super) folder: PathBuf,
    pub(super) worktrees: ActorHandle,
}

/// To itself: how the project's folders are, after its file was changed.
#[acton_message]
struct FoldersLooked {
    folders: Vec<Standing>,
}

/// To itself: the tasks used something.
#[acton_message]
struct ProjectUses;

/// To itself: the tasks as their files are now, for what other programs
/// spent.
#[acton_message]
struct SpentElsewhere(Arc<TaskList>);

// =============================================================================
// The actor
// =============================================================================

/// Has the tasks of one project. See the
/// [module documentation](crate::projects::work).
///
/// ```rust,ignore
/// let work = ProjectWork::start(&config, project).await;
/// let view = work.ask(WatchTasks).await?.view;
///
/// let task = work
///     .ask(HandOut {
///         agent: Some("builder".to_string()),
///         words: "Add streaming percentiles.".to_string(),
///         title: None,
///         writes: true,
///         folder: None,
///         budget: None,
///     })
///     .await?
///     .result?;
/// // Later, when the person looks:
/// let number = task.number;
/// let change = work.ask(LookAtTask { number }).await?.result?;
/// if let Ok(into) = &change.fits {
///     let how = Settle::Merge {
///         change: change.id.clone(),
///         onto: into.branch.clone(),
///         how: MergeAs::Commit("Add streaming percentiles".to_string()),
///     };
///     work.ask(SettleTask { number, how }).await?.result?;
/// }
/// ```
#[acton_actor]
pub struct ProjectWork {
    how: Option<Arc<WorkConfig>>,
    files: Option<ActorHandle>,
    project: Option<Arc<FoundProject>>,
    tasks: Entries,
    unreadable: Arc<[UnreadableTask]>,
    /// Who makes the worktrees, for each folder.
    worktrees: HashMap<PathBuf, ActorHandle>,
    /// The folders that will have somebody for that in a moment.
    coming: HashSet<PathBuf>,
    /// The folders where none can be made.
    without: HashMap<PathBuf, NotMade>,
    /// The folders of the project where nothing begins.
    troubled: HashMap<PathBuf, FolderTrouble>,
    /// How many runs of tasks there were.
    runs: usize,
    /// How many tasks are being handed out.
    adding: usize,
    /// Who waits for everything to be closed. Until then nothing begins.
    leaving: Vec<OutboundEnvelope>,
    /// How often everything was stopped.
    stops: usize,
    /// Whether the person works in the project, so that what broke off may go
    /// on.
    entered: bool,
    /// How often the person came to work in it.
    visits: usize,
    /// Changes when the commands that the person tries are to stop.
    trials: tokio::sync::watch::Sender<usize>,
    /// How the tasks' files were when they were last looked at.
    seen: Arc<super::files::Stamps>,
    lead: gate::Lead,
    hears: lead::Hears,
    /// Names this program in the files of the tasks that it opens.
    visit: Option<ProjectVisitId>,
    spend: Spend,
    view: watch::Sender<ProjectView>,
}

/// What the project's tasks used, and what the accountant was told.
#[derive(Debug, Default)]
struct Spend {
    /// The accountant, and whose limit the project's is there.
    books: Option<(ActorHandle, AllowanceId)>,
    /// What all tasks used, as the accountant counts it.
    used: Option<watch::Receiver<Used>>,
    /// Waits until that is more.
    counting: Option<BackgroundTurn>,
    /// What runs that are over added to the files of tasks. The accountant
    /// counted it when it was used.
    kept_here: SpendCarried,
    /// What tasks used that another program has, by number, with how often
    /// their files had changed then.
    elsewhere: BTreeMap<u32, (u32, SpendCarried)>,
    /// What the project may use, and what it used before or elsewhere, as
    /// the accountant was told last.
    told: Option<(Allowance, SpendCarried)>,
    /// How often the accountant was told something.
    nth: u64,
}

impl Spend {
    /// Counts what a run wrote down with the rest, now that its task is what
    /// its file says.
    fn run_is_over(&mut self, entry: &mut Entry) {
        if let Some(uses) = entry.uses.take() {
            self.kept_here.add(&uses.kept);
        }
    }
}

/// The project's tasks by number, and its coordinator, which is run like one.
///
/// Whatever comes with a number from outside is looked for among the tasks
/// alone, so nobody can settle the coordinator, or hand it a limit.
#[derive(Debug, Default)]
struct Entries {
    tasks: BTreeMap<u32, Entry>,
    coordinator: Option<Entry>,
}

impl Deref for Entries {
    type Target = BTreeMap<u32, Entry>;

    fn deref(&self) -> &Self::Target {
        &self.tasks
    }
}

impl DerefMut for Entries {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.tasks
    }
}

impl Entries {
    fn any(&self, number: &u32) -> Option<&Entry> {
        match *number {
            COORDINATOR => self.coordinator.as_ref(),
            _ => self.tasks.get(number),
        }
    }

    fn any_mut(&mut self, number: &u32) -> Option<&mut Entry> {
        match *number {
            COORDINATOR => self.coordinator.as_mut(),
            _ => self.tasks.get_mut(number),
        }
    }

    fn all(&self) -> impl Iterator<Item = &Entry> {
        self.tasks.values().chain(&self.coordinator)
    }

    fn all_mut(&mut self) -> impl Iterator<Item = &mut Entry> {
        self.tasks.values_mut().chain(&mut self.coordinator)
    }
}

#[derive(Debug)]
struct Entry {
    task: Task,
    now: TaskNow,
    runs: Option<TaskRuns>,
    chat_is_gone: bool,
    /// The run it is in, and the actor that has it.
    child: Option<(usize, SupervisedChild)>,
    /// Who it is given to, while that is not in its chat yet.
    agent: Option<ChosenAgent>,
    /// Who the coordinator is, when its chat was last to be opened.
    coordinates: Option<Doer>,
    /// What it is told as soon as it is open.
    words: Option<String>,
    /// Whether its agent takes up what it was asked last as soon as it is
    /// open.
    goes_on: Option<GoesOn>,
    /// Why it did not go on when it was to.
    trouble: Option<TaskError>,
    /// Whether nothing but a place is missing for it to begin.
    is_queued: bool,
    /// What the coordinator says to it as soon as there is a place.
    to_tell: Option<gate::ToTell>,
    /// Whether the person agreed to where the chat goes. It holds until the
    /// task is open, or can't be opened.
    agreed: bool,
    /// Who hears when it is open.
    opening: Vec<Asker>,
    /// What is to be done once it has let go.
    after: Vec<(Option<Settle>, OutboundEnvelope)>,
    /// What it uses, while the accountant counts it.
    uses: Option<Uses>,
    /// What checks its work.
    check_by: tokio::sync::watch::Sender<Option<CheckBy>>,
    /// Whether its work is to be checked once its chat is open.
    is_to_check: bool,
    /// Whether its actor has still to hear that. What it says until then is
    /// from before.
    hears_of_check: bool,
    /// What the person allowed for the whole chat when it was open here last.
    /// They said it for the chat and needn't know that it was closed.
    allowed: Option<Allowed>,
    /// How it lets go of its chat when it has nothing to do.
    rest: rests::Rest,
}

/// What a run of a task uses.
#[derive(Debug)]
struct Uses {
    /// Whose limit the task's is for the accountant.
    id: AllowanceId,
    used: Used,
    /// What the task had used when the run began.
    before: SpendCarried,
    /// What the run added to the task's file.
    kept: SpendCarried,
    /// What it may use, as the accountant was told last.
    told: Option<Allowance>,
}

#[derive(Clone, Debug)]
enum Asker {
    Opens(OutboundEnvelope),
    Follows(OutboundEnvelope),
    /// The person, who opens the coordinator's chat.
    Coordinates(OutboundEnvelope),
    /// The coordinator, which told this task something.
    Told(OutboundEnvelope, Box<Task>),
    /// The person, who wants another version of its change.
    Fits(fits::Fits),
}

impl Asker {
    async fn hears(self, result: Result<TaskRuns, TaskError>) {
        match self {
            Self::Opens(asker) => tell::the_asker(&asker, TaskOpened { result }).await,
            Self::Coordinates(asker) => {
                tell::the_asker(&asker, CoordinatorOpened { result }).await;
            }
            Self::Follows(asker) => {
                let result = result.map(drop);
                tell::the_asker(&asker, FollowedUp { result }).await;
            }
            Self::Told(asker, task) => {
                let result = result.map(|_| *task);
                tell::the_asker(&asker, HandedOut { result }).await;
            }
            Self::Fits(fits) => fits.hears(result.map(drop)).await,
        }
    }
}

impl Entry {
    fn new(task: Task) -> Self {
        Self {
            task,
            now: TaskNow::AtRest,
            runs: None,
            chat_is_gone: false,
            child: None,
            agent: None,
            coordinates: None,
            words: None,
            goes_on: None,
            trouble: None,
            is_queued: false,
            to_tell: None,
            agreed: false,
            opening: Vec::new(),
            after: Vec::new(),
            uses: None,
            check_by: tokio::sync::watch::Sender::default(),
            is_to_check: false,
            hears_of_check: false,
            allowed: None,
            rest: rests::Rest::default(),
        }
    }

    /// Whether somebody stops it and nothing else was decided about it yet.
    fn only_lets_go(&self) -> bool {
        let is_only_stopped = self.after.iter().all(|(how, _)| how.is_none());
        self.now == TaskNow::Stopping && !self.after.is_empty() && is_only_stopped
    }

    /// Has it wait for nothing any more, and says who waited for it.
    fn leaves_queue(&mut self) -> Vec<Asker> {
        self.is_queued = false;
        self.goes_on = None;
        self.agreed = false;
        self.now = TaskNow::AtRest;
        std::mem::take(&mut self.opening)
    }

    /// Notes how its work is checked from now on.
    fn is_checked_by(&self, project: &FoundProject, home: &Path) {
        let by = CheckBy::of(&self.task, project, home);
        self.check_by.send_if_modified(|was| {
            let is_other = *was != by;
            *was = by;
            is_other
        });
    }

    fn is_run(&self, run: usize) -> bool {
        self.child.as_ref().is_some_and(|(this, _)| *this == run)
    }
}

type Work = ManagedActor<Started, ProjectWork, Supervising>;

/// Answers one asker, off the mailbox's way.
fn answer<M: ActonMessage + 'static>(actor: &Work, asker: OutboundEnvelope, with: M) {
    tell::the_asker_meanwhile(actor.handle(), asker, with);
}

fn said(actor: &Work, asker: OutboundEnvelope, result: Result<Task, TaskError>) {
    answer(actor, asker, TaskSaid { result });
}

impl ProjectWork {
    /// Starts the actor for `project`, and reads which tasks there are. None
    /// of them begins.
    ///
    /// It hears of a change to the project's file from a
    /// [`ProjectKeeper`](crate::projects::ProjectKeeper) in the same
    /// runtime. What it says counts for the tasks that begin afterwards.
    pub async fn start(how: &WorkConfig, project: &FoundProject) -> ActorHandle {
        let mut runtime = how.ai.runtime().clone();
        let files = TaskFiles::start(&mut runtime, how.tasks.join(&project.key)).await;
        let mut work = runtime.new_supervisor_with_name::<Self>(
            format!("project-{}", project.key),
            SupervisionStrategy::OneForOne,
        );
        work.model.how = Some(Arc::new(how.clone()));
        work.model.files = Some(files);
        work.model.visit = Some(ProjectVisitId::new());
        work.model.project = Some(Arc::new(project.clone()));
        if let Some(accountant) = how.ai.accountant() {
            let open = OpenAllowance {
                name: format!("the project {}", project.project.name),
                may_use: project.project.budget,
                before: SpendCarried::new(),
            };
            let opened: Result<AllowanceOpened, _> = accountant.ask(open).await;
            match opened {
                Ok(AllowanceOpened { id, used }) => {
                    work.model.spend.books = Some((accountant.clone(), id));
                    work.model.spend.used = Some(used);
                }
                Err(error) => tracing::warn!(%error, "nobody counts what a project uses"),
            }
        }
        from_the_person(&mut work);
        from_the_tasks(&mut work);
        from_itself(&mut work);
        gate::handlers(&mut work);
        lead::handlers(&mut work);
        again::handlers(&mut work);
        checks::handlers(&mut work);
        fits::handlers(&mut work);
        others::handlers(&mut work);
        rests::handlers(&mut work);
        trying::handlers(&mut work);
        work.after_start(|actor| {
            let me = actor.handle().clone();
            Reply::pending(async move {
                me.subscribe::<ProjectsChanged>().await;
                me.send(ProjectUses).await;
            })
        });
        work.before_stop(|actor| {
            // The actor waits for the work beside its mailbox.
            actor.model.trials.send_modify(|stopped| *stopped += 1);
            Reply::ready()
        });
        work.after_stop(|actor| {
            let books = actor.model.spend.books.clone();
            Reply::pending(async move {
                if let Some((accountant, id)) = books {
                    // One that has stopped counts for nobody.
                    let _ = accountant.ask(CloseAllowance { id }).await;
                }
            })
        });
        let work: ActorHandle = work.start().await.into();
        if let Err(error) = work.ask(LookAtTasks).await {
            tracing::warn!(%error, "a project's tasks are not known yet");
        }
        work
    }

    fn folders(&self) -> Arc<[FolderView]> {
        let (Some(how), Some(project)) = (&self.how, &self.project) else {
            return Arc::default();
        };
        let folders = project.project.folders_at(&how.home).into_iter();
        let folders = folders.map(|path| FolderView {
            trouble: self.troubled.get(&path).cloned(),
            no_worktrees: self.without.get(&path).cloned(),
            path,
        });
        folders.collect()
    }

    /// Takes over what was found out about the project's folders.
    fn stand(&mut self, folders: &[Standing]) {
        let troubled = folders.iter();
        let troubled = troubled.filter_map(|one| Some((one.path.clone(), one.trouble.clone()?)));
        self.troubled = troubled.collect();
    }

    fn view(&self) -> ProjectView {
        let project_may = (self.project.as_ref()).map(|project| project.project.budget);
        let tasks = self.tasks.values().map(|entry| TaskView {
            task: Arc::new(entry.task.clone()),
            now: entry.now.clone(),
            runs: entry.runs.clone(),
            chat_is_gone: entry.chat_is_gone,
            spending: self.used_by(entry),
            spent_on_checks: self.used_on_checks(&entry.task),
            why_not: self.why_not(entry),
        });
        ProjectView {
            project: self.project.clone(),
            tasks: tasks.collect(),
            unreadable: Arc::clone(&self.unreadable),
            folders: self.folders(),
            spending: Spending::new(&self.all_used(), project_may.unwrap_or_default()),
            asks: self.lead.asked(),
            coordinator: self.coordinator_view(),
            is_stopped: self.lead.is_stopped(),
        }
    }

    /// What a task used, and what it may.
    fn used_by(&self, entry: &Entry) -> Spending {
        let may_use = self.may_use(&entry.task);
        if let Some(uses) = &entry.uses {
            return Spending::new(&uses.used, may_use);
        }
        Spending::new(&self.cost_of(&entry.task.spent), may_use)
    }

    fn cost_of(&self, spent: &SpendCarried) -> Used {
        let pricing = self.how.as_ref().map(|how| how.ai.pricing());
        Used::of(spent, &pricing.unwrap_or_default())
    }

    /// What the second agent used that checks a task's work.
    fn used_on_checks(&self, task: &Task) -> Spending {
        if task.spent_on_checks.is_empty() {
            return Spending::default();
        }
        Spending::new(&self.cost_of(&task.spent_on_checks), Allowance::default())
    }

    /// What a task may use.
    fn may_use(&self, task: &Task) -> Allowance {
        let project = self.project.as_ref();
        project.map_or_else(Allowance::default, |project| {
            may_use(task, &project.project)
        })
    }

    /// What all tasks used together.
    fn all_used(&self) -> Used {
        let used = self.spend.used.as_ref();
        used.map_or_else(Used::default, |used| used.borrow().clone())
    }

    /// What the files say that all tasks used, without what the accountant
    /// counted here.
    ///
    /// A run writes down what it uses while it works, and the file can be
    /// read before the run has said so. So a task that is counted here is
    /// taken as it was when its run began, until that is over.
    fn spent_before(&self) -> SpendCarried {
        let mut all = SpendCarried::new();
        for entry in self.tasks.all() {
            let number = &entry.task.number;
            if let Some(uses) = &entry.uses {
                all.add(&uses.before);
                continue;
            }
            let later = self.spend.elsewhere.get(number);
            let later = later.filter(|(revision, _)| *revision > entry.task.revision);
            all.add(later.map_or(&entry.task.spent, |(_, spent)| spent));
        }
        let unseen = self.spend.elsewhere.iter();
        let unseen = unseen.filter(|(number, _)| self.tasks.any(number).is_none());
        unseen.for_each(|(_, (_, spent))| all.add(spent));
        all.beyond(&self.spend.kept_here)
    }

    fn publish(&self) {
        self.view.send_replace(self.view());
    }

    /// What a task would begin with that is to start from the one with this
    /// number.
    pub(super) fn source(&self, number: Option<u32>) -> Result<Option<Source>, TaskError> {
        let Some(number) = number else {
            return Ok(None);
        };
        let not = |why| TaskError::NotFromTask { task: number, why };
        let entry = self.tasks.get(&number);
        let entry = entry.ok_or_else(|| not(NotFromTask::NoSuchTask))?;
        let worktrees = self.worktrees.get(&entry.task.folder);
        let worktrees = worktrees.ok_or_else(|| not(NotFromTask::NoChange))?;
        let source = Source::of(Some(&entry.task), worktrees).map_err(not)?;
        match entry.now {
            TaskNow::AtRest | TaskNow::Open => Ok(Some(source)),
            _ => Err(not(NotFromTask::AtWork)),
        }
    }

    /// What the tasks are called, for what is told of their worktrees.
    pub(super) fn numbers(&self) -> Numbers {
        Numbers::of(self.tasks.values().map(|entry| &entry.task))
    }

    /// Whether tasks that write do so in the project's folder itself.
    fn writes_in(&self, folder: &Path) -> bool {
        let project = self.project.as_ref();
        project.is_some_and(|project| !project.project.worktrees)
            || self.without.contains_key(folder)
    }

    /// What keeps a task from beginning. `None` when it can.
    fn waits_for(&self, number: u32) -> Option<QueuedFor> {
        let entry = self.tasks.get(&number)?;
        let budget = self.project.as_ref()?.project.budget;
        // One that has begun can be opened to be read, which costs nothing.
        // Whatever it asks a model for is refused.
        let has_begun = entry.task.conversation.is_some();
        if !has_begun && Spending::new(&self.all_used(), budget).is_used_up() {
            return Some(QueuedFor::Budget);
        }
        let at_work = || {
            let at_work = self.tasks.values();
            at_work.filter(|other| other.now.is_at_work() && other.task.number != number)
        };
        let most = self.project.as_ref()?.project.tasks_at_once;
        if at_work().count() >= most.map_or(AT_ONCE, usize::from) {
            return Some(QueuedFor::Place);
        }
        let task = &entry.task;
        if task.writes && task.may_work_in_the_folder() && self.writes_in(&task.folder) {
            let mut writers = at_work().filter(|other| {
                let other = &other.task;
                other.writes && other.may_work_in_the_folder() && other.folder == task.folder
            });
            if let Some(other) = writers.next() {
                return Some(QueuedFor::Files(other.task.number));
            }
        }
        let shares_a_model = most.is_none()
            && self.is_here(&task.provider)
            && at_work().any(|other| other.task.provider == task.provider);
        shares_a_model.then_some(QueuedFor::Model)
    }
}

fn from_the_person(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.mutate_on_sync::<LookAtTasks>(|actor, ctx| look(actor, Some(ctx.reply_envelope())));
    work.act_on::<WatchTasks>(|actor, ctx| {
        let view = actor.model.view.subscribe();
        let asker = ctx.reply_envelope();
        Reply::pending(async move { tell::the_asker(&asker, WatchingTasks { view }).await })
    });
    work.mutate_on_sync::<HandOut>(|actor, ctx| {
        let asked = (ctx.message().clone(), HandedOutBy::ThePerson);
        keep(actor, asked, None, ctx.reply_envelope());
    });
    work.mutate_on_sync::<StartTask>(|actor, ctx| {
        let (number, asker) = (ctx.message().number, ctx.reply_envelope());
        let is_leaving = !actor.model.leaving.is_empty();
        let goes_on = !is_leaving && actor.model.tasks.get(&number).is_some_and(again::may_go_on);
        if goes_on {
            return again::said_so(actor, number, asker);
        }
        let result = match actor.model.tasks.get_mut(&number) {
            None => Err(TaskError::NoSuchTask),
            Some(_) if is_leaving => Err(TaskError::Stopping),
            Some(entry) => match why_not(entry) {
                Some(why) => Err(why),
                None if entry.task.conversation.is_some() || entry.child.is_some() => {
                    Err(TaskError::HasBegun)
                }
                None => {
                    entry.is_queued = true;
                    let words = &entry.task.words;
                    entry.words.get_or_insert_with(|| words.clone());
                    Ok(entry.task.clone())
                }
            },
        };
        said(actor, asker, result);
        go_on(actor);
    });
    work.mutate_on_sync::<OpenTask>(|actor, ctx| {
        let OpenTask { number, agreed } = *ctx.message();
        open(
            actor,
            number,
            agreed,
            None,
            Asker::Opens(ctx.reply_envelope()),
        );
    });
    work.mutate_on_sync::<FollowUp>(|actor, ctx| {
        let FollowUp {
            number,
            words,
            agreed,
        } = ctx.message().clone();
        let asker = Asker::Follows(ctx.reply_envelope());
        open(actor, number, agreed, Some(words), asker);
    });
    work.mutate_on_sync::<StopTask>(|actor, ctx| {
        let (number, asker) = (ctx.message().number, ctx.reply_envelope());
        actor.model.lead.leaves_alone(number);
        end(actor, number, TaskStage::Stopped, None, asker);
    });
    work.mutate_on_sync::<SettleTask>(|actor, ctx| {
        let SettleTask { number, how } = ctx.message().clone();
        let asker = ctx.reply_envelope();
        end(actor, number, TaskStage::Stopped, Some(how), asker);
    });
    work.mutate_on_sync::<RenameTask>(|actor, ctx| {
        let RenameTask { number, title } = ctx.message().clone();
        let title = Changed::Title(title_of(&title));
        change_task(actor, number, title, ctx.reply_envelope());
    });
    work.mutate_on_sync::<SetTaskBudget>(|actor, ctx| {
        let SetTaskBudget { number, budget } = *ctx.message();
        change_task(actor, number, Changed::Budget(budget), ctx.reply_envelope());
    });
    work.mutate_on_sync::<LookAtTask>(|actor, ctx| {
        let (number, asker) = (ctx.message().number, ctx.reply_envelope());
        match own_worktree(actor, number) {
            Err(why) => answer(actor, asker, TaskChangeLooked { result: Err(why) }),
            Ok((worktrees, worktree)) => {
                let numbers = actor.model.numbers();
                actor.handle().tracker().spawn(async move {
                    let look = LookAtChange { worktree };
                    let result = match worktrees.ask_with_timeout(look, GIT_LIMIT).await {
                        Ok(looked) => match looked.result {
                            Ok(change) => Ok(numbers.in_change(change)),
                            Err(why) => Err(TaskError::Worktree(why)),
                        },
                        Err(error) => Err(no_answer(&error)),
                    };
                    tell::the_asker(&asker, TaskChangeLooked { result }).await;
                });
            }
        }
    });
    work.mutate_on_sync::<ReadTaskDiff>(|actor, ctx| {
        let ReadTaskDiff {
            number,
            change,
            path,
        } = ctx.message().clone();
        let asker = ctx.reply_envelope();
        match own_worktree(actor, number) {
            Err(why) => answer(actor, asker, TaskDiffRead { result: Err(why) }),
            Ok((worktrees, worktree)) => {
                actor.handle().tracker().spawn(async move {
                    let read = ReadDiff {
                        worktree,
                        change,
                        path,
                    };
                    let result = match worktrees.ask_with_timeout(read, GIT_LIMIT).await {
                        Ok(read) => read.result.map_err(TaskError::Worktree),
                        Err(error) => Err(no_answer(&error)),
                    };
                    tell::the_asker(&asker, TaskDiffRead { result }).await;
                });
            }
        }
    });
    work.mutate_on_sync::<LeaveProject>(|actor, ctx| {
        actor.model.leaving.push(ctx.reply_envelope());
        // Who comes back enters anew.
        actor.model.entered = false;
        actor.model.trials.send_modify(|stopped| *stopped += 1);
        gate::nobody_answers(actor, &TaskError::Stopping);
        let (mut open, mut askers) = (Vec::new(), Vec::new());
        let mut later = Vec::new();
        for entry in actor.model.tasks.all_mut() {
            // Whoever comes back is asked again.
            entry.allowed = None;
            if entry.child.is_some() {
                open.push(entry.task.number);
            } else if entry.is_queued {
                if entry.goes_on.is_some() {
                    later.push(entry.task.number);
                }
                askers.append(&mut entry.leaves_queue());
            }
        }
        hear(actor, askers, &Err(TaskError::Stopping));
        again::are_left(actor, &later);
        for number in open {
            stop(actor, number, TaskStage::BrokenOff);
        }
        actor.model.publish();
        has_left(actor);
    });
}

fn from_the_tasks(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.mutate_on_sync::<TaskBegan>(|actor, ctx| {
        let TaskBegan {
            number,
            run,
            result,
            task,
        } = ctx.message().clone();
        let is_leaving = !actor.model.leaving.is_empty();
        let Some(entry) = actor.model.tasks.any_mut(&number) else {
            return;
        };
        if !entry.is_run(run) {
            return;
        }
        if let Some(task) = task {
            entry.task = task;
        }
        let why = match &result {
            Ok(runs) => {
                entry.runs = Some(runs.clone());
                entry.agent = None;
                entry.agreed = false;
                let went_on = entry.goes_on.take().is_some();
                let works = went_on && entry.task.stage == TaskStage::Working;
                let works = entry.words.take().is_some() || works;
                if entry.now != TaskNow::Stopping {
                    entry.now = match works {
                        true => TaskNow::Working,
                        false => TaskNow::Open,
                    };
                }
                let askers = std::mem::take(&mut entry.opening);
                // Who hears that it is open finds it being checked.
                checks::begins(actor, number);
                hear(actor, askers, &result);
                if number == COORDINATOR {
                    lead::is_open(actor);
                }
                go_on(actor);
                return;
            }
            Err(why) => why.clone(),
        };
        let child = entry.child.take();
        actor.model.spend.run_is_over(entry);
        entry.now = match why {
            TaskError::OpenElsewhere => TaskNow::Elsewhere,
            _ => TaskNow::AtRest,
        };
        entry.chat_is_gone |= why == TaskError::ChatGone;
        let begins_again = match &why {
            TaskError::NotMade(why) if works_in_folder(why) => Some(why.clone()),
            _ => None,
        };
        let folder = entry.task.folder.clone();
        if begins_again.is_some() && entry.after.is_empty() && !is_leaving {
            // It waits for others that write in the folder.
            entry.is_queued = true;
        } else {
            entry.words = None;
            entry.agreed = false;
            entry.is_to_check = false;
            entry.hears_of_check = false;
            if entry.goes_on.take().is_some() && why != TaskError::OpenElsewhere {
                entry.trouble = Some(why);
            }
            let askers = std::mem::take(&mut entry.opening);
            hear(actor, askers, &result);
        }
        if let Some(why) = begins_again {
            actor.model.without.insert(folder, why);
        }
        let_go_of(actor, child);
        ended(actor, number);
    });
    work.mutate_on_sync::<TaskIs>(|actor, ctx| {
        let TaskIs {
            number,
            run,
            now,
            task,
        } = ctx.message().clone();
        let Some(entry) = actor.model.tasks.any_mut(&number) else {
            return;
        };
        if !entry.is_run(run) {
            return;
        }
        if let Some(task) = task {
            entry.task = task;
        }
        if entry.now != TaskNow::Stopping && !entry.hears_of_check {
            entry.now = now;
        }
        go_on(actor);
    });
    work.mutate_on_sync::<HeardToCheck>(|actor, ctx| {
        let HeardToCheck { number, run } = ctx.message().clone();
        let entry = actor.model.tasks.any_mut(&number);
        if let Some(entry) = entry.filter(|entry| entry.is_run(run)) {
            entry.hears_of_check = false;
        }
    });
    work.mutate_on_sync::<TaskUses>(|actor, ctx| {
        let TaskUses {
            number,
            run,
            id,
            before,
            used,
        } = ctx.message().clone();
        let entry = actor.model.tasks.any_mut(&number);
        let Some(entry) = entry.filter(|entry| entry.is_run(run)) else {
            return;
        };
        match &mut entry.uses {
            Some(uses) => uses.used = used,
            none => {
                *none = Some(Uses {
                    id,
                    used,
                    before,
                    kept: SpendCarried::new(),
                    told: None,
                });
            }
        }
        go_on(actor);
    });
    work.mutate_on_sync::<TaskSpent>(|actor, ctx| {
        let TaskSpent { more, task } = ctx.message().clone();
        if let Some(entry) = actor.model.tasks.any_mut(&task.number) {
            if let Some(uses) = &mut entry.uses {
                uses.kept.add(&more);
            }
            if task.revision > entry.task.revision {
                entry.task = task;
            }
        }
        go_on(actor);
        // Another program may have written down something too.
        let (files, me) = (actor.model.files.clone(), actor.handle().clone());
        actor.handle().tracker().spawn(async move {
            let Some(files) = files else { return };
            let read: Result<TasksRead, _> = files.ask(ReadTasks).await;
            if let Some(list) = read.ok().and_then(|read| read.result.ok()) {
                tell::while_running(&me, SpentElsewhere(list)).await;
            }
        });
    });
    work.mutate_on_sync::<TaskEnded>(|actor, ctx| {
        let TaskEnded {
            number,
            run,
            task,
            allowed,
        } = ctx.message().clone();
        let is_leaving = !actor.model.leaving.is_empty();
        let Some(entry) = actor.model.tasks.any_mut(&number) else {
            return;
        };
        if !entry.is_run(run) {
            return;
        }
        if let Some(task) = task {
            entry.task = task;
        }
        entry.runs = None;
        entry.allowed = allowed.filter(|_| !is_leaving);
        entry.hears_of_check = false;
        actor.model.spend.run_is_over(entry);
        entry.now = TaskNow::AtRest;
        let child = entry.child.take();
        let_go_of(actor, child);
        ended(actor, number);
    });
}

fn from_itself(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.mutate_on_sync::<Added>(|actor, ctx| {
        let Added {
            result,
            words,
            stops,
            asker,
        } = ctx.message().clone();
        let was_stopped = stops != actor.model.stops;
        actor.model.adding = actor.model.adding.saturating_sub(1);
        let result = result.map(|(task, agent)| {
            let mut entry = Entry::new(task.clone());
            entry.agent = agent;
            entry.words = Some(words);
            entry.is_queued = actor.model.leaving.is_empty() && !was_stopped;
            actor.model.tasks.insert(task.number, entry);
            task
        });
        answer(actor, asker, HandedOut { result });
        go_on(actor);
        has_left(actor);
    });
    work.mutate_on_sync::<Looked>(|actor, ctx| {
        let Looked { result, asker } = ctx.message().clone();
        let result = result.map(|found| {
            take_in(&mut actor.model, &found);
            go_on(actor);
            actor.model.view()
        });
        match (asker, result) {
            (Some(asker), result) => answer(actor, asker, TasksLooked { result }),
            (None, Err(error)) => tracing::warn!(%error, "a project's tasks can't be read"),
            (None, Ok(_)) => {}
        }
    });
    work.mutate_on_sync::<Settled>(|actor, ctx| {
        let Settled {
            number,
            result,
            asker,
        } = ctx.message().clone();
        if let Some(entry) = actor.model.tasks.get_mut(&number) {
            if let Ok(task) = &result {
                entry.task = task.clone();
            }
            if entry.child.is_none() && entry.now == TaskNow::Stopping {
                entry.now = match result {
                    Err(TaskError::OpenElsewhere) => TaskNow::Elsewhere,
                    _ => TaskNow::AtRest,
                };
            }
        }
        said(actor, asker, result);
        go_on(actor);
        has_left(actor);
    });
    work.mutate_on_sync::<IsNow>(|actor, ctx| {
        let now = &ctx.message().0;
        let entry = actor.model.tasks.get_mut(&now.number);
        if let Some(entry) = entry.filter(|entry| entry.task.revision < now.revision) {
            entry.task = now.clone();
        }
    });
    work.mutate_on_sync::<HasWorktrees>(|actor, ctx| {
        let HasWorktrees { folder, worktrees } = ctx.message().clone();
        actor.model.coming.remove(&folder);
        actor.model.worktrees.entry(folder).or_insert(worktrees);
        go_on(actor);
    });
    work.mutate_on_sync::<ProjectUses>(|actor, _| {
        if let Some(used) = &mut actor.model.spend.used {
            used.mark_unchanged();
            let mut used = used.clone();
            let changed = async move {
                if used.changed().await.is_err() {
                    // The accountant has stopped.
                    std::future::pending::<()>().await;
                }
                ProjectUses
            };
            let counting = BackgroundTurn::start(actor.handle(), changed);
            actor.model.spend.counting = Some(counting);
        }
        go_on(actor);
    });
    work.mutate_on_sync::<SpentElsewhere>(|actor, ctx| {
        let list = &ctx.message().0;
        for task in list.tasks.iter().chain(&list.coordinator) {
            let spent = (task.revision, task.spent.clone());
            actor.model.spend.elsewhere.insert(task.number, spent);
        }
        go_on(actor);
    });
    work.mutate_on_sync::<FoldersLooked>(|actor, ctx| {
        actor.model.stand(&ctx.message().folders);
        actor.model.publish();
    });
    work.mutate_on_sync::<ProjectsChanged>(|actor, ctx| {
        let key = actor.model.project.as_ref().map(|project| &project.key);
        let now = key.and_then(|key| ctx.message().now.get(key));
        // One whose file is gone goes on as it was until the person leaves.
        if let Some(now) = now.cloned() {
            looks_at_folders(actor, &now);
            if let Some(how) = actor.model.how.clone() {
                for entry in actor.model.tasks.all_mut() {
                    entry.is_checked_by(&now, &how.home);
                }
            }
            actor.model.project = Some(Arc::new(now));
            gate::has_a_budget(actor);
            go_on(actor);
        }
    });
}

/// Finds out how the folders of `project` are, beside the mailbox.
fn looks_at_folders(actor: &Work, project: &FoundProject) {
    let Some(how) = actor.model.how.clone() else {
        return;
    };
    let (me, project) = (actor.handle().clone(), project.project.clone());
    actor.handle().tracker().spawn(async move {
        let folders = how.folders_of(&project).await;
        tell::while_running(&me, FoldersLooked { folders }).await;
    });
}

/// Keeps a task that was handed out, by whom it says. `doer` is who does it,
/// where that is known already.
fn keep(
    actor: &mut Work,
    (asked, by): (HandOut, HandedOutBy),
    doer: Option<Doer>,
    asker: OutboundEnvelope,
) {
    let model = &actor.model;
    let (Some(how), Some(files), Some(project)) = (&model.how, &model.files, &model.project) else {
        return;
    };
    let (how, files, project) = (Arc::clone(how), files.clone(), Arc::clone(project));
    let from = match model.source(asked.from_task) {
        Ok(from) => from,
        Err(why) => return answer(actor, asker, HandedOut { result: Err(why) }),
    };
    let me = actor.handle().clone();
    let stops = model.stops;
    actor.model.adding += 1;
    actor.handle().tracker().spawn(async move {
        let words = asked.words.clone();
        let result = async {
            let doer = match doer {
                Some(doer) => doer,
                None => who_does(&how, &project.project, &asked).await?,
            };
            hand_out(&how, &files, &project, (asked, by), doer, from.as_ref()).await
        };
        let added = Added {
            result: result.await,
            words,
            stops,
            asker,
        };
        tell::while_running(&me, added).await;
    });
}

/// Writes something else into a task's file.
fn change_task(actor: &Work, number: u32, to: Changed, asker: OutboundEnvelope) {
    let Some(files) = actor.model.files.clone() else {
        return;
    };
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let result = change(&files, number, to).await;
        let changed = Settled {
            number,
            result,
            asker,
        };
        tell::while_running(&me, changed).await;
    });
}

/// Tells the accountant what the project and each open task may use, and what
/// was used elsewhere, where that is different now.
fn tell_the_books(actor: &mut Work) {
    let model = &mut actor.model;
    let Some((accountant, id)) = model.spend.books.clone() else {
        return;
    };
    let mut changes = Vec::new();
    let mut nth = model.spend.nth;
    let mut change = |id, may_use, before| {
        nth += 1;
        changes.push(ChangeAllowance {
            id,
            nth,
            may_use,
            before,
        });
    };
    let budget = model.project.as_ref().map(|project| project.project.budget);
    let now = (budget.unwrap_or_default(), model.spent_before());
    if model.spend.told.as_ref() != Some(&now) {
        change(id, now.0, Some(now.1.clone()));
        model.spend.told = Some(now);
    }
    let project = model.project.clone();
    for entry in model.tasks.all_mut() {
        let may_use = project.as_ref().map_or_else(Allowance::default, |project| {
            may_use(&entry.task, &project.project)
        });
        let uses = entry.uses.as_mut();
        if let Some(uses) = uses.filter(|uses| uses.told != Some(may_use)) {
            change(uses.id.clone(), may_use, None);
            uses.told = Some(may_use);
        }
    }
    model.spend.nth = nth;
    if changes.is_empty() {
        return;
    }
    actor.handle().tracker().spawn(async move {
        for change in changes {
            tell::while_running(&accountant, change).await;
        }
    });
}

/// What keeps the person from doing something with a task here.
fn why_not(entry: &Entry) -> Option<TaskError> {
    if entry.task.stage.is_over() {
        return Some(TaskError::IsOver);
    }
    (entry.now == TaskNow::Stopping).then_some(TaskError::Stopping)
}

pub(super) fn no_answer(error: &AskError) -> TaskError {
    TaskError::NotStarted {
        why: format!("no answer: {error}"),
    }
}

fn own_worktree(actor: &Work, number: u32) -> Result<(ActorHandle, WorktreeId), TaskError> {
    let entry = actor.model.tasks.get(&number);
    let task = &entry.ok_or(TaskError::NoSuchTask)?.task;
    if task.stage.is_over() {
        return Err(TaskError::IsOver);
    }
    let worktree = task.worktree.clone().ok_or(TaskError::NoWorktree)?;
    let worktrees = actor.model.worktrees.get(&task.folder).cloned();
    Ok((worktrees.ok_or(TaskError::NoWorktree)?, worktree))
}

fn hear(actor: &Work, askers: Vec<Asker>, result: &Result<TaskRuns, TaskError>) {
    for asker in askers {
        let asker = match asker {
            // It is open, and only now that can begin.
            Asker::Fits(fits) if result.is_ok() => {
                fits::begins(actor, fits);
                continue;
            }
            asker => asker,
        };
        let result = result.clone();
        let hears = async move { asker.hears(result).await };
        actor.handle().tracker().spawn(hears);
    }
}

fn let_go_of(actor: &Work, child: Option<(usize, SupervisedChild)>) {
    let Some((_, child)) = child else { return };
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        if let Err(error) = me.unsupervise(child.ern()).await {
            tracing::debug!(%error, "a task's actor was gone already");
        }
    });
}

/// Begins what can begin, and shows how everything stands.
fn go_on(actor: &mut Work) {
    tell_the_books(actor);
    again::by_themselves(actor);
    let is_leaving = !actor.model.leaving.is_empty();
    let waiting = actor.model.tasks.all().filter(|_| !is_leaving);
    let waiting = waiting.filter(|entry| entry.is_queued && entry.child.is_none());
    let waiting: Vec<u32> = waiting.map(|entry| entry.task.number).collect();
    for number in waiting {
        let waits_for = actor.model.waits_for(number);
        if let Some(entry) = actor.model.tasks.any_mut(&number) {
            if let Some(waits_for) = waits_for {
                entry.now = TaskNow::Queued(waits_for);
                continue;
            }
            entry.is_queued = false;
        }
        begin(actor, number);
    }
    // What the coordinator says to tasks that have begun.
    let told = actor.model.tasks.values().filter(|_| !is_leaving);
    let told = told.filter(|entry| entry.to_tell.is_some() && !entry.now.is_at_work());
    let told = told
        .filter(|entry| entry.child.is_none() || entry.now == TaskNow::Open && !entry.rest.lets_go);
    let told: Vec<u32> = told.map(|entry| entry.task.number).collect();
    for number in told {
        match actor.model.waits_for(number) {
            None => gate::tells(actor, number),
            Some(waits_for) => {
                if let Some(entry) = actor.model.tasks.get_mut(&number) {
                    if entry.child.is_none() {
                        entry.now = TaskNow::Queued(waits_for);
                    }
                }
            }
        }
    }
    gate::have_stopped(actor);
    lead::hears(actor);
    rests::notes(actor);
    actor.model.publish();
}

/// Has a task open, and tells it `words`.
fn open(actor: &mut Work, number: u32, agreed: bool, words: Option<String>, asker: Asker) {
    let hears = |actor: &Work, asker, why| hear(actor, vec![asker], &Err(why));
    let is_leaving = !actor.model.leaving.is_empty();
    let Some(entry) = actor.model.tasks.get_mut(&number) else {
        return hears(actor, asker, TaskError::NoSuchTask);
    };
    let why = why_not(entry).or(is_leaving.then_some(TaskError::Stopping));
    if let Some(why) = why {
        return hears(actor, asker, why);
    }
    let later = rests::Later::Opens {
        agreed,
        words,
        asker,
    };
    let Some(rests::Later::Opens { words, asker, .. }) = entry.keeps_for_later(later) else {
        return;
    };
    entry.rest.is_shown |= matches!(asker, Asker::Opens(_));
    if let Some(runs) = entry.runs.clone() {
        let child = entry.child.as_ref().and_then(|(_, child)| child.current());
        actor.handle().tracker().spawn(async move {
            let told = match (words, child) {
                (None, _) => Ok(()),
                (Some(_), None) => Err(TaskError::Stopping),
                (Some(words), Some(child)) => match child.ask(Say { words }).await {
                    Ok(SaidToTask { result }) => result,
                    Err(error) => Err(TaskError::NotSaid {
                        why: error.to_string(),
                    }),
                },
            };
            asker.hears(told.map(|()| runs)).await;
        });
        return;
    }
    if entry.child.is_some() || entry.is_queued || entry.task.conversation.is_none() {
        // What was handed out comes first, and is still on its way.
        let waits_only = words.is_none() && (entry.child.is_some() || entry.is_queued);
        if waits_only {
            entry.opening.push(asker);
            return;
        }
        let why = TaskError::NotSaid {
            why: "the task has not begun".to_string(),
        };
        return hears(actor, asker, why);
    }
    entry.words = words;
    entry.trouble = None;
    entry.agreed = agreed;
    entry.opening.push(asker);
    begin(actor, number);
    actor.model.publish();
}

/// Starts a run of a task.
fn begin(actor: &mut Work, number: u32) {
    let work = actor.handle().clone();
    let model = &mut actor.model;
    let Some(entry) = model.tasks.any(&number) else {
        return;
    };
    let folder = entry.task.folder.clone();
    let in_folder = entry.task.may_work_in_the_folder() && model.writes_in(&folder);
    let Some(worktrees) = model.worktrees.get(&folder).cloned() else {
        // It goes on when they are there.
        let how = model.how.clone();
        if let Some(entry) = model.tasks.any_mut(&number) {
            entry.is_queued = true;
            entry.now = TaskNow::Starting;
        }
        if let Some(how) = how.filter(|_| model.coming.insert(folder.clone())) {
            has_worktrees(actor, &how, folder);
        }
        return;
    };
    let (Some(how), Some(files), Some(project), Some(visit)) = (
        model.how.clone(),
        model.files.clone(),
        model.project.clone(),
        model.visit.clone(),
    ) else {
        return;
    };
    model.runs += 1;
    let run = model.runs;
    let Some(entry) = model.tasks.any_mut(&number) else {
        return;
    };
    entry.now = TaskNow::Starting;
    entry.is_checked_by(&project, &how.home);
    let setup = Setup {
        how,
        work,
        files,
        worktrees,
        project: Arc::new(project.project.clone()),
        number,
        run,
        agent: entry.agent.clone(),
        coordinates: entry.coordinates.clone(),
        words: entry.words.clone(),
        goes_on: entry.goes_on,
        is_first: entry.task.conversation.is_none(),
        agreed: entry.agreed,
        in_folder,
        runs: runtime::sync::watch::Sender::new(None),
        project_may: model.spend.books.as_ref().map(|(_, id)| id.clone()),
        counted: runtime::sync::watch::Sender::new(None),
        check_by: entry.check_by.subscribe(),
        fitted: watch::Sender::new(None),
        visit,
        allowed: entry.allowed.clone(),
    };
    let config = ActorConfig::for_supervised_child(
        format!("task-{number}-{run}"),
        actor.handle().clone(),
        Some(actor.broker().clone()),
    );
    let setup = Arc::new(setup);
    let child = config.map_err(|error| error.to_string());
    let child = child.and_then(|config| {
        let child = actor.supervise_deferred::<TaskWork, _>(config, move |task| {
            TaskWork::configure(task, &setup);
        });
        child.map_err(|error| error.to_string())
    });
    let Some(entry) = actor.model.tasks.any_mut(&number) else {
        return;
    };
    match child {
        Ok(child) => entry.child = Some((run, child)),
        Err(why) => {
            let why = TaskError::NotStarted { why };
            entry.now = TaskNow::AtRest;
            entry.words = None;
            entry.agreed = false;
            if entry.goes_on.take().is_some() {
                entry.trouble = Some(why.clone());
            }
            let askers = std::mem::take(&mut entry.opening);
            hear(actor, askers, &Err(why));
        }
    }
}

/// Starts who makes the worktrees of `folder`.
fn has_worktrees(actor: &Work, how: &WorkConfig, folder: PathBuf) {
    let mut runtime = how.ai.runtime().clone();
    let config = how.worktrees_of(&folder);
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let worktrees = Worktrees::spawn(&mut runtime, config).await;
        tell::while_running(&me, HasWorktrees { folder, worktrees }).await;
    });
}

/// Has a run let go of its task, which is at `stage` if it was at work.
fn stop(actor: &mut Work, number: u32, stage: TaskStage) {
    let Some(entry) = actor.model.tasks.any_mut(&number) else {
        return;
    };
    entry.now = TaskNow::Stopping;
    let Some((run, child)) = &entry.child else {
        return;
    };
    let (run, mut child) = (*run, child.clone());
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        if let Ok(child) = child.wait_running().await {
            tell::while_running(&child, End { stage }).await;
            return;
        }
        // It failed too often to be started again.
        let ended = TaskEnded {
            number,
            run,
            task: None,
            allowed: None,
        };
        tell::while_running(&me, ended).await;
    });
}

/// Stops a task if it is open, and then does what the person decided.
fn end(
    actor: &mut Work,
    number: u32,
    stage: TaskStage,
    how: Option<Settle>,
    asker: OutboundEnvelope,
) {
    let Some(entry) = actor.model.tasks.get_mut(&number) else {
        return said(actor, asker, Err(TaskError::NoSuchTask));
    };
    if entry.only_lets_go() {
        // A front end closes one that rests, and the person can decide about
        // it in that moment.
        return entry.after.push((how, asker));
    }
    if let Some(why) = why_not(entry) {
        return said(actor, asker, Err(why));
    }
    if entry.rest.lets_go {
        // It does already, by itself.
        entry.now = TaskNow::Stopping;
        entry.after.push((how, asker));
        return actor.model.publish();
    }
    if how.is_none() && entry.now == TaskNow::Elsewhere {
        return said(actor, asker, Err(TaskError::OpenElsewhere));
    }
    if entry.to_tell.take().is_some() && entry.child.is_none() {
        entry.now = TaskNow::AtRest;
    }
    if entry.is_queued {
        let askers = entry.leaves_queue();
        hear(actor, askers, &Err(TaskError::Stopping));
    }
    let Some(entry) = actor.model.tasks.get_mut(&number) else {
        return;
    };
    entry.after.push((how, asker));
    if entry.child.is_some() {
        stop(actor, number, stage);
        actor.model.publish();
    } else {
        ended(actor, number);
    }
}

/// Goes on with what waited for a task to let go.
fn ended(actor: &mut Work, number: u32) {
    let entry = actor.model.tasks.get_mut(&number);
    let left = entry.map(|entry| (std::mem::take(&mut entry.after), rests::is_over(entry)));
    let (after, later) = left.unwrap_or_default();
    for (how, asker) in after {
        match how {
            None => {
                let entry = actor.model.tasks.get(&number);
                let task = entry.map(|entry| entry.task.clone());
                said(actor, asker, task.ok_or(TaskError::NoSuchTask));
            }
            Some(how) => settle(actor, number, how, asker),
        }
    }
    rests::goes_on(actor, number, later);
    if number == COORDINATOR {
        lead::is_closed(actor);
    }
    go_on(actor);
    has_left(actor);
}

/// Answers who leaves, once nothing is open any more.
fn has_left(actor: &mut Work) {
    // One that is being merged has no run.
    let is_busy = |entry: &Entry| entry.child.is_some() || entry.now == TaskNow::Stopping;
    if actor.model.adding > 0 || actor.model.tasks.all().any(is_busy) {
        return;
    }
    for asker in std::mem::take(&mut actor.model.leaving) {
        answer(actor, asker, ProjectLeft);
    }
}

fn settle(actor: &mut Work, number: u32, how: Settle, asker: OutboundEnvelope) {
    let model = &mut actor.model;
    let (Some(config), Some(files)) = (model.how.clone(), model.files.clone()) else {
        return;
    };
    let Some(entry) = model.tasks.get_mut(&number) else {
        return;
    };
    entry.now = TaskNow::Stopping;
    let task = entry.task.clone();
    let worktrees = model.worktrees.get(&task.folder).cloned();
    let numbers = model.numbers();
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let result = config.settle(&files, worktrees, &task, how).await;
        let result = result.map_err(|why| numbers.in_error(why));
        if let Err(TaskError::NotMerged(_)) = &result {
            // Its file says now that they tried.
            if let Ok(now) = change(&files, number, Changed::Nothing).await {
                tell::while_running(&me, IsNow(now)).await;
            }
        }
        let settled = Settled {
            number,
            result,
            asker,
        };
        tell::while_running(&me, settled).await;
    });
}

/// Reads which tasks there are, and puts in order what a program left that
/// ended while it worked on them.
fn look(actor: &Work, asker: Option<OutboundEnvelope>) {
    let model = &actor.model;
    let (Some(how), Some(files)) = (model.how.clone(), model.files.clone()) else {
        return;
    };
    let known = model.worktrees.clone();
    let project = model.project.clone();
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let project = project.as_ref().map(|project| &project.project);
        let result = how.look(&files, known, project, &me).await;
        tell::while_running(&me, Looked { result, asker }).await;
    });
}

/// Takes over what a look found about the tasks that are not open here.
fn take_in(model: &mut ProjectWork, found: &Found) {
    for task in &found.list.tasks {
        let entry = model.tasks.entry(task.number);
        let entry = entry.or_insert_with(|| Entry::new(task.clone()));
        entry.chat_is_gone = found.without_chat.contains(&task.number);
        // It changed since this was read.
        if entry.task.revision > task.revision {
            continue;
        }
        entry.task = task.clone();
        if entry.child.is_none() && !entry.is_queued && entry.now != TaskNow::Stopping {
            entry.now = match found.elsewhere.contains(&task.number) {
                true => TaskNow::Elsewhere,
                false => TaskNow::AtRest,
            };
        }
    }
    if let Some(task) = &found.list.coordinator {
        let entry = model
            .tasks
            .coordinator
            .get_or_insert_with(|| Entry::new(task.clone()));
        if entry.child.is_none() && entry.task.revision <= task.revision {
            entry.task = task.clone();
            entry.now = match found.elsewhere.contains(&COORDINATOR) {
                true => TaskNow::Elsewhere,
                false => TaskNow::AtRest,
            };
        }
    }
    model.unreadable = found.list.unreadable.clone().into();
    model.stand(&found.folders);
}

#[cfg(test)]
mod tests {
    use super::super::files::tests::a_task;
    use super::*;
    use crate::agreements::FileShown;
    use crate::messages::Usage;
    use crate::projects::ProjectFile;
    use crate::types::ConversationId;

    fn spent(input_tokens: u64) -> SpendCarried {
        let usage = Usage {
            input_tokens,
            ..Usage::default()
        };
        let mut spent = SpendCarried::new();
        spent.providers.insert("local".to_string(), usage);
        spent
    }

    #[test]
    fn what_a_run_wrote_down_is_not_counted_twice() {
        let mut work = ProjectWork::default();
        let mut task = a_task("One");
        task.number = 1;
        task.spent = spent(100);
        let mut entry = Entry::new(task);
        entry.uses = Some(Uses {
            id: AllowanceId::new(),
            used: Used::default(),
            before: spent(100),
            kept: SpendCarried::new(),
            told: None,
        });
        work.tasks.insert(1, entry);
        assert_eq!(work.spent_before(), spent(100));

        // Its file is read again before the run has said what it wrote.
        work.spend.elsewhere.insert(1, (1, spent(160)));
        assert_eq!(work.spent_before(), spent(100));

        let entry = work.tasks.get_mut(&1).expect("it is there");
        entry.uses.as_mut().expect("it runs").kept.add(&spent(60));
        work.spend.run_is_over(entry);
        assert_eq!(work.spent_before(), spent(100));

        // Another program goes on with it.
        work.spend.elsewhere.insert(1, (2, spent(200)));
        assert_eq!(work.spent_before(), spent(140));
    }
    #[test]
    fn only_a_task_that_has_not_begun_waits_for_the_budget() {
        let mut project = ProjectFile::new("Shop");
        project.budget.tokens = Some(1_000);
        let used = Used {
            tokens: 1_200,
            ..Used::default()
        };
        let mut work = ProjectWork {
            project: Some(Arc::new(FoundProject {
                key: "shop".to_string(),
                project,
                shown: FileShown {
                    path: "shop.md".into(),
                    leads_to: None,
                    content_hash: String::new(),
                },
                text: "".into(),
            })),
            ..ProjectWork::default()
        };
        work.spend.used = Some(watch::channel(used).1);
        let mut task = a_task("One");
        task.number = 1;
        work.tasks.insert(1, Entry::new(task));
        assert_eq!(work.waits_for(1), Some(QueuedFor::Budget));

        // The person can always read its chat. A request is refused anyway.
        let entry = work.tasks.get_mut(&1).expect("it is there");
        entry.task.conversation = Some(ConversationId::new());
        assert_eq!(work.waits_for(1), None);
    }
}
