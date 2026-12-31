//! The actor that has the tasks of one project.
//!
//! It keeps the list and says which task may begin. Everything that takes
//! time is done beside its mailbox and comes back as a message: each open
//! task has a [`TaskWork`] of its own under this one, git steps are the
//! [`Worktrees`]'s, and files the [`TaskFiles`]'s.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use acton_reactive::prelude::*;
use tokio::sync::watch;

use super::files::{Changed, TaskFiles, TaskList, UnreadableTask};
use super::runs::{
    works_in_folder, End, SaidToTask, Say, Setup, TaskBegan, TaskEnded, TaskIs, TaskWork, GIT_LIMIT,
};
use super::steps::{change, hand_out};
use super::task::{title_of, Task, TaskStage};
use super::{
    FollowUp, FollowedUp, HandOut, HandedOut, LeaveProject, LookAtTask, LookAtTasks, OpenTask,
    ProjectLeft, ReadTaskDiff, RenameTask, SettleTask, StartTask, StopTask, TaskChangeLooked,
    TaskDiffRead, TaskOpened, TaskSaid, TasksLooked, WatchTasks, WatchingTasks,
};
use super::{ProjectView, QueuedFor, Settle, TaskError, TaskNow, TaskRuns, TaskView, WorkConfig};
use crate::agents::ChosenAgent;
use crate::projects::{FoundProject, ProjectsChanged};
use crate::providers::ProviderLocation;
use crate::tell;
use crate::types::WorktreeId;
use crate::worktrees::{LookAtChange, NotMade, ReadDiff, Worktrees};

/// How many tasks are at work at once where the project doesn't say.
const AT_ONCE: usize = 3;

/// To itself: a task was handed out, or not.
#[acton_message]
struct Added {
    result: Result<(Task, Option<ChosenAgent>), TaskError>,
    words: String,
    asker: OutboundEnvelope,
}

/// To itself: what a look found.
#[acton_message]
struct Looked {
    result: Result<Found, TaskError>,
    asker: OutboundEnvelope,
}

#[derive(Clone, Debug)]
pub(super) struct Found {
    pub(super) list: Arc<TaskList>,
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
///         writes: true,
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
    tasks: BTreeMap<u32, Entry>,
    unreadable: Arc<[UnreadableTask]>,
    /// Who makes the worktrees, for each folder.
    worktrees: HashMap<PathBuf, ActorHandle>,
    /// The folders that will have somebody for that in a moment.
    coming: HashSet<PathBuf>,
    /// The folders where none can be made.
    without: HashMap<PathBuf, NotMade>,
    /// How many runs of tasks there were.
    runs: usize,
    /// How many tasks are being handed out.
    adding: usize,
    /// Who waits for everything to be closed. Until then nothing begins.
    leaving: Vec<OutboundEnvelope>,
    view: watch::Sender<ProjectView>,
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
    /// What it is told as soon as it is open.
    words: Option<String>,
    /// Whether nothing but a place is missing for it to begin.
    is_queued: bool,
    /// Whether the person agreed to where the chat goes. It holds until the
    /// task is open, or can't be opened.
    agreed: bool,
    /// Who hears when it is open.
    opening: Vec<Asker>,
    /// What is to be done once it has let go.
    after: Vec<(Option<Settle>, OutboundEnvelope)>,
}

#[derive(Clone, Debug)]
enum Asker {
    Opens(OutboundEnvelope),
    Follows(OutboundEnvelope),
}

impl Asker {
    async fn hears(self, result: Result<TaskRuns, TaskError>) {
        match self {
            Self::Opens(asker) => tell::the_asker(&asker, TaskOpened { result }).await,
            Self::Follows(asker) => {
                let result = result.map(drop);
                tell::the_asker(&asker, FollowedUp { result }).await;
            }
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
            words: None,
            is_queued: false,
            agreed: false,
            opening: Vec::new(),
            after: Vec::new(),
        }
    }

    /// Has it wait for nothing any more, and says who waited for it.
    fn leaves_queue(&mut self) -> Vec<Asker> {
        self.is_queued = false;
        self.agreed = false;
        self.now = TaskNow::AtRest;
        std::mem::take(&mut self.opening)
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
        work.model.project = Some(Arc::new(project.clone()));
        from_the_person(&mut work);
        from_the_tasks(&mut work);
        from_itself(&mut work);
        work.after_start(|actor| {
            let me = actor.handle().clone();
            Reply::pending(async move { me.subscribe::<ProjectsChanged>().await })
        });
        let work: ActorHandle = work.start().await.into();
        if let Err(error) = work.ask(LookAtTasks).await {
            tracing::warn!(%error, "a project's tasks are not known yet");
        }
        work
    }

    fn folder(&self) -> Option<PathBuf> {
        let (how, project) = (self.how.as_ref()?, self.project.as_ref()?);
        project.project.folders_at(&how.home).into_iter().next()
    }

    fn view(&self) -> ProjectView {
        let tasks = self.tasks.values().map(|entry| TaskView {
            task: Arc::new(entry.task.clone()),
            now: entry.now.clone(),
            runs: entry.runs.clone(),
            chat_is_gone: entry.chat_is_gone,
        });
        ProjectView {
            project: self.project.clone(),
            tasks: tasks.collect(),
            unreadable: Arc::clone(&self.unreadable),
            no_worktrees: self
                .folder()
                .and_then(|folder| self.without.get(&folder).cloned()),
        }
    }

    fn publish(&self) {
        self.view.send_replace(self.view());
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
        let at_work = || {
            let at_work = self.tasks.values();
            at_work.filter(|other| other.now.is_at_work() && other.task.number != number)
        };
        let most = self.project.as_ref()?.project.tasks_at_once;
        if at_work().count() >= most.map_or(AT_ONCE, usize::from) {
            return Some(QueuedFor::Place);
        }
        let task = &entry.task;
        if task.writes && task.worktree.is_none() && self.writes_in(&task.folder) {
            let mut writers = at_work().filter(|other| {
                let other = &other.task;
                other.writes && other.worktree.is_none() && other.folder == task.folder
            });
            if let Some(other) = writers.next() {
                return Some(QueuedFor::Files(other.task.number));
            }
        }
        let is_here = |provider: &str| {
            let info = self.how.as_ref()?.ai.provider_info(provider)?;
            Some(info.location == ProviderLocation::ThisMachine)
        };
        let shares_a_model = most.is_none()
            && is_here(&task.provider) == Some(true)
            && at_work().any(|other| other.task.provider == task.provider);
        shares_a_model.then_some(QueuedFor::Model)
    }
}

fn from_the_person(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.mutate_on_sync::<LookAtTasks>(|actor, ctx| look(actor, ctx.reply_envelope()));
    work.act_on::<WatchTasks>(|actor, ctx| {
        let view = actor.model.view.subscribe();
        let asker = ctx.reply_envelope();
        Reply::pending(async move { tell::the_asker(&asker, WatchingTasks { view }).await })
    });
    work.mutate_on_sync::<HandOut>(|actor, ctx| {
        let (asked, asker) = (ctx.message().clone(), ctx.reply_envelope());
        let folder = actor.model.folder();
        let model = &actor.model;
        let (Some(how), Some(files), Some(project)) = (&model.how, &model.files, &model.project)
        else {
            return;
        };
        let (how, files, project) = (Arc::clone(how), files.clone(), Arc::clone(project));
        let me = actor.handle().clone();
        actor.model.adding += 1;
        actor.handle().tracker().spawn(async move {
            let words = asked.words.clone();
            let result = hand_out(&how, &files, &project, folder, asked).await;
            let added = Added {
                result,
                words,
                asker,
            };
            tell::while_running(&me, added).await;
        });
    });
    work.mutate_on_sync::<StartTask>(|actor, ctx| {
        let (number, asker) = (ctx.message().number, ctx.reply_envelope());
        let is_leaving = !actor.model.leaving.is_empty();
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
        end(actor, number, TaskStage::Stopped, None, asker);
    });
    work.mutate_on_sync::<SettleTask>(|actor, ctx| {
        let SettleTask { number, how } = ctx.message().clone();
        let asker = ctx.reply_envelope();
        end(actor, number, TaskStage::Stopped, Some(how), asker);
    });
    work.mutate_on_sync::<RenameTask>(|actor, ctx| {
        let RenameTask { number, title } = ctx.message().clone();
        let asker = ctx.reply_envelope();
        let Some(files) = actor.model.files.clone() else {
            return;
        };
        let me = actor.handle().clone();
        actor.handle().tracker().spawn(async move {
            let result = change(&files, number, Changed::Title(title_of(&title))).await;
            let renamed = Settled {
                number,
                result,
                asker,
            };
            tell::while_running(&me, renamed).await;
        });
    });
    work.mutate_on_sync::<LookAtTask>(|actor, ctx| {
        let (number, asker) = (ctx.message().number, ctx.reply_envelope());
        match own_worktree(actor, number) {
            Err(why) => answer(actor, asker, TaskChangeLooked { result: Err(why) }),
            Ok((worktrees, worktree)) => {
                actor.handle().tracker().spawn(async move {
                    let look = LookAtChange { worktree };
                    let result = match worktrees.ask_with_timeout(look, GIT_LIMIT).await {
                        Ok(looked) => looked.result.map_err(TaskError::Worktree),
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
        let (mut open, mut askers) = (Vec::new(), Vec::new());
        for entry in actor.model.tasks.values_mut() {
            if entry.child.is_some() {
                open.push(entry.task.number);
            } else if entry.is_queued {
                askers.append(&mut entry.leaves_queue());
            }
        }
        hear(actor, askers, &Err(TaskError::Stopping));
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
        let Some(entry) = actor.model.tasks.get_mut(&number) else {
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
                if entry.now != TaskNow::Stopping {
                    entry.now = match entry.words.take() {
                        Some(_) => TaskNow::Working,
                        None => TaskNow::Open,
                    };
                }
                let askers = std::mem::take(&mut entry.opening);
                hear(actor, askers, &result);
                go_on(actor);
                return;
            }
            Err(why) => why.clone(),
        };
        let child = entry.child.take();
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
        let Some(entry) = actor.model.tasks.get_mut(&number) else {
            return;
        };
        if !entry.is_run(run) {
            return;
        }
        if let Some(task) = task {
            entry.task = task;
        }
        if entry.now != TaskNow::Stopping {
            entry.now = now;
        }
        go_on(actor);
    });
    work.mutate_on_sync::<TaskEnded>(|actor, ctx| {
        let TaskEnded { number, run, task } = ctx.message().clone();
        let Some(entry) = actor.model.tasks.get_mut(&number) else {
            return;
        };
        if !entry.is_run(run) {
            return;
        }
        if let Some(task) = task {
            entry.task = task;
        }
        entry.runs = None;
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
            asker,
        } = ctx.message().clone();
        actor.model.adding = actor.model.adding.saturating_sub(1);
        let result = result.map(|(task, agent)| {
            let mut entry = Entry::new(task.clone());
            entry.agent = agent;
            entry.words = Some(words);
            entry.is_queued = actor.model.leaving.is_empty();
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
        answer(actor, asker, TasksLooked { result });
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
    work.mutate_on_sync::<HasWorktrees>(|actor, ctx| {
        let HasWorktrees { folder, worktrees } = ctx.message().clone();
        actor.model.coming.remove(&folder);
        actor.model.worktrees.entry(folder).or_insert(worktrees);
        go_on(actor);
    });
    work.mutate_on_sync::<ProjectsChanged>(|actor, ctx| {
        let key = actor.model.project.as_ref().map(|project| &project.key);
        let now = key.and_then(|key| ctx.message().now.get(key));
        // One whose file is gone goes on as it was until the person leaves.
        if let Some(now) = now.cloned() {
            actor.model.project = Some(Arc::new(now));
            go_on(actor);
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
    let is_leaving = !actor.model.leaving.is_empty();
    let waiting = actor.model.tasks.values().filter(|_| !is_leaving);
    let waiting = waiting.filter(|entry| entry.is_queued && entry.child.is_none());
    let waiting: Vec<u32> = waiting.map(|entry| entry.task.number).collect();
    for number in waiting {
        let waits_for = actor.model.waits_for(number);
        if let Some(entry) = actor.model.tasks.get_mut(&number) {
            if let Some(waits_for) = waits_for {
                entry.now = TaskNow::Queued(waits_for);
                continue;
            }
            entry.is_queued = false;
        }
        begin(actor, number);
    }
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
    entry.agreed = agreed;
    entry.opening.push(asker);
    begin(actor, number);
    actor.model.publish();
}

/// Starts a run of a task.
fn begin(actor: &mut Work, number: u32) {
    let work = actor.handle().clone();
    let model = &mut actor.model;
    let Some(entry) = model.tasks.get(&number) else {
        return;
    };
    let folder = entry.task.folder.clone();
    let in_folder = entry.task.worktree.is_none() && model.writes_in(&folder);
    let Some(worktrees) = model.worktrees.get(&folder).cloned() else {
        // It goes on when they are there.
        let how = model.how.clone();
        if let Some(entry) = model.tasks.get_mut(&number) {
            entry.is_queued = true;
            entry.now = TaskNow::Starting;
        }
        if let Some(how) = how.filter(|_| model.coming.insert(folder.clone())) {
            has_worktrees(actor, &how, folder);
        }
        return;
    };
    let (Some(how), Some(files), Some(project)) = (
        model.how.clone(),
        model.files.clone(),
        model.project.clone(),
    ) else {
        return;
    };
    model.runs += 1;
    let run = model.runs;
    let Some(entry) = model.tasks.get_mut(&number) else {
        return;
    };
    entry.now = TaskNow::Starting;
    let setup = Setup {
        how,
        work,
        files,
        worktrees,
        project: Arc::new(project.project.clone()),
        number,
        run,
        agent: entry.agent.clone(),
        words: entry.words.clone(),
        is_first: entry.task.conversation.is_none(),
        agreed: entry.agreed,
        in_folder,
        runs: runtime::sync::watch::Sender::new(None),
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
    let Some(entry) = actor.model.tasks.get_mut(&number) else {
        return;
    };
    match child {
        Ok(child) => entry.child = Some((run, child)),
        Err(why) => {
            entry.now = TaskNow::AtRest;
            entry.words = None;
            entry.agreed = false;
            let askers = std::mem::take(&mut entry.opening);
            hear(actor, askers, &Err(TaskError::NotStarted { why }));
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
    let Some(entry) = actor.model.tasks.get_mut(&number) else {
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
    if let Some(why) = why_not(entry) {
        return said(actor, asker, Err(why));
    }
    if how.is_none() && entry.now == TaskNow::Elsewhere {
        return said(actor, asker, Err(TaskError::OpenElsewhere));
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
    let after = actor.model.tasks.get_mut(&number);
    let after = after.map(|entry| std::mem::take(&mut entry.after));
    for (how, asker) in after.unwrap_or_default() {
        match how {
            None => {
                let entry = actor.model.tasks.get(&number);
                let task = entry.map(|entry| entry.task.clone());
                said(actor, asker, task.ok_or(TaskError::NoSuchTask));
            }
            Some(how) => settle(actor, number, how, asker),
        }
    }
    go_on(actor);
    has_left(actor);
}

/// Answers who leaves, once nothing is open any more.
fn has_left(actor: &mut Work) {
    // One that is being merged has no run.
    let is_busy = |entry: &Entry| entry.child.is_some() || entry.now == TaskNow::Stopping;
    if actor.model.adding > 0 || actor.model.tasks.values().any(is_busy) {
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
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let result = config.settle(&files, worktrees, &task, how).await;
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
fn look(actor: &mut Work, asker: OutboundEnvelope) {
    let model = &actor.model;
    let (Some(how), Some(files)) = (model.how.clone(), model.files.clone()) else {
        return;
    };
    let known = model.worktrees.clone();
    let folder = model.folder();
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let result = how.look(&files, known, folder, &me).await;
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
    model.unreadable = found.list.unreadable.clone().into();
}
