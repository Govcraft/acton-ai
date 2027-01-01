//! What takes time and is done beside the project's actor: handing a task
//! out, looking at what there is, and carrying out what the person decided.
//!
//! Whoever changes how far a task is has claimed the name of its chat. So
//! two programs never do that at the same time, and a claim that is held
//! says that somebody works on it.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use acton_reactive::prelude::*;

use super::actor::{no_answer, Found, HasWorktrees};
use super::checker::{forget_copies, VERDICT_TOOL};
use super::coordinator::OWN;
use super::earlier::READ_EARLIER_CHANGE_TOOL;
use super::files::{AddTask, ChangeTask, Changed, KeepCoordinator, ReadTasks, TaskKept};
use super::from_task::Source;
use super::runs::{release, GIT_LIMIT};
use super::task::{title_of, EndedBy, Task, TaskStage, COORDINATOR};
use super::{HandOut, HandedOutBy, Settle, TaskError, WorkConfig};
use crate::accounting::{Allowance, SpendCarried};
use crate::agents::{AgentsLooked, ChosenAgent, LookAtAgents};
use crate::memory::{ClaimSession, ListChats, OpenIn, SessionClaim};
use crate::projects::folders::{look_at, meant, Standing};
use crate::projects::{FoundProject, ProjectFile};
use crate::providers::ProviderLocation;
use crate::tell;
use crate::types::{ChangeId, ProjectTaskId, WorktreeId};
use crate::worktrees::{
    KeepAsBranch, LookAtChange, MergeChange, NotKept, NotMerged, RestWorktree, ThrowAway,
    WorktreeError, Worktrees,
};

pub(super) async fn change(
    files: &ActorHandle,
    number: u32,
    change: Changed,
) -> Result<Task, TaskError> {
    let kept: Result<TaskKept, _> = files.ask(ChangeTask { number, change }).await;
    let kept = kept.map_err(|error| TaskError::NotKept {
        why: error.to_string(),
    })?;
    kept.result
}

/// Who does a task, and where its model answers.
#[derive(Clone, Debug)]
pub(super) struct Doer {
    pub(super) agent: Option<ChosenAgent>,
    pub(super) provider: String,
}

/// The project's coordinator, and who it is to be from now on.
#[derive(Clone, Debug)]
pub(super) struct Coordinates {
    pub(super) task: Task,
    pub(super) doer: Doer,
}

/// Finds who does what was `asked`, when they may.
pub(super) async fn who_does(
    how: &WorkConfig,
    project: &ProjectFile,
    asked: &HandOut,
) -> Result<Doer, TaskError> {
    let is_on_the_team = |name: &str| project.has_on_its_team(name);
    let mut doer = who_answers(how, project, asked, is_on_the_team).await?;
    let agent = doer.agent.as_mut();
    let tools = agent.and_then(|agent| agent.agent.tools.as_mut());
    if let Some(tools) = tools.filter(|_| asked.from_task.is_some()) {
        // Without it the agent couldn't tell what it is to check.
        tools.push(READ_EARLIER_CHANGE_TOOL.to_string());
    }
    Ok(doer)
}

/// Finds who the project's coordinator is. The person names it by itself, so
/// it needn't be on the team, which is whom it hands tasks to.
pub(super) async fn who_coordinates(
    how: &WorkConfig,
    project: &ProjectFile,
) -> Result<Doer, TaskError> {
    let asked = HandOut {
        agent: project.coordinator.clone(),
        words: String::new(),
        title: None,
        writes: false,
        folder: None,
        from_task: None,
        budget: Some(Allowance::default()),
    };
    let mut doer = who_answers(how, project, &asked, |_| true).await?;
    if let Some(tools) = doer
        .agent
        .as_mut()
        .and_then(|agent| agent.agent.tools.as_mut())
    {
        // Its file says what it works with. This is another kind of work.
        let own = OWN.iter().map(|tool| (*tool).to_string());
        tools.extend(own);
    }
    Ok(doer)
}

/// Finds the agent that says whether the work of others is right. The person
/// names it for that, so it needn't be on the team either.
pub(super) async fn who_checks(
    how: &WorkConfig,
    project: &ProjectFile,
    checker: &str,
) -> Result<Doer, TaskError> {
    let asked = HandOut {
        agent: Some(checker.to_string()),
        words: String::new(),
        title: None,
        writes: false,
        folder: None,
        from_task: None,
        budget: None,
    };
    let mut doer = who_answers(how, project, &asked, |_| true).await?;
    let agent = doer.agent.as_mut();
    if let Some(tools) = agent.and_then(|agent| agent.agent.tools.as_mut()) {
        // It can't do this work without them.
        tools.extend([READ_EARLIER_CHANGE_TOOL, VERDICT_TOOL].map(str::to_string));
    }
    Ok(doer)
}

async fn who_answers(
    how: &WorkConfig,
    project: &ProjectFile,
    asked: &HandOut,
    may: impl Fn(&str) -> bool,
) -> Result<Doer, TaskError> {
    let agent = match &asked.agent {
        None => None,
        Some(name) => {
            let looked: Result<AgentsLooked, _> = how.agents.ask(LookAtAgents).await;
            let looked = looked.map_err(|error| no_answer(&error))?;
            let found = looked.now.get(name);
            let found = found.filter(|_| may(name));
            let name = name.clone();
            Some(ChosenAgent::from(found.ok_or(TaskError::NoAgent { name })?))
        }
    };
    let own = agent
        .as_ref()
        .and_then(|agent| agent.agent.provider.clone());
    let provider = own.unwrap_or_else(|| how.ai.default_provider_name().to_string());
    let entry = provider
        .split_once('/')
        .map_or(&*provider, |(entry, _)| entry);
    if !how.ai.has_provider(&provider) && !how.ai.has_provider(entry) {
        return Err(TaskError::NoProvider { name: provider });
    }
    if !project.may_be_seen_by(&provider) {
        return Err(TaskError::MayNotSee { provider });
    }
    how.can_count(project, asked.budget, &provider)?;
    Ok(Doer { agent, provider })
}

/// Finds the project's coordinator, or keeps a new one. The agent is given
/// when the chat doesn't run as it yet.
pub(super) async fn coordinator(
    how: &WorkConfig,
    files: &ActorHandle,
    project: &FoundProject,
) -> Result<Coordinates, TaskError> {
    let folder = how.first_folder(&project.project).await?;
    let doer = who_coordinates(how, &project.project).await?;
    let id = ProjectTaskId::new();
    let end = id.to_string();
    let end = end.get(end.len().saturating_sub(4)..).unwrap_or_default();
    let new = Task {
        chat: format!("{}-coordinator-{end}", project.key),
        title: project.project.name.clone(),
        words: String::new(),
        agent: None,
        by: HandedOutBy::ThePerson,
        provider: doer.provider.clone(),
        writes: false,
        folder,
        from_task: None,
        worktree: None,
        conversation: None,
        budget: None,
        spent: SpendCarried::new(),
        spent_on_checks: SpendCarried::new(),
        made_at: u64::try_from(how.time.now().as_utc().timestamp()).unwrap_or(0),
        stage: TaskStage::Waiting,
        check: None,
        other_check: None,
        merge_refused: None,
        opened_in: None,
        ends_as: None,
        ended_by: None,
        went_on: false,
        worked_with: None,
        put_off: false,
        knows: BTreeMap::new(),
        later: Vec::new(),
        revision: 0,
        number: COORDINATOR,
        id,
    };
    let kept: Result<TaskKept, _> = files.ask(KeepCoordinator(new)).await;
    let task = kept.map_err(|error| no_answer(&error))?.result?;
    Ok(Coordinates { task, doer })
}

/// Keeps a task that `doer` does. What it begins with from another task is
/// taken now, and not when there is a place for it.
pub(super) async fn hand_out(
    how: &WorkConfig,
    files: &ActorHandle,
    project: &FoundProject,
    (asked, by): (HandOut, HandedOutBy),
    doer: Doer,
    from: Option<&Source>,
) -> Result<(Task, Option<ChosenAgent>), TaskError> {
    let folder = how.folder_from(&project.project, asked.folder, from);
    let folder = folder.await?;
    let Doer { agent, provider } = doer;
    let secrets = how.ai.secrets().await;
    let words = secrets.taken_out_of(&asked.words);
    let words = words.unwrap_or(asked.words);
    let title = asked.title.map(|title| {
        let clean = secrets.taken_out_of(&title);
        title_of(&clean.unwrap_or(title))
    });
    let title = title.filter(|title| !title.is_empty());
    let made_at = how.time.now().as_utc().timestamp();
    let task = Task {
        id: ProjectTaskId::new(),
        number: 0,
        title: title.unwrap_or_else(|| title_of(&words)),
        words,
        agent: asked.agent,
        by,
        provider,
        writes: asked.writes,
        folder,
        from_task: asked.from_task,
        worktree: None,
        chat: project.key.clone(),
        conversation: None,
        budget: asked.budget,
        spent: SpendCarried::new(),
        spent_on_checks: SpendCarried::new(),
        made_at: u64::try_from(made_at).unwrap_or(0),
        knows: BTreeMap::new(),
        later: Vec::new(),
        stage: TaskStage::Waiting,
        check: None,
        other_check: None,
        merge_refused: None,
        opened_in: None,
        ends_as: None,
        ended_by: None,
        went_on: false,
        worked_with: None,
        put_off: false,
        revision: 0,
    };
    let kept: Result<TaskKept, _> = files.ask(AddTask(task)).await;
    let kept = kept.map_err(|error| TaskError::NotKept {
        why: error.to_string(),
    })?;
    let task = kept.result?;
    let Some(from) = from else {
        return Ok((task, agent));
    };
    let worktree = match from.worktree_for(&task).await {
        Ok(worktree) => worktree,
        Err(why) => {
            // It is tried once more when the task begins, and says so then.
            tracing::warn!(%why, number = task.number, "a task has no files yet");
            return Ok((task, agent));
        }
    };
    let task = change(files, task.number, Changed::Worktree(worktree.id)).await?;
    Ok((task, agent))
}

impl WorkConfig {
    /// The folders of a project as they are now.
    pub(super) async fn folders_of(&self, project: &ProjectFile) -> Vec<Standing> {
        let (folders, apart) = (project.folders_at(&self.home), self.kept_apart());
        let looking = runtime::task::spawn_blocking(move || look_at(folders, &apart)).await;
        looking.unwrap_or_default()
    }

    /// The folder that a task of the project works in, when `said` was asked
    /// for.
    pub(super) async fn folder_for(
        &self,
        project: &ProjectFile,
        said: Option<PathBuf>,
    ) -> Result<PathBuf, TaskError> {
        let (folders, apart) = (project.folders_at(&self.home), self.kept_apart());
        let finding = runtime::task::spawn_blocking(move || {
            let found = look_at(folders, &apart);
            let one = match &said {
                None => found.first().ok_or(TaskError::NoFolder)?,
                Some(folder) => meant(&found, folder).ok_or_else(|| {
                    let folder = folder.clone();
                    TaskError::NotItsFolder { folder }
                })?,
            };
            one.usable().map_err(TaskError::FolderUnusable)
        });
        finding.await.unwrap_or(Err(TaskError::NoFolder))
    }

    /// The first folder of the project that can be looked at, where its
    /// coordinator is.
    async fn first_folder(&self, project: &ProjectFile) -> Result<PathBuf, TaskError> {
        let found = self.folders_of(project).await;
        let first = found.first().ok_or(TaskError::NoFolder)?;
        let one = found.iter().find(|one| one.is_usable()).unwrap_or(first);
        one.usable().map_err(TaskError::FolderUnusable)
    }

    /// Whether the limits on a task hold with `provider`: somebody counts,
    /// and what it costs is known where dollars are all that is counted.
    ///
    /// A further model that nothing asked for yet is told when it is used.
    fn can_count(
        &self,
        project: &ProjectFile,
        budget: Option<Allowance>,
        provider: &str,
    ) -> Result<(), TaskError> {
        let limits = [budget.unwrap_or(project.task_budget), project.budget];
        if limits.iter().all(Allowance::is_unlimited) {
            return Ok(());
        }
        if self.ai.accountant().is_none() {
            return Err(TaskError::NobodyCounts);
        }
        let info = self.ai.provider_info(provider);
        let costs = info.is_some_and(|info| info.location != ProviderLocation::ThisMachine);
        let is_blind = costs && !self.ai.is_priced(provider);
        if is_blind && limits.iter().any(Allowance::needs_prices) {
            let provider = provider.to_string();
            return Err(TaskError::NoPrice { provider });
        }
        Ok(())
    }

    pub(super) async fn look(
        &self,
        files: &ActorHandle,
        mut worktrees: HashMap<PathBuf, ActorHandle>,
        project: Option<&ProjectFile>,
        work: &ActorHandle,
    ) -> Result<Found, TaskError> {
        let not_read = |error: &dyn std::fmt::Display| TaskError::ChatNotOpened {
            why: error.to_string(),
        };
        let list = files.ask(ReadTasks).await;
        let mut list = list.map_err(|error| no_answer(&error))?.result?;
        let open = list.tasks.iter().filter(|task| !task.stage.is_over());
        let folders = match project {
            Some(project) => self.folders_of(project).await,
            None => Vec::new(),
        };
        let usable = folders.iter().filter(|folder| folder.is_usable());
        let usable = usable.map(|folder| folder.path.clone());
        for folder in open.map(|task| task.folder.clone()).chain(usable) {
            if worktrees.contains_key(&folder) {
                continue;
            }
            let mut runtime = self.ai.runtime().clone();
            let spawned = Worktrees::spawn(&mut runtime, self.worktrees_of(&folder)).await;
            worktrees.insert(folder.clone(), spawned.clone());
            let has = HasWorktrees {
                folder,
                worktrees: spawned,
            };
            tell::while_running(work, has).await;
        }
        let chats = self.store.ask(ListChats { project: None }).await;
        let chats = chats.map_err(|error| not_read(&error))?.result;
        let chats = chats.map_err(|error| not_read(&error))?;
        let chats: HashMap<_, _> = chats
            .iter()
            .map(|chat| (chat.session.name.as_str(), chat))
            .collect();
        let (mut elsewhere, mut without_chat) = (Vec::new(), Vec::new());
        let mut broken_off = Vec::new();
        let coordinator = list.coordinator.as_ref();
        let its_chat = coordinator.and_then(|own| chats.get(own.chat.as_str()));
        if its_chat.is_some_and(|chat| chat.open == OpenIn::Elsewhere) {
            elsewhere.push(COORDINATOR);
        }
        for task in &list.tasks {
            let chat = chats.get(task.chat.as_str());
            let is_gone = task
                .conversation
                .as_ref()
                .is_some_and(|own| !chat.is_some_and(|chat| chat.session.conversation_id == *own));
            if is_gone {
                without_chat.push(task.number);
            }
            match chat.map(|chat| chat.open) {
                Some(OpenIn::Elsewhere) => elsewhere.push(task.number),
                Some(OpenIn::Nowhere) | None if task.stage == TaskStage::Working => {
                    broken_off.push(task.clone());
                }
                _ => {}
            }
        }
        for task in &broken_off {
            let own = worktrees.get(&task.folder);
            if let Err(error) = self.breaks_off(files, own, task).await {
                tracing::debug!(%error, number = task.number, "a task stays as it is");
            }
        }
        let decided = list.tasks.iter().filter(|task| task.ends_as.is_some());
        let decided: Vec<Task> = decided.cloned().collect();
        for task in &decided {
            let own = worktrees.get(&task.folder);
            if let Err(error) = self.catches_up(files, own, task).await {
                tracing::debug!(%error, number = task.number, "a decision stays open");
            }
        }
        if !broken_off.is_empty() || !decided.is_empty() {
            let again = files.ask(ReadTasks).await;
            list = again.map_err(|error| no_answer(&error))?.result?;
        }
        Ok(Found {
            list,
            folders,
            elsewhere,
            without_chat,
        })
    }

    /// Says of a task that the program that worked on it has ended.
    async fn breaks_off(
        &self,
        files: &ActorHandle,
        worktrees: Option<&ActorHandle>,
        task: &Task,
    ) -> Result<(), TaskError> {
        self.claim(&task.chat).await?;
        let died = Changed::BreaksOff(EndedBy::Died);
        let result = change(files, task.number, died).await;
        if let (Some(worktrees), Some(worktree)) = (worktrees, task.worktree.clone()) {
            let rest = RestWorktree { worktree };
            if let Err(error) = worktrees.ask_with_timeout(rest, GIT_LIMIT).await {
                tracing::debug!(%error, "a worktree is not at rest");
            }
        }
        release(&self.store, &task.chat).await;
        result.map(drop)
    }

    /// Finds out whether a decision was carried out that a program was killed
    /// in, or could not note.
    async fn catches_up(
        &self,
        files: &ActorHandle,
        worktrees: Option<&ActorHandle>,
        task: &Task,
    ) -> Result<(), TaskError> {
        self.claim(&task.chat).await?;
        let result = async {
            let now = change(files, task.number, Changed::Nothing).await?;
            caught_up(files, worktrees, now).await
        };
        let result = result.await;
        release(&self.store, &task.chat).await;
        result.map(drop)
    }

    /// Has the task for this program alone, by the name of its chat. That
    /// works also when the chat is gone.
    async fn claim(&self, chat: &str) -> Result<(), TaskError> {
        let not_opened = |why: String| TaskError::ChatNotOpened { why };
        let name = chat.to_string();
        let claimed = self.store.ask(ClaimSession { name }).await;
        let claimed = claimed.map_err(|error| not_opened(error.to_string()))?;
        match claimed
            .result
            .map_err(|error| not_opened(error.to_string()))?
        {
            SessionClaim::OpenElsewhere => Err(TaskError::OpenElsewhere),
            SessionClaim::HeldHere => Err(TaskError::ChatOpenHere),
            SessionClaim::Held | SessionClaim::Unprotected { .. } => Ok(()),
        }
    }

    /// Does what the person decided about a task that nobody works on.
    ///
    /// When it turns out that an earlier decision was carried out after all,
    /// the task is returned as that left it.
    pub(super) async fn settle(
        &self,
        files: &ActorHandle,
        worktrees: Option<ActorHandle>,
        task: &Task,
        how: Settle,
    ) -> Result<Task, TaskError> {
        self.claim(&task.chat).await?;
        let result = async {
            // Another program may have settled it, or worked on it.
            let now = change(files, task.number, Changed::Nothing).await?;
            if now.stage.is_over() {
                return Err(TaskError::IsOver);
            }
            let now = match caught_up(files, worktrees.as_ref(), now.clone()).await {
                Ok(caught_up) if caught_up.stage.is_over() => return Ok(caught_up),
                Ok(caught_up) => caught_up,
                // Its worktree is there, and what is in it is of no matter.
                Err(TaskError::Worktree(WorktreeError::Failed(_)))
                    if matches!(how, Settle::ThrowAway { .. }) =>
                {
                    now
                }
                Err(why) => return Err(why),
            };
            let Some(own) = now.worktree.clone().zip(worktrees.clone()) else {
                let stage = without_worktree(&how)?;
                return change(files, task.number, Changed::Stage(stage)).await;
            };
            let noted = Changed::EndsAs(Some(ends_as(&how)));
            let noted = change(files, task.number, noted).await?;
            let may_be_gone = matches!(how, Settle::Close | Settle::ThrowAway { .. });
            let stage = match carry_out(own, how).await {
                Ok(stage) => stage,
                Err(TaskError::Worktree(WorktreeError::NoSuchWorktree)) if may_be_gone => {
                    TaskStage::WorktreeGone
                }
                Err(why) => {
                    if is_as_it_was(&why) {
                        let came_to = match &why {
                            TaskError::NotMerged(why) => Changed::MergeRefused(why.to_string()),
                            _ => Changed::EndsAs(None),
                        };
                        change(files, task.number, came_to).await?;
                    }
                    return Err(why);
                }
            };
            if let Some(worktrees) = &worktrees {
                forget_copies(worktrees, task).await;
            }
            let kept = change(files, task.number, Changed::Stage(stage.clone())).await;
            Ok(kept.unwrap_or_else(|error| {
                // It is done all the same, and the next look notes it.
                tracing::warn!(%error, number = task.number, "a decision is not noted yet");
                Task { stage, ..noted }
            }))
        };
        let result = result.await;
        release(&self.store, &task.chat).await;
        result
    }
}

/// How far a task without a worktree is after a decision.
fn without_worktree(how: &Settle) -> Result<TaskStage, TaskError> {
    match how {
        // What it did, it did in the person's own files.
        Settle::Close | Settle::ThrowAway { .. } => Ok(TaskStage::Closed),
        Settle::Merge { .. } | Settle::KeepAsBranch { .. } => Err(TaskError::NoWorktree),
    }
}

/// How far a task is once `how` was carried out, as far as that is known
/// before.
fn ends_as(how: &Settle) -> TaskStage {
    match how {
        Settle::Merge { onto, .. } => TaskStage::Merged {
            branch: onto.clone(),
            commit: None,
        },
        Settle::KeepAsBranch { branch, .. } => TaskStage::Kept {
            branch: branch.clone(),
        },
        Settle::ThrowAway { .. } => TaskStage::ThrownAway,
        Settle::Close => TaskStage::Closed,
    }
}

/// Whether nothing was done, and nothing will be: a step that failed or gave
/// no answer may have come far enough to be finished later.
fn is_as_it_was(why: &TaskError) -> bool {
    !matches!(
        why,
        TaskError::NotStarted { .. }
            | TaskError::Worktree(WorktreeError::CutOffMerge(_) | WorktreeError::Failed(_))
            | TaskError::NotMerged(NotMerged::Failed(
                WorktreeError::CutOffMerge(_) | WorktreeError::Failed(_)
            ))
            | TaskError::NotABranch(NotKept::Failed(
                WorktreeError::CutOffMerge(_) | WorktreeError::Failed(_)
            ))
    )
}

/// The task as it is after the decision that its file has a note of. A
/// worktree goes only when a decision was carried out, so one that is gone
/// says that it was. Fails while that can't be known.
async fn caught_up(
    files: &ActorHandle,
    worktrees: Option<&ActorHandle>,
    task: Task,
) -> Result<Task, TaskError> {
    let (Some(ends_as), Some(worktree), Some(worktrees)) =
        (task.ends_as.clone(), task.worktree.clone(), worktrees)
    else {
        return Ok(task);
    };
    // Whoever has the worktrees puts a merge that was cut off in order first.
    let look = LookAtChange { worktree };
    let looked = worktrees.ask_with_timeout(look, GIT_LIMIT).await;
    let looked = looked.map_err(|error| no_answer(&error))?.result;
    let is_now = match looked {
        Err(WorktreeError::NoSuchWorktree) => Changed::Stage(ends_as),
        Err(why) => return Err(TaskError::Worktree(why)),
        Ok(change) => match &change.fits {
            Err(NotMerged::Failed(why @ WorktreeError::CutOffMerge(_))) => {
                return Err(TaskError::Worktree(why.clone()));
            }
            _ => Changed::EndsAs(None),
        },
    };
    change(files, task.number, is_now).await
}

/// Carries a decision out, and says how far the task is then.
async fn carry_out(
    (worktree, worktrees): (WorktreeId, ActorHandle),
    how: Settle,
) -> Result<TaskStage, TaskError> {
    match how {
        Settle::Merge { change, onto, how } => {
            let merge = MergeChange {
                worktree,
                change,
                onto,
                how,
            };
            let merged = worktrees.ask_with_timeout(merge, GIT_LIMIT).await;
            let merged = merged.map_err(|error| no_answer(&error))?.result;
            let merged = merged.map_err(TaskError::NotMerged)?;
            Ok(TaskStage::Merged {
                branch: merged.branch,
                commit: merged.commit,
            })
        }
        Settle::KeepAsBranch {
            change,
            branch,
            message,
        } => {
            let keep = KeepAsBranch {
                worktree,
                change,
                branch: branch.clone(),
                message,
            };
            let kept = worktrees.ask_with_timeout(keep, GIT_LIMIT).await;
            let kept = kept.map_err(|error| no_answer(&error))?.result;
            kept.map_err(TaskError::NotABranch)?;
            Ok(TaskStage::Kept { branch })
        }
        Settle::ThrowAway { change } => {
            throw_away(&worktrees, worktree, change).await?;
            Ok(TaskStage::ThrownAway)
        }
        Settle::Close => {
            let look = LookAtChange {
                worktree: worktree.clone(),
            };
            let looked = worktrees.ask_with_timeout(look, GIT_LIMIT).await;
            let looked = looked.map_err(|error| no_answer(&error))?.result;
            let change = looked.map_err(TaskError::Worktree)?;
            if !change.files.is_empty() || !change.left_out.is_empty() {
                return Err(TaskError::HasChange);
            }
            throw_away(&worktrees, worktree, Some(change.id.clone())).await?;
            Ok(TaskStage::Closed)
        }
    }
}

async fn throw_away(
    worktrees: &ActorHandle,
    worktree: WorktreeId,
    change: Option<ChangeId>,
) -> Result<(), TaskError> {
    let throw = ThrowAway { worktree, change };
    let thrown = worktrees.ask_with_timeout(throw, GIT_LIMIT);
    let thrown = thrown.await.map_err(|error| no_answer(&error))?.result;
    thrown.map_err(TaskError::Worktree)
}
