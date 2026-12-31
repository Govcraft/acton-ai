//! What takes time and is done beside the project's actor: handing a task
//! out, looking at what there is, and carrying out what the person decided.
//!
//! Whoever changes how far a task is has claimed the name of its chat. So
//! two programs never do that at the same time, and a claim that is held
//! says that somebody works on it.

use std::collections::HashMap;
use std::path::PathBuf;

use acton_reactive::prelude::*;

use super::actor::{no_answer, Found, HasWorktrees};
use super::files::{AddTask, ChangeTask, Changed, ReadTasks, TaskKept};
use super::runs::{release, GIT_LIMIT};
use super::task::{title_of, Task, TaskStage};
use super::{HandOut, Settle, TaskError, WorkConfig};
use crate::agents::{AgentsLooked, ChosenAgent, LookAtAgents};
use crate::memory::{ClaimSession, ListChats, OpenIn, SessionClaim};
use crate::projects::FoundProject;
use crate::tell;
use crate::types::{ProjectTaskId, WorktreeId};
use crate::worktrees::{
    KeepAsBranch, LookAtChange, MergeChange, RestWorktree, ThrowAway, Worktrees,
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

/// Finds who does it, and keeps the task.
pub(super) async fn hand_out(
    how: &WorkConfig,
    files: &ActorHandle,
    project: &FoundProject,
    folder: Option<PathBuf>,
    asked: HandOut,
) -> Result<(Task, Option<ChosenAgent>), TaskError> {
    let folder = folder.ok_or(TaskError::NoFolder)?;
    let agent = match &asked.agent {
        None => None,
        Some(name) => {
            let looked: Result<AgentsLooked, _> = how.agents.ask(LookAtAgents).await;
            let looked = looked.map_err(|error| no_answer(&error))?;
            let found = looked.now.get(name);
            let found = found.filter(|_| project.project.has_on_its_team(name));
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
    if !project.project.may_be_seen_by(&provider) {
        return Err(TaskError::MayNotSee { provider });
    }
    let secrets = how.ai.secrets().await;
    let words = secrets.taken_out_of(&asked.words);
    let words = words.unwrap_or(asked.words);
    let made_at = how.time.now().as_utc().timestamp();
    let task = Task {
        id: ProjectTaskId::new(),
        number: 0,
        title: title_of(&words),
        words,
        agent: asked.agent,
        provider,
        writes: asked.writes,
        folder,
        worktree: None,
        chat: project.key.clone(),
        conversation: None,
        made_at: u64::try_from(made_at).unwrap_or(0),
        stage: TaskStage::Waiting,
        revision: 0,
    };
    let kept: Result<TaskKept, _> = files.ask(AddTask(task)).await;
    let kept = kept.map_err(|error| TaskError::NotKept {
        why: error.to_string(),
    })?;
    Ok((kept.result?, agent))
}

impl WorkConfig {
    pub(super) async fn look(
        &self,
        files: &ActorHandle,
        mut worktrees: HashMap<PathBuf, ActorHandle>,
        folder: Option<PathBuf>,
        work: &ActorHandle,
    ) -> Result<Found, TaskError> {
        let not_read = |error: &dyn std::fmt::Display| TaskError::ChatNotOpened {
            why: error.to_string(),
        };
        let list = files.ask(ReadTasks).await;
        let mut list = list.map_err(|error| no_answer(&error))?.result?;
        let open = list.tasks.iter().filter(|task| !task.stage.is_over());
        for folder in open.map(|task| task.folder.clone()).chain(folder) {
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
        if !broken_off.is_empty() {
            let again = files.ask(ReadTasks).await;
            list = again.map_err(|error| no_answer(&error))?.result?;
        }
        Ok(Found {
            list,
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
        let stage = Changed::StageIfWorking(TaskStage::BrokenOff);
        let result = change(files, task.number, stage).await;
        if let (Some(worktrees), Some(worktree)) = (worktrees, task.worktree.clone()) {
            let rest = RestWorktree { worktree };
            if let Err(error) = worktrees.ask_with_timeout(rest, GIT_LIMIT).await {
                tracing::debug!(%error, "a worktree is not at rest");
            }
        }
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
            let own = now.worktree.clone().zip(worktrees);
            let stage = carry_out(own, how).await?;
            change(files, task.number, Changed::Stage(stage)).await
        };
        let result = result.await;
        release(&self.store, &task.chat).await;
        result
    }
}

/// Carries a decision out, and says how far the task is then.
async fn carry_out(
    own: Option<(WorktreeId, ActorHandle)>,
    how: Settle,
) -> Result<TaskStage, TaskError> {
    let Some((worktree, worktrees)) = own else {
        return match how {
            // What it did, it did in the person's own files.
            Settle::Close | Settle::ThrowAway => Ok(TaskStage::Closed),
            Settle::Merge { .. } | Settle::KeepAsBranch { .. } => Err(TaskError::NoWorktree),
        };
    };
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
        Settle::ThrowAway => {
            throw_away(&worktrees, worktree).await?;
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
            throw_away(&worktrees, worktree).await?;
            Ok(TaskStage::Closed)
        }
    }
}

async fn throw_away(worktrees: &ActorHandle, worktree: WorktreeId) -> Result<(), TaskError> {
    let thrown = worktrees.ask_with_timeout(ThrowAway { worktree }, GIT_LIMIT);
    let thrown = thrown.await.map_err(|error| no_answer(&error))?.result;
    thrown.map_err(TaskError::Worktree)
}
