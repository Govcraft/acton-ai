//! Has a task's change fitted to the branch, or the one before put back.

use super::super::messages::{FitTask, SwapTaskVersions, TaskFitted, TaskVersionsSwapped};
use super::super::runs::{Refit, Refitted, To};
use super::*;
use crate::types::ChangeId;

/// Who waits for that, and what it is.
#[derive(Clone, Debug)]
pub(super) struct Fits {
    number: u32,
    to: To,
    asker: OutboundEnvelope,
    /// The task as it was, when it is the coordinator who waits.
    handed: Option<Box<Task>>,
}

impl Fits {
    pub(super) async fn hears(self, result: Result<(), TaskError>) {
        if let Some(task) = self.handed {
            let result = result.map(|()| *task);
            return tell::the_asker(&self.asker, HandedOut { result }).await;
        }
        match self.to {
            To::Branch(_) => tell::the_asker(&self.asker, TaskFitted { result }).await,
            To::Other(_) => tell::the_asker(&self.asker, TaskVersionsSwapped { result }).await,
        }
    }
}

pub(super) fn handlers(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.mutate_on_sync::<FitTask>(|actor, ctx| {
        let FitTask {
            number,
            change,
            agreed,
        } = ctx.message().clone();
        let fits = Fits {
            number,
            to: To::Branch(change),
            asker: ctx.reply_envelope(),
            handed: None,
        };
        asked(actor, fits, agreed);
    });
    work.mutate_on_sync::<SwapTaskVersions>(|actor, ctx| {
        let SwapTaskVersions {
            number,
            change,
            agreed,
        } = ctx.message().clone();
        let fits = Fits {
            number,
            to: To::Other(change),
            asker: ctx.reply_envelope(),
            handed: None,
        };
        asked(actor, fits, agreed);
    });
}

/// The person said yes to the coordinator, who wants it.
pub(super) fn for_the_coordinator(
    actor: &mut Work,
    number: u32,
    change: ChangeId,
    asker: OutboundEnvelope,
) {
    let task = actor.model.tasks.get(&number);
    let handed = task.map(|entry| Box::new(entry.task.clone()));
    let fits = Fits {
        number,
        to: To::Branch(change),
        asker,
        handed,
    };
    asked(actor, fits, false);
}

pub(super) fn asked(actor: &mut Work, fits: Fits, agreed: bool) {
    let number = fits.number;
    if let Err(why) = may_fit(actor, &fits) {
        return hear(actor, vec![Asker::Fits(fits)], &Err(why));
    }
    let Some(entry) = actor.model.tasks.get_mut(&number) else {
        return;
    };
    let later = rests::Later::Fits(fits, agreed);
    let Some(rests::Later::Fits(fits, _)) = entry.keeps_for_later(later) else {
        return;
    };
    match entry.runs.is_some() {
        true => begins(actor, fits),
        false => open(actor, number, agreed, None, Asker::Fits(fits)),
    }
}

/// Whether that can begin. Nothing was moved yet when it can't.
fn may_fit(actor: &Work, fits: &Fits) -> Result<(), TaskError> {
    let model = &actor.model;
    let entry = model.tasks.get(&fits.number);
    let entry = entry.ok_or(TaskError::NoSuchTask)?;
    if let Some(why) = why_not(entry) {
        return Err(why);
    }
    if entry.now.is_at_work() || entry.task.stage == TaskStage::Waiting {
        return Err(TaskError::AtWork);
    }
    if !entry.task.is_unmerged() {
        return Err(TaskError::NoWorktree);
    }
    // An agent goes to work for the one, and nobody for the other.
    let is_used_up = || model.used_by(entry).is_used_up() || model.is_used_up();
    match fits.to {
        To::Branch(_) if is_used_up() => Err(TaskError::UsedUp),
        _ => Ok(()),
    }
}

/// Has the task's actor do it, now that its chat is open.
pub(super) fn begins(actor: &Work, fits: Fits) {
    let numbers = actor.model.numbers();
    let entry = actor.model.tasks.get(&fits.number);
    let child = entry.and_then(|entry| entry.child.as_ref());
    let child = child.and_then(|(_, child)| child.current());
    actor.handle().tracker().spawn(async move {
        let refit = Refit {
            to: fits.to.clone(),
        };
        let result = match child {
            None => Err(TaskError::Stopping),
            Some(child) => match child.ask_with_timeout(refit, GIT_LIMIT).await {
                Ok(Refitted { result }) => result,
                Err(error) => Err(no_answer(&error)),
            },
        };
        fits.hears(result.map_err(|why| numbers.in_error(why)))
            .await;
    });
}
