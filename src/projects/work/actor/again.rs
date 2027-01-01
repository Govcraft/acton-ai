//! How tasks go on that broke off when a program ended.
//!
//! The chat of a task has what it was asked and what was done, so its agent
//! can take that up where it stopped. This says which ones do so by
//! themselves, and why each of the others waits for the person.

use super::super::messages::{EnterProject, ProjectEntered, PutOffTasks, TasksPutOff};
use super::super::{EndedBy, WhyNot};
use super::*;
use crate::session::chat::TryAgain;
use crate::session::view::Retry;

/// To itself: these broken-off tasks are noted as the person wants them.
#[acton_message]
struct Noted {
    tasks: Vec<Task>,
    /// Who waits for that.
    asker: Option<OutboundEnvelope>,
}

impl ProjectWork {
    /// Why a task that broke off doesn't go on by itself. `None` for any
    /// other, and while nothing keeps it.
    pub(super) fn why_not(&self, entry: &Entry) -> Option<WhyNot> {
        let task = &entry.task;
        if entry.now != TaskNow::AtRest || entry.chat_is_gone {
            return None;
        }
        if let Some(why) = &entry.trouble {
            return Some(WhyNot::Trouble(Box::new(why.clone())));
        }
        if task.stage != TaskStage::BrokenOff {
            return None;
        }
        let project = &self.project.as_ref()?.project;
        let is_used_up = self.is_used_up() || self.used_by(entry).is_used_up();
        if is_used_up {
            Some(WhyNot::UsedUp)
        } else if task.ended_by == Some(EndedBy::ThePersonLeft) {
            Some(WhyNot::TheyLeft)
        } else if task.went_on {
            Some(WhyNot::WentOnBefore)
        } else if project.coordinator_asks {
            Some(WhyNot::EachTime)
        } else if project.budget.is_unlimited() && !self.answers_here(entry) {
            Some(WhyNot::NoBudget)
        } else {
            None
        }
    }

    /// Whether a task goes on now without a word of the person's.
    fn goes_on_by_itself(&self, entry: &Entry) -> bool {
        let task = &entry.task;
        entry.now == TaskNow::AtRest
            && entry.child.is_none()
            && !entry.is_queued
            && !entry.chat_is_gone
            && task.stage == TaskStage::BrokenOff
            && task.ended_by == Some(EndedBy::Died)
            && task.conversation.is_some()
            && !task.put_off
            && self.why_not(entry).is_none()
    }
}

/// Whether [`StartTask`] has the agent of a task take it up where it stopped.
pub(super) fn may_go_on(entry: &Entry) -> bool {
    let rests = entry.child.is_none() && !entry.is_queued && entry.now == TaskNow::AtRest;
    let is_open = entry.runs.is_some() && entry.now == TaskNow::Open;
    entry.task.conversation.is_some() && entry.task.stage.can_go_on() && (rests || is_open)
}

pub(super) fn handlers(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.mutate_on_sync::<EnterProject>(|actor, ctx| {
        if !std::mem::replace(&mut actor.model.entered, true) {
            actor.model.visits += 1;
            others::seeks(actor);
        }
        go_on(actor);
        answer(actor, ctx.reply_envelope(), ProjectEntered);
    });
    work.mutate_on_sync::<PutOffTasks>(|actor, ctx| {
        let tasks = ctx.message().tasks.clone();
        let asker = ctx.reply_envelope();
        for number in &tasks {
            if let Some(entry) = actor.model.tasks.get_mut(number) {
                entry.trouble = None;
            }
        }
        note(actor, tasks, &Changed::PutOff, Some(asker));
    });
    work.mutate_on_sync::<Noted>(|actor, ctx| {
        let Noted { tasks, asker } = ctx.message().clone();
        actor.model.adding = actor.model.adding.saturating_sub(1);
        for task in tasks {
            if let Some(entry) = actor.model.tasks.get_mut(&task.number) {
                if task.revision > entry.task.revision {
                    entry.task = task;
                }
            }
        }
        go_on(actor);
        if let Some(asker) = asker {
            answer(actor, asker, TasksPutOff);
        }
        has_left(actor);
    });
}

/// Has every task go on that needs nobody's word for it. They take their
/// places in the order of their numbers.
pub(super) fn by_themselves(actor: &mut Work) {
    let model = &actor.model;
    if !model.entered || !model.leaving.is_empty() || model.lead.is_stopped() {
        return;
    }
    let going = model.tasks.values();
    let going = going.filter(|entry| model.goes_on_by_itself(entry));
    let going: Vec<u32> = going.map(|entry| entry.task.number).collect();
    for number in going {
        if let Some(entry) = actor.model.tasks.get_mut(&number) {
            entry.goes_on = Some(GoesOn::ByItself);
            entry.is_queued = true;
        }
    }
}

/// The person said that this task goes on.
pub(super) fn said_so(actor: &mut Work, number: u32, asker: OutboundEnvelope) {
    let model = &actor.model;
    let is_used_up = |entry| model.is_used_up() || model.used_by(entry).is_used_up();
    if model.tasks.get(&number).is_some_and(is_used_up) {
        return said(actor, asker, Err(TaskError::UsedUp));
    }
    let Some(entry) = actor.model.tasks.get_mut(&number) else {
        return said(actor, asker, Err(TaskError::NoSuchTask));
    };
    let later = rests::Later::GoesOn(asker);
    let Some(rests::Later::GoesOn(asker)) = entry.keeps_for_later(later) else {
        return;
    };
    entry.trouble = None;
    let task = entry.task.clone();
    if let Some(runs) = entry.runs.clone() {
        // Its chat is open, and the person could have pressed it there.
        let tries = Retry::of(&runs.session.view().rows) == Some(Retry::TryAgain);
        actor.handle().tracker().spawn(async move {
            if let Some(chat) = runs.session.running().await.filter(|_| tries) {
                chat.send(TryAgain).await;
            }
        });
    } else {
        entry.goes_on = Some(GoesOn::ThePerson);
        entry.is_queued = true;
    }
    said(actor, asker, Ok(task));
    go_on(actor);
}

/// The person leaves while these wait for a place to go on in. They are asked
/// about them when they come back, as about those that were at work.
pub(super) fn are_left(actor: &mut Work, tasks: &[u32]) {
    if !tasks.is_empty() {
        let left = Changed::BreaksOff(EndedBy::ThePersonLeft);
        note(actor, tasks.to_vec(), &left, None);
    }
}

/// Writes the same into the files of these tasks. Nobody has left the project
/// before that is done.
fn note(actor: &mut Work, tasks: Vec<u32>, what: &Changed, asker: Option<OutboundEnvelope>) {
    let Some(files) = actor.model.files.clone() else {
        return;
    };
    actor.model.adding += 1;
    let (me, what) = (actor.handle().clone(), what.clone());
    actor.handle().tracker().spawn(async move {
        let mut noted = Vec::new();
        for number in tasks {
            match change(&files, number, what.clone()).await {
                Ok(task) => noted.push(task),
                Err(error) => tracing::warn!(%error, number, "a task's file stays as it was"),
            }
        }
        let noted = Noted {
            tasks: noted,
            asker,
        };
        tell::while_running(&me, noted).await;
    });
}
