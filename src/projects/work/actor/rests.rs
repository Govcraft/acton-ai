//! Has a task that rests let go of its chat.
//!
//! Only one program can have a chat open. A task whose agent has answered
//! would keep its own for as long as the person stays in the project, and
//! another program of theirs, such as a second terminal, could not merge it.
//! So after a moment without anything to do its run lets go, and the next
//! word to it opens the chat again. One whose chat somebody
//! [opened](super::super::OpenTask) stays open until they stop it: they look
//! at it.

use std::time::Duration;

use super::super::runs::{LetGo, LetsGo};
use super::*;

/// How long a task rests before it lets go. Long enough that what follows an
/// answer by itself, such as a word of the coordinator's, finds it open.
const RESTS_FOR: Duration = Duration::from_secs(5);

/// How long its run may take to say whether it does.
const SAYS_WITHIN: Duration = Duration::from_secs(5);

/// What there is of that for one task.
#[derive(Debug, Default)]
pub(super) struct Rest {
    /// Whether somebody opened its chat and may be looking at it.
    pub(super) is_shown: bool,
    /// It lets go when this comes.
    waits: Option<ScheduledSend>,
    /// Whether its run is letting go, without a word of anybody's.
    pub(super) lets_go: bool,
    /// What somebody wanted of it meanwhile.
    later: Vec<Later>,
}

/// What is done once a run has let go, or has said that it doesn't.
#[derive(Debug)]
pub(super) enum Later {
    Opens {
        agreed: bool,
        words: Option<String>,
        asker: Asker,
    },
    Fits(fits::Fits, bool),
    GoesOn(OutboundEnvelope),
}

/// To itself: this run has rested for a moment.
#[acton_message]
struct HasRested {
    number: u32,
    run: usize,
}

/// To itself: this run does not let go. It went to work in that moment.
#[acton_message]
struct StaysOpen {
    number: u32,
    run: usize,
}

impl Entry {
    /// Whether its run has nothing to do, and nobody looks at its chat.
    fn may_let_go(&self) -> bool {
        self.now == TaskNow::Open
            && self.child.is_some()
            && self.runs.is_some()
            && self.task.stage != TaskStage::Working
            && !self.rest.is_shown
            && !self.rest.lets_go
            && !self.is_to_check
            && !self.hears_of_check
            && self.to_tell.is_none()
            && self.opening.is_empty()
            && self.after.is_empty()
    }

    /// Keeps `later` for when its run has let go. Gives it back when it isn't
    /// doing that.
    pub(super) fn keeps_for_later(&mut self, later: Later) -> Option<Later> {
        if !self.rest.lets_go {
            return Some(later);
        }
        self.rest.later.push(later);
        None
    }
}

/// Notes which tasks rest, after anything changed.
pub(super) fn notes(actor: &mut Work) {
    let is_leaving = !actor.model.leaving.is_empty();
    let me = actor.handle().clone();
    for entry in actor.model.tasks.values_mut() {
        let rests = !is_leaving && entry.may_let_go();
        let run = entry.child.as_ref().map(|(run, _)| *run);
        match (rests, run) {
            (true, Some(run)) if entry.rest.waits.is_none() => {
                let number = entry.task.number;
                let rested = HasRested { number, run };
                entry.rest.waits = Some(me.send_after(rested, RESTS_FOR));
            }
            (true, _) => {}
            (false, _) => {
                if let Some(waits) = entry.rest.waits.take() {
                    waits.cancel();
                }
            }
        }
    }
}

/// Goes on with what came meanwhile, now that the run has let go, or stays.
pub(super) fn goes_on(actor: &mut Work, number: u32, later: Vec<Later>) {
    for later in later {
        match later {
            Later::Opens {
                agreed,
                words,
                asker,
            } => open(actor, number, agreed, words, asker),
            Later::Fits(fits, agreed) => fits::asked(actor, fits, agreed),
            Later::GoesOn(asker) => again::said_so(actor, number, asker),
        }
    }
}

/// Its run is over, whoever wanted that. Gives what came meanwhile.
pub(super) fn is_over(entry: &mut Entry) -> Vec<Later> {
    let rest = std::mem::take(&mut entry.rest);
    if let Some(waits) = rest.waits {
        waits.cancel();
    }
    rest.later
}

pub(super) fn handlers(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.mutate_on_sync::<HasRested>(|actor, ctx| {
        let HasRested { number, run } = ctx.message().clone();
        let entry = actor.model.tasks.get_mut(&number);
        let Some(entry) = entry.filter(|entry| entry.is_run(run)) else {
            return;
        };
        entry.rest.waits = None;
        if !entry.may_let_go() {
            return;
        }
        entry.rest.lets_go = true;
        let child = entry.child.as_ref().and_then(|(_, child)| child.current());
        let me = actor.handle().clone();
        actor.handle().tracker().spawn(async move {
            let lets_go = match child {
                None => false,
                Some(child) => {
                    let said = child.ask_with_timeout(LetGo, SAYS_WITHIN).await;
                    said.is_ok_and(|LetsGo(lets_go)| lets_go)
                }
            };
            if !lets_go {
                tell::while_running(&me, StaysOpen { number, run }).await;
            }
        });
    });
    work.mutate_on_sync::<StaysOpen>(|actor, ctx| {
        let StaysOpen { number, run } = ctx.message().clone();
        let entry = actor.model.tasks.get_mut(&number);
        let Some(entry) = entry.filter(|entry| entry.is_run(run)) else {
            return;
        };
        entry.rest.lets_go = false;
        let later = std::mem::take(&mut entry.rest.later);
        if entry.now == TaskNow::Stopping {
            // Somebody stopped it meanwhile, and took it to be on its way.
            entry.rest.later = later;
            return stop(actor, number, TaskStage::Stopped);
        }
        goes_on(actor, number, later);
        checks::begins(actor, number);
        go_on(actor);
    });
}
