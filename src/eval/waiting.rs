//! How an evaluation waits for a provider that is down.
//!
//! A provider that failed several times in a row refuses requests for a
//! while. Trials that go on meanwhile come back within milliseconds, so an
//! outage of seconds would cost the rest of an evaluation. A trial that was
//! refused before it had sent anything goes back in line instead. The actor
//! sets itself a timer for the time the provider named, lets one trial out
//! after it, and the others once the provider has answered that one.

use std::time::Duration;

use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use runtime::sync::CancellationToken;

use super::results::{Scored, TrialError, TrialResult};
use super::running::{lets_go, Actor, EvaluationWaits, StopEvaluation, TrialPutBack, TrialStarted};
use super::trial::Plan;
use crate::again::bench::Trial;
use crate::error::FailureClass;

#[cfg(test)]
mod tests;

/// A trial that waits again after the provider refused its first request.
#[derive(Debug, Clone)]
pub(super) struct PutBack {
    pub(super) started: TrialStarted,
    /// What it comes to when it is not made again.
    pub(super) scored: Box<Scored>,
}

/// To itself: the wait is over, so see whether the provider answers.
#[acton_message]
pub(super) struct TryOne {
    /// The wait that was meant. One that was ended early may have sent this
    /// already.
    number: u64,
}

/// What the end of a trial says about the provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Tried {
    /// It changes nothing.
    Nothing,
    /// The one trial that was let out failed at the provider. The next one
    /// finds out how long it is left alone now.
    Another,
    /// The provider answers again.
    AllGoOn,
}

/// How the evaluation stands with its provider.
#[derive(Debug, Default)]
pub(super) struct Outage {
    /// The waits since the provider last answered.
    in_a_row: usize,
    /// The waits so far.
    number: u64,
    stage: Stage,
}

#[derive(Debug, Default)]
enum Stage {
    /// Trials go out as there is room for them.
    #[default]
    None,
    /// None goes out until the timer rings.
    Waits {
        timer: ScheduledSend,
        /// Cancelled once it is over, for the task that watches for a stop.
        over: CancellationToken,
        told: EvaluationWaits,
    },
    /// This one is out to see whether the provider answers.
    Tries(Trial),
    /// It waited as often as it was to.
    GaveUp,
}

impl Outage {
    /// Whether a refused trial may go back in line, when `waits` in a row are
    /// allowed.
    pub(super) const fn may_wait(&self, waits: usize) -> bool {
        waits > 0 && !matches!(self.stage, Stage::GaveUp)
    }

    /// Whether a wait begins now that `trial` was refused. Several can be out
    /// when the provider begins to refuse. Those that come back later join
    /// the wait, or leave it to the one that is out to find out more.
    fn begins_with(&self, trial: Trial) -> bool {
        match self.stage {
            Stage::Waits { .. } => false,
            Stage::Tries(one) => one == trial,
            Stage::None | Stage::GaveUp => true,
        }
    }

    /// Notes that `trial` is over, and whether the provider answered it.
    pub(super) fn came_home(&mut self, trial: Trial, served: bool) -> Tried {
        if served {
            self.in_a_row = 0;
        }
        match self.stage {
            Stage::Tries(_) if served => {
                self.stage = Stage::None;
                Tried::AllGoOn
            }
            Stage::Tries(tried) if tried == trial => Tried::Another,
            _ => Tried::Nothing,
        }
    }

    /// The wait it is in.
    pub(super) fn waits(&self) -> Option<EvaluationWaits> {
        match &self.stage {
            Stage::Waits { told, .. } => Some(told.clone()),
            _ => None,
        }
    }

    /// Ends the wait, if there is one, without a trial.
    pub(super) fn is_over(&mut self) {
        self.watches_no_more();
        if let Stage::Waits { timer, .. } = std::mem::take(&mut self.stage) {
            timer.cancel();
        }
    }

    /// Lets the task go that watches for a stop.
    pub(super) fn watches_no_more(&self) {
        if let Stage::Waits { over, .. } = &self.stage {
            over.cancel();
        }
    }
}

/// Puts `trial` first in line again, and waits for the provider unless that
/// was done often enough.
pub(super) fn put_back(
    actor: &mut Actor,
    trial: Trial,
    mut back: PutBack,
    after: Duration,
) -> BoxFuture<'static, ()> {
    let model = &mut actor.model;
    let (Some(plan), Some((listener, stop))) = (model.plan.clone(), model.heard_by()) else {
        return Reply::ready();
    };
    let put_back = TrialPutBack {
        id: back.started.id.clone(),
        case: back.started.case.clone(),
        trial: back.started.trial,
        run: back.started.run.clone(),
    };
    let record = back.started.record.clone();
    back.scored.result.record = None;
    let removed = async move {
        // Before anyone hears that it is put back, and before it can begin
        // a second time under the same name.
        if let Some(record) = record {
            if let Err(error) = tokio::fs::remove_file(&record).await {
                tracing::debug!(%error, "the record of a trial that sent nothing");
            }
        }
    };
    model.queue.put_back(trial);
    model.back.insert((trial.case, trial.number), back);

    let begins = model.outage.begins_with(trial);
    if begins && model.outage.in_a_row >= plan.waits {
        let given_up = give_up(actor, plan.waits);
        return Reply::pending(async move {
            removed.await;
            listener.hears(put_back).await;
            given_up.await;
        });
    }
    let told = begins.then(|| wait(actor, &plan, stop, after));
    Reply::pending(async move {
        removed.await;
        listener.hears(put_back).await;
        if let Some(told) = told {
            listener.hears(told).await;
        }
    })
}

/// Begins a wait of `time`, and returns what to say of it.
fn wait(
    actor: &mut Actor,
    plan: &Plan,
    stop: CancellationToken,
    time: Duration,
) -> EvaluationWaits {
    let me = actor.handle().clone();
    // The provider's own clock: it said how long it is left alone.
    let clocked = plan.job.engine().wait_clock().times(&me);
    let outage = &mut actor.model.outage;
    outage.in_a_row += 1;
    outage.number += 1;
    let told = EvaluationWaits {
        id: plan.id.clone(),
        provider: plan.job.facts().provider,
        time,
        wait: outage.in_a_row,
        of: plan.waits,
    };
    let number = outage.number;
    let over = CancellationToken::new();
    outage.stage = Stage::Waits {
        timer: clocked.send_after(TryOne { number }, time),
        over: over.clone(),
        told: told.clone(),
    };
    // Whoever cancels the token tells no actor, and there may be no trial out
    // that would notice.
    actor.handle().tracker().spawn(async move {
        tokio::select! {
            biased;
            () = over.cancelled() => {}
            () = stop.cancelled() => me.send(StopEvaluation).await,
        }
    });
    told
}

/// Ends the wait that `rang` means, and returns the trial that is to find
/// out whether the provider answers.
pub(super) fn wake(actor: &mut Actor, rang: &TryOne) -> Vec<Trial> {
    let outage = &mut actor.model.outage;
    if !matches!(outage.stage, Stage::Waits { .. }) || rang.number != outage.number {
        return Vec::new();
    }
    outage.is_over();
    try_one(actor)
}

/// Lets one trial out to find out whether the provider answers.
pub(super) fn try_one(actor: &mut Actor) -> Vec<Trial> {
    let one = actor.model.queue.try_one();
    actor.model.outage.stage = one.first().map_or(Stage::None, |one| Stage::Tries(*one));
    one
}

/// Makes none of the trials that are left, after `waits` waits in a row.
fn give_up(actor: &mut Actor, waits: usize) -> BoxFuture<'static, ()> {
    let model = &mut actor.model;
    model.outage.stage = Stage::GaveUp;
    let before = model.queue.scores().len();
    let mut back = std::mem::take(&mut model.back);
    let times = if waits == 1 { "wait" } else { "waits" };
    let why = format!("not sent: the provider still did not answer after {waits} {times}");
    model.queue.score_those_that_wait(|trial| {
        let mut scored = match back.remove(&(trial.case, trial.number)) {
            Some(refused) => *refused.scored,
            None => Scored {
                case: trial.case,
                result: TrialResult::began(trial.number).never_sent(),
            },
        };
        scored.result.error = Some(TrialError::of(FailureClass::Provider, why.clone()));
        scored
    });
    let finished = model.finished_since(before);
    lets_go(actor, Vec::new(), finished)
}
