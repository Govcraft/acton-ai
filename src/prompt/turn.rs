//! One turn, as an actor.
//!
//! A [`Turn`] owns the [`TurnMachine`] and nothing else decides what happens
//! next. Whatever the machine asks for (a provider request, a checkpoint
//! write) runs off the mailbox and comes back as a [`Reported`] message, so the
//! actor can always be cancelled, and never waits inside a handler for
//! something slow. A tool call is an actor of its own, which the turn
//! supervises: see [`tool_call`]. Several may run at once, and one can report
//! while the turn is busy with another step; its news then waits in
//! [`Run::news`], so the machine only ever sees one event at a time.
//!
//! ```text
//! Begin ─→ Claiming ─→ Preparing ─→ Running ─→ Closing ─→ stopped
//!              │           │          ↻  │         ↑
//!              └───────────┴─────────────┴─────────┘
//!                failure, caller gone, panic, shutdown
//! ```
//!
//! Every way out leads through [`Identity::close`], and only once. That is
//! what balances `TurnStarted` with `TurnFinished`, writes the audit entry,
//! and frees the checkpoint, however the turn ended.
//!
//! [`Turns`] supervises them, so a shutdown reaches every turn and what each
//! one was doing.

use super::caller::{Answer, Line, PanicPayload};
use super::driver::{Done, TurnDriver};
use super::machine::{Completion, Event, Next, Notice, TurnMachine};
use super::tool_call::{
    self, Answer as CallAnswer, Claim, Claimed, Release, ToolCallAdmitted, ToolCallFinished,
    ToolOutcome, ToolStep,
};
use super::{
    byte_count, content_bytes, outcome_for, turn_content, PromptBuilder, TurnAuditContext,
};
use crate::audit::TurnAuditOutcome;
use crate::checkpoint::CheckpointSink;
use crate::config::tool::Asker;
use crate::conversation::{Adding, Addition, AnythingToAdd, TurnSettled};
use crate::error::ActonAIError;
use crate::introspection::AdmissionState;
use crate::messages::{CancelTurn, TurnLifecycle, TurnOutcome, Usage};
use crate::policy::{TurnCounts, TurnRefusals};
use crate::stream::ExecutedToolCall;
use crate::telemetry::metrics;
use crate::telemetry::spans::TurnSpan;
use crate::tell;
use crate::types::{CorrelationId, TurnId};
use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use futures::FutureExt;
use std::collections::VecDeque;
use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use tokio::sync::watch;
use tracing::Instrument;

/// How long a turn waits to hear what the person has said meanwhile. An
/// actor that has nothing says so, so this runs out only for one that is
/// busy or was not made to answer.
const ANSWER_WAIT: Duration = Duration::from_secs(1);

/// How long a turn that is over waits for its tool calls to stop by
/// themselves. This runs out for a tool that blocks its thread, which nothing
/// can stop. The turn then stops with the call still there, and the framework
/// gives the call its own time to stop before it leaves it behind.
const CALLS_WAIT: Duration = Duration::from_secs(2);

/// Something a message hands over rather than shares.
///
/// Messages are shared between their recipients, so a handler sees only a
/// reference. This lets the one handler meant to have the value take it.
pub(super) struct Parcel<T>(Arc<Mutex<Option<T>>>);

impl<T> Parcel<T> {
    pub(super) fn new(value: T) -> Self {
        Self(Arc::new(Mutex::new(Some(value))))
    }

    pub(super) fn take(&self) -> Option<T> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

impl<T> Clone for Parcel<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> std::fmt::Debug for Parcel<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Parcel")
    }
}

/// A turn to run, and where to report it.
struct Assignment {
    prompt: Box<PromptBuilder>,
    line: Line,
    /// The caller's tracing span, so the turn logs where the caller expects.
    log: tracing::Span,
}

/// Supervises the running turns.
#[acton_actor]
struct Turns {
    /// How many turns have started. Names the next one.
    started: u64,
    /// Separately numbered children for device-authorized calls.
    delegated: u64,
    /// How many stopped children are being forgotten right now. Each one is
    /// a message on its way back to this mailbox.
    releasing: usize,
    /// Set when the runtime is about to stop. From then on a stopped child
    /// is not forgotten: its record goes with the supervisor.
    closing: bool,
    /// Everyone waiting to hear that nothing more is on its way here. More
    /// than one can ask: each handle to a runtime may shut it down.
    asked: Vec<OutboundEnvelope>,
    /// Everyone waiting to hear that no turn is open. Each is told once,
    /// when the last open turn has stopped.
    waiting_for_none: Vec<OutboundEnvelope>,
    /// The turns that have been handed over and have not stopped, each with
    /// the line to its caller. Written down when a turn is handed over,
    /// before its actor exists, so a cancel can never arrive too early.
    open: Vec<OpenTurn>,
    /// Whoever is to be told once a turn has stopped, each told once.
    owed: Vec<Owed>,
    /// Goes away with the supervisor, which is how [`Stopped`] knows.
    stopped: watch::Sender<()>,
}

/// A turn the supervisor can still cancel.
#[derive(Debug)]
struct OpenTurn {
    child: SupervisedChild<Supervising>,
    turn_id: TurnId,
    /// The turns this one was delegated by, nearest first.
    above: Vec<TurnId>,
    line: Line,
}

/// Someone who is told when a turn has stopped.
#[derive(Debug, Clone)]
struct Owed {
    turn_id: TurnId,
    to: OutboundEnvelope,
}

impl Turns {
    /// A child stopped. Returns whether its record should be forgotten.
    fn child_stopped(&mut self) -> bool {
        if self.closing {
            return false;
        }
        self.releasing += 1;
        true
    }

    /// A stopped child has been forgotten, or could not be.
    fn released(&mut self) {
        self.releasing = self.releasing.saturating_sub(1);
    }

    /// The runtime is about to stop.
    fn close(&mut self) {
        self.closing = true;
    }

    /// Whether the supervisor can be stopped without a message of its own
    /// arriving after its mailbox has closed.
    ///
    /// A turn whose caller has gone, with its answer or without, stops by
    /// itself. It is left to, since a stop from here would overtake it.
    fn quiet(&self) -> bool {
        self.closing && self.releasing == 0 && !self.open.iter().any(|turn| turn.line.is_closed())
    }

    /// Tells the caller of `turn_id` that its turn was cancelled.
    ///
    /// The caller hangs up on hearing it, and a turn whose caller has hung
    /// up ends as it always has: it stops what it was doing, settles what
    /// it spent and is recorded as interrupted. A turn that is not open,
    /// because it ended or never was, has nobody to tell.
    fn cancel(&self, turn_id: &TurnId) {
        for turn in self.open.iter().filter(|turn| &turn.turn_id == turn_id) {
            turn.line.finish(Err(ActonAIError::turn_cancelled()));
        }
    }

    /// The turns a turn delegated by `by` was delegated by, nearest first.
    ///
    /// Read when the turn is handed over. The turn that delegates it is
    /// still open then: it is waiting for the answer. One that has stopped
    /// in the meantime has let go of the turn, which then does no work.
    fn above(&self, by: Option<TurnId>) -> Vec<TurnId> {
        let Some(by) = by else {
            return Vec::new();
        };
        let further = self.open.iter().find(|turn| turn.turn_id == by);
        let further = further.map(|turn| turn.above.clone()).unwrap_or_default();
        std::iter::once(by).chain(further).collect()
    }

    /// Whether the turn `turn_id`, or one delegated below it, is open.
    fn at_work(&self, turn_id: &TurnId) -> bool {
        self.open
            .iter()
            .any(|turn| &turn.turn_id == turn_id || turn.above.contains(turn_id))
    }

    /// The actors owed word of a turn that has stopped, oldest first. Each
    /// is taken out, so it is told once.
    fn take_settled(&mut self) -> Vec<Owed> {
        let owed = std::mem::take(&mut self.owed);
        let (waiting, settled) = owed
            .into_iter()
            .partition(|owed| self.at_work(&owed.turn_id));
        self.owed = waiting;
        settled
    }

    /// Everyone waiting to hear that no turn is open, once none is. Each
    /// is told once.
    fn take_waiters_when_none_open(&mut self) -> Vec<OutboundEnvelope> {
        if self.open.is_empty() {
            std::mem::take(&mut self.waiting_for_none)
        } else {
            Vec::new()
        }
    }

    /// Everyone waiting to hear that the supervisor is quiet, once it is.
    /// Each is told once.
    fn take_askers_when_quiet(&mut self) -> Vec<OutboundEnvelope> {
        if self.quiet() {
            std::mem::take(&mut self.asked)
        } else {
            Vec::new()
        }
    }
}

#[acton_message]
struct StartTurn {
    assignment: Parcel<Assignment>,
    turn_id: TurnId,
    /// The turn that delegated this one, if one did.
    delegated_by: Option<TurnId>,
    /// The supervisor's own end of the caller's line, for a cancel.
    line: Line,
}

/// Asks the supervisor to send `to` a [`TurnSettled`] when the turn
/// `turn_id` has stopped, or at once when it is not open.
#[acton_message]
struct TellWhenSettled {
    turn_id: TurnId,
    to: ActorHandle,
}

/// Sees to it that `to` is told, once, that the turn `turn_id` has stopped.
///
/// Call it right after `to` was sent the turn's
/// [`TurnEnded`](crate::conversation::TurnEnded), which is then ahead of it
/// in `to`'s mailbox. A supervisor that is stopping takes no message, though
/// its turns may still be letting go of their work. It has stopped once they
/// have, and then `to` is told from here.
pub(crate) async fn tell_when_settled(
    turns: &ActorHandle,
    stopped: &Stopped,
    turn_id: TurnId,
    to: &ActorHandle,
) {
    let asked = turns
        .create_envelope(None)
        .try_send(TellWhenSettled {
            turn_id: turn_id.clone(),
            to: to.clone(),
        })
        .await;
    if asked.is_err() {
        stopped.wait().await;
        say_settled([Owed {
            turn_id,
            to: to.create_envelope(None),
        }])
        .await;
    }
}

/// Asks to be told when the turn `turn_id` has stopped, or at once when it
/// is not open.
#[acton_message]
struct WhenSettled {
    turn_id: TurnId,
}

impl Request for WhenSettled {
    type Response = TurnSettled;
}

/// Returns once nothing of the turn `turn_id` runs any more: the turn, its
/// tool calls and every turn delegated below it. At once for a turn that is
/// not open.
///
/// For a caller that let go of its turn's future and is no actor. Waits at
/// most `limit`, and returns `false` when the turn was still open as it
/// passed.
pub(crate) async fn settled(
    turns: &ActorHandle,
    stopped: &Stopped,
    turn_id: &TurnId,
    limit: Duration,
) -> bool {
    let turn_id = turn_id.clone();
    let settling = async {
        let asked = turns.ask_with_timeout(WhenSettled { turn_id }, limit).await;
        if asked.is_err() {
            // The supervisor stops after every turn under it. One that is
            // merely slow to answer runs into the limit below.
            stopped.wait().await;
        }
    };
    tokio::time::timeout(limit, settling).await.is_ok()
}

/// Knows when the turn supervisor has stopped, which it does after every turn
/// under it.
///
/// For work that the supervisor itself tracks and that therefore cannot wait
/// for the supervisor's handle to say so.
#[derive(Debug, Clone)]
pub(crate) struct Stopped(watch::Receiver<()>);

impl Stopped {
    async fn wait(&self) {
        // Nothing is ever sent. The sender goes with the supervisor's state.
        while self.0.clone().changed().await.is_ok() {}
    }
}

/// Tells each that its turn has stopped. One that has gone itself no longer
/// needs to know.
async fn say_settled(settled: impl IntoIterator<Item = Owed>) {
    for Owed { turn_id, to } in settled {
        let _ = to.try_send(TurnSettled::new(turn_id)).await;
    }
}

/// Asks the supervisor to get ready to stop.
///
/// Forgetting a stopped turn is a message the supervisor sends itself, from
/// a task. A turn that has just answered is still stopping when its caller
/// shuts the runtime down, so without this the message could arrive at a
/// mailbox that had closed in the meantime, which the framework reports as
/// a failed delivery at the end of a run that went well.
#[acton_message]
struct Quiesce;

/// Nothing more is on its way to the supervisor.
#[acton_message]
pub(crate) struct Quiet;

impl Request for Quiesce {
    type Response = Quiet;
}

/// A stopped child has been forgotten, or could not be.
#[acton_message]
struct Released;

/// The turn has settled everything it opened and told its caller.
#[acton_message]
struct Closed;

/// Asks to be told when no turn is open.
#[acton_message]
struct WhenNoTurns;

/// No turn is open.
#[acton_message]
pub(crate) struct NoTurns;

impl Request for WhenNoTurns {
    type Response = NoTurns;
}

/// Returns once every turn handed to the supervisor has stopped.
///
/// A turn that is handed over while this waits is waited for too. It does
/// not stop anyone from starting one: the caller sees to that first. A
/// supervisor that has already stopped has no turn open.
///
/// Waits at most `limit`, and returns `false` when a turn was still open
/// as it passed.
pub(crate) async fn no_turns_open(turns: &ActorHandle, limit: Duration) -> bool {
    nothing_left_open(&turns.ask_with_timeout(WhenNoTurns, limit).await)
}

/// Reads the answer to a question an actor answers once it has nothing
/// open, such as [`no_turns_open`] asks.
///
/// Only the wait running out says work is still open. An actor that could
/// not be asked, or that went away holding the question, has stopped, and
/// a stopped actor has nothing open.
pub(crate) fn nothing_left_open<T>(answer: &Result<T, AskError>) -> bool {
    !matches!(answer, Err(AskError::TimedOut { .. }))
}

/// Gets the turn supervisor ready for the runtime to stop.
///
/// Returns once the supervisor has no message of its own in flight, and the
/// turns that nobody waits for any more have stopped. It does not wait for
/// running turns: stopping the runtime is what ends those. A supervisor that
/// has already stopped has nothing in flight either, and one with a turn that
/// does not stop may not hold up a shutdown.
pub(crate) async fn quiesce(turns: &ActorHandle) {
    const LIMIT: Duration = Duration::from_secs(5);
    let _ = turns.ask_with_timeout(Quiesce, LIMIT).await;
}

/// Starts the supervisor every turn in the runtime runs under.
pub(crate) async fn start_turns(runtime: &mut ActorRuntime) -> (ActorHandle, Stopped) {
    let mut turns = runtime
        .new_supervisor_with_name::<Turns>("turns".to_string(), SupervisionStrategy::OneForOne);
    let stopped = Stopped(turns.model.stopped.subscribe());

    turns.mutate_on_sync::<tool_call::Delegate>(|actor, ctx| {
        actor.model.delegated += 1;
        let number = actor.model.delegated;
        tool_call::start_delegated(actor, number, ctx.message());
    });

    turns.mutate_on_sync::<StartTurn>(|actor, ctx| {
        let StartTurn {
            assignment,
            turn_id,
            delegated_by,
            line,
        } = ctx.message().clone();
        let above = actor.model.above(delegated_by);
        actor.model.started += 1;
        let name = format!("turn-{}", actor.model.started);
        let config = ActorConfig::for_supervised_child(
            name,
            actor.handle().clone(),
            Some(actor.broker().clone()),
        );
        // Never restarted: a turn that dies has already told its caller, and
        // a checkpoint is what picks an interrupted one back up.
        let started = config
            .map(|config| {
                config
                    .with_restart_policy(RestartPolicy::Temporary)
                    // A turn supervises its tool calls.
                    .with_supervision_strategy(SupervisionStrategy::OneForOne)
            })
            .map_err(|error| error.to_string())
            .and_then(|config| {
                actor
                    .supervise_deferred(config, move |turn| configure(turn, assignment.take()))
                    .map_err(|error| error.to_string())
            });
        // The assignment is dropped with the failed child, which closes the
        // caller's line and fails its future.
        match started {
            Ok(child) => actor.model.open.push(OpenTurn {
                child,
                turn_id,
                above,
                line,
            }),
            Err(error) => tracing::error!(%error, "could not start a turn"),
        }
    });

    turns.mutate_on_sync::<CancelTurn>(|actor, ctx| {
        actor.model.cancel(&ctx.message().turn_id);
    });

    turns.mutate_on::<ChildTerminated>(|actor, ctx| {
        let stopped = &ctx.message().child_id;
        actor.model.open.retain(|turn| turn.child.ern() != stopped);
        if actor.model.child_stopped() {
            release_and_report(actor.handle(), &ctx.message().child_id);
        }
        pay_owed(actor);
        let (none_open, quiet) = (answer_when_none_open(actor), answer_when_quiet(actor));
        Reply::pending(async move {
            none_open.await;
            quiet.await;
        })
    });

    turns.mutate_on_sync::<TellWhenSettled>(|actor, ctx| {
        let TellWhenSettled { turn_id, to } = ctx.message().clone();
        let to = to.create_envelope(None);
        actor.model.owed.push(Owed { turn_id, to });
        pay_owed(actor);
    });

    turns.mutate_on_sync::<WhenSettled>(|actor, ctx| {
        let turn_id = ctx.message().turn_id.clone();
        let to = ctx.reply_envelope();
        actor.model.owed.push(Owed { turn_id, to });
        pay_owed(actor);
    });

    turns.mutate_on::<WhenNoTurns>(|actor, ctx| {
        actor.model.waiting_for_none.push(ctx.reply_envelope());
        answer_when_none_open(actor)
    });

    turns.mutate_on::<Released>(|actor, _ctx| {
        actor.model.released();
        answer_when_quiet(actor)
    });

    turns.mutate_on::<Quiesce>(|actor, ctx| {
        actor.model.close();
        actor.model.asked.push(ctx.reply_envelope());
        answer_when_quiet(actor)
    });

    // Its turns stop before it does, and what each says on stopping can
    // find the mailbox closed. So whoever is still owed word gets it here.
    turns.after_stop(|actor| say_settled(actor.model.owed.clone()));

    #[cfg(test)]
    turns.mutate_on_sync::<tests::Crash>(|actor, _| {
        // Off the mailbox, through which a child is said to be running.
        for turn in &actor.model.open {
            let mut child = turn.child.clone();
            actor.handle().tracker().spawn(async move {
                if let Ok(turn) = child.wait_running().await {
                    turn.send(tests::Crash).await;
                }
            });
        }
    });

    // Before the supervisor starts, so no turn is ever handed to one that
    // would miss a cancel.
    turns.handle().subscribe::<CancelTurn>().await;
    (turns.start().await.into(), stopped)
}

/// Tells the actors whose turns have stopped that they have.
///
/// Off the mailbox: an application's actor may be slow to take a message,
/// and the turns of every other one are run from here.
fn pay_owed(actor: &mut ManagedActor<Started, Turns, Supervising>) {
    let settled = actor.model.take_settled();
    if !settled.is_empty() {
        actor.handle().tracker().spawn(say_settled(settled));
    }
}

/// Tells everyone who asked that no turn is open, once none is.
fn answer_when_none_open(
    actor: &mut ManagedActor<Started, Turns, Supervising>,
) -> BoxFuture<'static, ()> {
    let waiting = actor.model.take_waiters_when_none_open();
    Reply::pending(async move {
        for waiter in waiting {
            waiter.send(NoTurns).await;
        }
    })
}

/// Tells everyone who asked that the supervisor is quiet, once it is.
fn answer_when_quiet(
    actor: &mut ManagedActor<Started, Turns, Supervising>,
) -> BoxFuture<'static, ()> {
    let asked = actor.model.take_askers_when_quiet();
    Reply::pending(async move {
        for asker in asked {
            asker.send(Quiet).await;
        }
    })
}

/// Forgets a stopped turn and tells the supervisor when that is done, so it
/// knows what is still on its way to its own mailbox.
fn release_and_report(supervisor: &ActorHandle, child: &Ern) {
    let (handle, child) = (supervisor.clone(), child.clone());
    // Releasing waits on the supervisor's mailbox, so it cannot happen in the
    // handler that asked for it.
    supervisor.tracker().spawn(async move {
        if let Err(error) = handle.release(&child).await {
            tracing::debug!(%child, %error, "a stopped actor was not released");
        }
        tell::while_running(&handle, Released).await;
    });
}

/// Forgets a tool call that has stopped, whose record the turn would
/// otherwise keep.
///
/// Not once the turn is ending: its records go with it, and a request to
/// drop one would find its mailbox closed. [`Run::stop_work`] ends the
/// requests that are still on their way then, for the same reason.
fn forget(actor: &mut ManagedActor<Started, Turn, Supervising>, call: &Ern) {
    let turn = actor.handle().clone();
    let Some(run) = actor.model.run.as_mut().filter(|run| !run.is_closing()) else {
        return;
    };
    run.releasing.retain(|release| !release.is_finished());
    let (handle, call) = (turn.clone(), call.clone());
    // Releasing waits on the turn's mailbox, so it cannot happen in the
    // handler that asked for it.
    run.releasing.push(turn.tracker().spawn(async move {
        if let Err(error) = handle.release(&call).await {
            tracing::debug!(%call, %error, "a stopped tool call was not released");
        }
    }));
}

/// Hands a turn to the supervisor.
pub(super) async fn start_turn(
    turns: &ActorHandle,
    prompt: PromptBuilder,
    line: Line,
) -> Result<(), ActonAIError> {
    let turn_id = prompt.turn_id.clone().unwrap_or_default();
    let delegated_by = prompt.origin.delegation.as_ref();
    let delegated_by = delegated_by.map(|delegation| delegation.by.clone());
    turns
        .create_envelope(None)
        .try_send(StartTurn {
            turn_id,
            delegated_by,
            line: line.clone(),
            assignment: Parcel::new(Assignment {
                prompt: Box::new(prompt),
                line,
                log: tracing::Span::current(),
            }),
        })
        .await
        .map_err(|_| ActonAIError::runtime_shutdown())
}

/// One turn, from its first request to its answer.
#[derive(Default)]
struct Turn {
    assignment: Option<Assignment>,
    run: Option<Run>,
}

impl std::fmt::Debug for Turn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Turn")
            .field("stage", &self.run.as_ref().map(|run| run.stage.name()))
            .finish_non_exhaustive()
    }
}

/// Starts the assigned turn.
#[acton_message]
struct Begin;

/// The caller dropped the future it was waiting on.
#[acton_message]
struct CallerLeft;

/// The work of step `step` is done.
#[acton_message]
struct Reported {
    step: u64,
    report: Parcel<Report>,
}

/// The turn has waited long enough for its tool calls to stop.
#[acton_message]
struct WaitedForCalls;

/// Nobody answered the question of step `step` in time, or could.
#[acton_message]
struct NothingAdded {
    step: u64,
}

/// The pause of step `step` is over.
#[acton_message]
struct Rested {
    step: u64,
}

enum Report {
    Claimed(Result<(), ActonAIError>),
    Prepared(Result<Prepared, ActonAIError>),
    Performed(Box<TurnDriver>, Done),
    Panicked(PanicPayload),
}

/// What a tool call had to say, by its position in the round.
enum News {
    Admitted {
        position: usize,
    },
    Finished {
        position: usize,
        outcome: ToolOutcome,
        executed: ExecutedToolCall,
    },
    Panicked(PanicPayload),
}

/// What a turn turned out to need once its checkpoint was read.
pub(super) enum Prepared {
    /// It had already finished, and this is its answer.
    Replayed(Box<Answer>),
    Ready(Box<TurnMachine>, Box<TurnDriver>),
}

enum Stage {
    /// Taking the checkpoint claim.
    ///
    /// The one step that is never cut short: an abandoned claim may still be
    /// granted, and then nobody would release it.
    Claiming {
        prompt: Box<PromptBuilder>,
        abandoned: bool,
    },
    /// Resolving providers and reading the checkpoint.
    Preparing,
    Running(Box<TurnMachine>),
    /// Waiting before a request is sent again.
    Resting(Box<TurnMachine>, Box<TurnDriver>),
    /// Waiting a moment to hear what the person has said meanwhile.
    Asking(Box<TurnMachine>, Box<TurnDriver>),
    /// Waiting for one of the tool calls to report.
    Calling(Box<TurnMachine>, Box<TurnDriver>),
    Closing,
}

impl Stage {
    fn name(&self) -> &'static str {
        match self {
            Self::Claiming { .. } => "claiming",
            Self::Preparing => "preparing",
            Self::Running(_) => "running",
            Self::Resting(..) => "resting",
            Self::Asking(..) => "asking",
            Self::Calling(..) => "calling",
            Self::Closing => "closing",
        }
    }
}

/// What the current step is waiting for.
enum Pending {
    Work(runtime::task::JoinHandle<()>),
    Pause(ScheduledSend),
}

impl Pending {
    fn stop(&self) {
        match self {
            Self::Work(task) => task.abort(),
            Self::Pause(timer) => timer.cancel(),
        }
    }
}

/// A tool call that has not finished.
struct OpenCall {
    /// Tells this call from every other the turn has made.
    number: u64,
    /// Where it stands in its round.
    position: usize,
    call: tool_call::Call,
}

/// A turn that has announced itself, and so owes the world a finish.
struct Run {
    identity: Identity,
    stage: Stage,
    /// Whether this turn holds its checkpoint's claim.
    claimed: bool,
    totals: Totals,
    /// Numbers each step, so a report from one that was cut short is ignored.
    step: u64,
    pending: Option<Pending>,
    /// How many times the turn has asked whether there is anything to add.
    asks: u64,
    /// The tool calls being made, and how many there have been.
    calls: Vec<OpenCall>,
    called: u64,
    /// How many of their actors have not stopped yet.
    running: usize,
    /// What calls reported while the turn was busy, oldest first.
    news: VecDeque<News>,
    /// How many times each tool has been called, for the caps of the tool
    /// policy. Kept here for this turn and for every turn delegated below
    /// it: each call claims its place by message before its gate decides.
    counts: TurnCounts,
    /// The calls the person has declined in this turn or a turn
    /// delegated below it. The same call is refused again without asking.
    /// Gone with the run, so the person's next message starts afresh.
    refusals: TurnRefusals,
    /// Stopped tool calls whose records are being forgotten.
    releasing: Vec<runtime::task::JoinHandle<()>>,
    /// Watches for the caller hanging up.
    caller: runtime::task::JoinHandle<()>,
    /// Set by whichever comes first of an ending and a shutdown.
    closing: AtomicBool,
    /// Everything the turn owed is settled, and its caller has been told.
    closed: bool,
    /// The actor has been told to stop. Once only: a second word could find
    /// its mailbox closed.
    leaving: bool,
}

impl Run {
    /// Claims the right to end the turn, and stops whatever it was doing.
    /// Returns `false` when the turn is already ending.
    fn start_closing(&self) -> bool {
        if self.closing.swap(true, Ordering::SeqCst) {
            return false;
        }
        self.stop_work();
        true
    }

    fn stop_work(&self) {
        if let Some(pending) = &self.pending {
            pending.stop();
        }
        for open in &self.calls {
            open.call.stop();
        }
        for release in &self.releasing {
            release.abort();
        }
        self.caller.abort();
    }

    fn is_closing(&self) -> bool {
        self.closing.load(Ordering::SeqCst)
    }
}

/// A turn torn down with its actor leaves no work behind it.
impl Drop for Run {
    fn drop(&mut self) {
        self.stop_work();
    }
}

/// What the turn has spent so far.
#[derive(Debug, Clone, Copy, Default)]
struct Totals {
    /// Requests sent, including any that failed.
    rounds: usize,
    usage: Usage,
}

/// How a turn ended.
enum Ending {
    Answered(Box<Answer>),
    Failed(ActonAIError),
    /// The caller stopped waiting.
    Interrupted,
    Panicked(PanicPayload),
}

fn configure(turn: &mut ManagedActor<Idle, Turn, Supervising>, assignment: Option<Assignment>) {
    turn.model.assignment = assignment;

    turn.after_start(|actor| {
        let turn = actor.handle().clone();
        Reply::pending(async move { turn.send(Begin).await })
    });
    turn.mutate_on::<Begin>(|actor, _| match actor.model.assignment.take() {
        Some(assignment) => begin(actor, assignment),
        None => stop(actor),
    });
    turn.mutate_on_sync::<CallerLeft>(|actor, _| caller_left(actor));
    turn.mutate_on_sync::<Reported>(|actor, ctx| {
        let message = ctx.message();
        if awaits(actor, message.step) {
            if let Some(report) = message.report.take() {
                reported(actor, report);
                // Whatever that led to, calls may have reported meanwhile.
                catch_up(actor);
            }
        }
    });
    turn.mutate_on_sync::<Rested>(|actor, ctx| {
        if awaits(actor, ctx.message().step) {
            rested(actor);
        }
    });
    turn.mutate_on_sync::<Adding>(|actor, ctx| {
        let adding = ctx.message();
        if is_asking(actor, adding) {
            heard(actor, sendable(&adding.messages));
        }
    });
    turn.mutate_on_sync::<NothingAdded>(|actor, ctx| {
        if awaits(actor, ctx.message().step) {
            heard(actor, Vec::new());
        }
    });
    turn.mutate_on_sync::<ToolCallAdmitted>(|actor, ctx| {
        call_admitted(actor, ctx.message().number);
    });
    turn.mutate_on_sync::<ToolCallFinished>(|actor, ctx| {
        let message = ctx.message();
        if let Some(answer) = message.answer.take() {
            call_finished(actor, message.number, answer);
        }
    });
    turn.mutate_on::<Claim>(|actor, ctx| {
        let Some(run) = actor.model.run.as_mut() else {
            return Reply::ready();
        };
        // The call decides against what was used before it, and is counted
        // from now, so the next claim sees it whichever turn it comes from.
        let claim = ctx.message();
        let counts = run.counts.clone();
        run.counts.record(&claim.tool);
        let refused_before = run
            .refusals
            .refused(&claim.tool, &claim.arguments)
            .map(str::to_string);
        let call = ctx.reply_envelope();
        let claimed = Claimed {
            counts,
            refused_before,
        };
        Reply::pending(async move { call.send(claimed).await })
    });
    turn.mutate_on_sync::<Release>(|actor, ctx| {
        let Some(run) = actor.model.run.as_mut() else {
            return;
        };
        let release = ctx.message();
        run.counts.forget(&release.tool);
        if let Some((arguments, reason)) = &release.refused {
            run.refusals.record(&release.tool, arguments, reason);
        }
    });
    turn.mutate_on::<ChildTerminated>(|actor, ctx| {
        let child = &ctx.message().child_id;
        if let Some(run) = actor.model.run.as_mut() {
            run.running = run.running.saturating_sub(1);
        }
        forget(actor, child);
        lost(actor, child);
        stop_when_done(actor)
    });
    turn.mutate_on::<Closed>(|actor, _| {
        let turn = actor.handle().clone();
        if let Some(run) = actor.model.run.as_mut() {
            run.closed = true;
            if run.running > 0 {
                let timer = turn.send_after(WaitedForCalls, CALLS_WAIT);
                run.pending = Some(Pending::Pause(timer));
            }
        }
        stop_when_done(actor)
    });
    turn.mutate_on::<WaitedForCalls>(|actor, _| {
        if let Some(run) = actor.model.run.as_ref() {
            tracing::warn!(
                calls = run.running,
                "a turn is over and its tool calls have not stopped"
            );
        }
        leave(actor)
    });
    #[cfg(test)]
    turn.mutate_on::<tests::Crash>(|actor, _| {
        actor.model.run = None;
        stop(actor)
    });
    turn.before_stop(shut_down);
}

/// Ends a turn that the runtime is stopping, wherever it had got to.
fn shut_down(actor: &ManagedActor<Started, Turn, Supervising>) -> BoxFuture<'static, ()> {
    let Some(run) = actor.model.run.as_ref().filter(|run| run.start_closing()) else {
        return Reply::ready();
    };
    let ending = Ending::Failed(ActonAIError::runtime_shutdown());
    Box::pin(
        run.identity
            .clone()
            .close(ending, run.claimed, run.totals, None),
    )
}

/// Whether the actor is still waiting on step `step`.
fn awaits(actor: &ManagedActor<Started, Turn, Supervising>, step: u64) -> bool {
    actor
        .model
        .run
        .as_ref()
        .is_some_and(|run| run.step == step && !run.is_closing())
}

/// Ends an actor that has nothing left to do.
fn stop(actor: &ManagedActor<Started, Turn, Supervising>) -> BoxFuture<'static, ()> {
    let turn = actor.handle().clone();
    Reply::pending(async move { tell::while_running(&turn, SystemSignal::Terminate).await })
}

/// Ends a turn that has settled everything, once its tool calls have stopped.
///
/// A call answers the turn first and then stops itself. A turn that stopped in
/// between would take the call down with it, and the call's own word to stop
/// would find its mailbox closed.
///
/// The wait has an end, [`CALLS_WAIT`]. Whoever asked to hear that the turn
/// has settled, or that no turn is open, would otherwise wait for good on a
/// tool that never returns.
fn stop_when_done(actor: &mut ManagedActor<Started, Turn, Supervising>) -> BoxFuture<'static, ()> {
    let run = actor.model.run.as_ref();
    if run.is_some_and(|run| run.closed && run.running == 0) {
        return leave(actor);
    }
    Reply::ready()
}

/// Stops a turn that is over, unless it has been told to already.
fn leave(actor: &mut ManagedActor<Started, Turn, Supervising>) -> BoxFuture<'static, ()> {
    let Some(run) = actor.model.run.as_mut() else {
        return Reply::ready();
    };
    if std::mem::replace(&mut run.leaving, true) {
        return Reply::ready();
    }
    if let Some(pending) = run.pending.take() {
        pending.stop();
    }
    stop(actor)
}

/// Admits the turn and announces it, or refuses it.
fn begin(
    actor: &mut ManagedActor<Started, Turn, Supervising>,
    assignment: Assignment,
) -> BoxFuture<'static, ()> {
    let Assignment { prompt, line, log } = assignment;
    if line.is_closed() {
        // Gone before anything was announced, so there is nothing to undo.
        return stop(actor);
    }
    let admission = prompt.runtime.admission_state();
    let identity = Identity::of(&prompt, line, log);

    // Admission is checked before a provider is resolved and before anything
    // is sent. A refusal must cost nothing, or `pause` would be a way to
    // spend money slowly.
    //
    // A delegated turn is part of a turn that was admitted already. Pausing
    // lets running turns finish, and this is one of them finishing.
    if !admission.admits() && prompt.origin.delegation.is_none() {
        let turn = actor.handle().clone();
        return Reply::pending(async move {
            identity.refuse(admission).await;
            tell::while_running(&turn, SystemSignal::Terminate).await;
        });
    }

    let caller = {
        let (line, turn) = (identity.line.clone(), actor.handle().clone());
        let watch = async move {
            line.closed().await;
            tell::while_running(&turn, CallerLeft).await;
        };
        actor.handle().tracker().spawn(watch)
    };
    actor.model.run = Some(Run {
        identity: identity.clone(),
        stage: Stage::Claiming {
            prompt,
            abandoned: false,
        },
        claimed: false,
        totals: Totals::default(),
        step: 0,
        pending: None,
        asks: 0,
        calls: Vec::new(),
        called: 0,
        running: 0,
        news: VecDeque::new(),
        counts: TurnCounts::new(),
        refusals: TurnRefusals::default(),
        releasing: Vec::new(),
        caller,
        closing: AtomicBool::new(false),
        closed: false,
        leaving: false,
    });

    // The claim is the turn's exclusivity: a checkpoint ID has exactly one
    // live owner per process. It is taken before the record is read, so two
    // turns aiming at the same ID (a live turn and an operator's resume, or a
    // retry racing the resume_auto background task) can never both load the
    // same pending round and settle it twice.
    let checkpoint = identity.checkpoint.clone();
    launch(
        actor,
        async move { Report::Claimed(checkpoint.claim().await) },
    );

    // Awaited here, so nothing later in the turn can be announced before it.
    Reply::pending(async move {
        identity
            .broker
            .broadcast(TurnLifecycle::TurnStarted {
                turn_id: identity.audit.turn_id.clone(),
            })
            .await;
    })
}

/// Runs the next step's work off the mailbox.
fn launch(
    actor: &mut ManagedActor<Started, Turn, Supervising>,
    work: impl Future<Output = Report> + Send + 'static,
) {
    let turn = actor.handle().clone();
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    run.step += 1;
    let step = run.step;
    let task = turn.tracker().spawn(
        async move {
            // A panic here would otherwise end the task without a report and
            // leave the turn waiting forever.
            let report = AssertUnwindSafe(work)
                .catch_unwind()
                .await
                .unwrap_or_else(Report::Panicked);
            let report = Parcel::new(report);
            tell::while_running(&turn, Reported { step, report }).await;
        }
        .instrument(run.identity.log.clone()),
    );
    run.pending = Some(Pending::Work(task));
}

fn reported(actor: &mut ManagedActor<Started, Turn, Supervising>, report: Report) {
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    run.pending = None;

    // Checked before every step: the notice that the caller left may be right
    // behind this report, and the next step might spend money.
    let caller_left = run.identity.line.is_closed();

    match report {
        Report::Claimed(result) => {
            let stage = std::mem::replace(&mut run.stage, Stage::Preparing);
            let Stage::Claiming { prompt, abandoned } = stage else {
                return;
            };
            run.claimed = result.is_ok();
            match result {
                _ if abandoned || caller_left => close(actor, Ending::Interrupted, None),
                Ok(()) => {
                    let (span, line) = (run.identity.span.clone(), run.identity.line.clone());
                    let turn_id = run.identity.audit.turn_id.clone();
                    launch(actor, async move {
                        Report::Prepared(prompt.prepare(line, span, turn_id).await)
                    });
                }
                Err(error) => close(actor, Ending::Failed(error), None),
            }
        }
        Report::Panicked(payload) => close(actor, Ending::Panicked(payload), None),
        _ if caller_left => close(actor, Ending::Interrupted, None),
        Report::Prepared(Ok(Prepared::Replayed(answer))) => {
            close(actor, Ending::Answered(answer), None);
        }
        Report::Prepared(Ok(Prepared::Ready(machine, driver))) => {
            // Where a delegated turn starts when no turn above keeps the
            // counts for it.
            run.counts.clone_from(&driver.counts);
            advance(actor, machine, driver, Event::Started);
        }
        Report::Prepared(Err(error)) => close(actor, Ending::Failed(error), None),
        Report::Performed(driver, done) => {
            let stage = std::mem::replace(&mut run.stage, Stage::Closing);
            let Stage::Running(machine) = stage else {
                return;
            };
            match done {
                Done::Event(event) => advance(actor, machine, driver, *event),
                Done::Rest(delay) => rest(actor, machine, driver, delay),
                Done::Ask(asker) => ask(actor, machine, driver, &asker),
                Done::Call(position, step) => call(actor, machine, driver, position, *step),
                Done::Nothing => run.stage = Stage::Calling(machine, driver),
            }
        }
    }
}

/// Gives the machine an event and starts what it asks for.
fn advance(
    actor: &mut ManagedActor<Started, Turn, Supervising>,
    mut machine: Box<TurnMachine>,
    mut driver: Box<TurnDriver>,
    event: Event,
) {
    // A handler that panics is logged and forgotten, and the caller would
    // wait forever for an actor that has nothing left to react to.
    let step = catch_unwind(AssertUnwindSafe(|| machine.step(event)));
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    run.totals = Totals {
        rounds: machine.dispatches(),
        usage: machine.usage(),
    };
    let step = match step {
        Ok(step) => step,
        Err(payload) => return close(actor, Ending::Panicked(payload), None),
    };

    let notices = step.notices;
    match step.next {
        Next::Perform(command) => {
            run.stage = Stage::Running(machine);
            launch(actor, async move {
                driver.publish(notices).await;
                let done = driver.perform(command).await;
                Report::Performed(driver, done)
            });
        }
        Next::Wait if notices.is_empty() => run.stage = Stage::Calling(machine, driver),
        Next::Wait => {
            run.stage = Stage::Running(machine);
            launch(actor, async move {
                driver.publish(notices).await;
                Report::Performed(driver, Done::Nothing)
            });
        }
        Next::Finish(result) => {
            let ending = match result {
                Ok(completion) => {
                    let Completion {
                        response,
                        structured_output,
                    } = *completion;
                    // The id every lifecycle event of this turn carried, so
                    // the response can be matched against events seen while
                    // it ran.
                    let response = response.with_turn_id(run.identity.audit.turn_id.clone());
                    Ending::Answered(Box::new((response, structured_output)))
                }
                Err(error) => Ending::Failed(error),
            };
            close(actor, ending, Some((driver, notices)));
        }
    }
}

/// Waits out a retry delay on a timer rather than on a task.
fn rest(
    actor: &mut ManagedActor<Started, Turn, Supervising>,
    machine: Box<TurnMachine>,
    driver: Box<TurnDriver>,
    delay: Duration,
) {
    let turn = actor.handle().clone();
    if let Some(run) = actor.model.run.as_mut() {
        run.stage = Stage::Resting(machine, driver);
        run.step += 1;
        let timer = turn.send_after(Rested { step: run.step }, delay);
        run.pending = Some(Pending::Pause(timer));
    }
}

fn rested(actor: &mut ManagedActor<Started, Turn, Supervising>) {
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    run.pending = None;
    if let Stage::Resting(machine, driver) = std::mem::replace(&mut run.stage, Stage::Closing) {
        advance(actor, machine, driver, Event::BackoffElapsed);
    }
}

/// Asks whether the person has said anything meanwhile, and gives the answer
/// a moment to come.
///
/// The wait is a stage of the turn with a timer, like a rest, so a cancel is
/// heard at once.
fn ask(
    actor: &mut ManagedActor<Started, Turn, Supervising>,
    machine: Box<TurnMachine>,
    driver: Box<TurnDriver>,
    asker: &Asker,
) {
    let turn = actor.handle().clone();
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    run.stage = Stage::Asking(machine, driver);
    run.step += 1;
    run.asks += 1;
    let nothing = NothingAdded { step: run.step };
    let timer = turn.send_after(nothing.clone(), ANSWER_WAIT);
    run.pending = Some(Pending::Pause(timer));

    let question = AnythingToAdd::new(run.identity.audit.turn_id.clone(), run.asks);
    let asker = asker.current();
    // Off the mailbox: the asker may be slow to take a message.
    turn.clone().tracker().spawn(async move {
        let asked = match &asker {
            Some(asker) => {
                let question_to = turn.create_envelope(Some(asker.reply_address()));
                question_to.try_send(question).await.is_ok()
            }
            None => false,
        };
        if !asked {
            tell::while_running(&turn, nothing).await;
        }
    });
}

/// Whether the turn is waiting for this answer, and not for a later one.
fn is_asking(actor: &ManagedActor<Started, Turn, Supervising>, adding: &Adding) -> bool {
    actor.model.run.as_ref().is_some_and(|run| {
        matches!(run.stage, Stage::Asking(..))
            && run.asks == adding.ask
            && run.identity.audit.turn_id == adding.turn_id
            && !run.is_closing()
    })
}

/// The messages up to the first with a picture no provider can be sent. In
/// the turn it would fail every request from there on. Left where it is, it
/// is refused with the reason when it is sent as a message of its own.
fn sendable(messages: &[Addition]) -> Vec<Addition> {
    messages
        .iter()
        .take_while(|message| {
            let mut images = message.content.images();
            images.all(|image| image.validate().is_ok())
        })
        .cloned()
        .collect()
}

/// Goes on with what the person said, if anything.
fn heard(actor: &mut ManagedActor<Started, Turn, Supervising>, messages: Vec<Addition>) {
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    if !messages.is_empty() {
        // They have spoken. What they said no to may be asked about again,
        // as after any message: "all right, do it" has to work.
        run.refusals = TurnRefusals::default();
    }
    if let Some(Pending::Pause(timer)) = run.pending.take() {
        timer.cancel();
    }
    if let Stage::Asking(machine, driver) = std::mem::replace(&mut run.stage, Stage::Closing) {
        advance(actor, machine, driver, Event::Heard(messages));
    }
}

/// Starts a tool call as a child of this turn.
fn call(
    actor: &mut ManagedActor<Started, Turn, Supervising>,
    machine: Box<TurnMachine>,
    driver: Box<TurnDriver>,
    position: usize,
    mut step: ToolStep,
) {
    // The turn at the top of the delegations keeps the counts, and this one
    // does when nothing delegated it.
    let above = step.origin.delegation.as_ref();
    step.keeper = match above {
        Some(above) => above.keeper.clone(),
        None => None,
    }
    .or_else(|| Some(actor.handle().clone()));
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    run.stage = Stage::Calling(machine, driver);
    run.called += 1;
    let (number, log) = (run.called, run.identity.log.clone());
    match tool_call::start(actor, number, step, log) {
        Ok(call) => {
            if let Some(run) = actor.model.run.as_mut() {
                run.running += 1;
                run.calls.push(OpenCall {
                    number,
                    position,
                    call,
                });
            }
        }
        Err(error) => {
            let error = format!("could not start a tool call: {error}");
            close(
                actor,
                Ending::Failed(ActonAIError::prompt_failed(error)),
                None,
            );
        }
    }
}

fn call_admitted(actor: &mut ManagedActor<Started, Turn, Supervising>, number: u64) {
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    if let Some(open) = run.calls.iter().find(|open| open.number == number) {
        run.news.push_back(News::Admitted {
            position: open.position,
        });
        catch_up(actor);
    }
}

fn call_finished(
    actor: &mut ManagedActor<Started, Turn, Supervising>,
    number: u64,
    answer: CallAnswer,
) {
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    let Some(index) = run.calls.iter().position(|open| open.number == number) else {
        return;
    };
    let position = run.calls.swap_remove(index).position;
    run.news.push_back(match answer {
        CallAnswer::Finished { outcome, executed } => News::Finished {
            position,
            outcome,
            executed,
        },
        CallAnswer::Panicked(payload) => News::Panicked(payload),
    });
    catch_up(actor);
}

/// Works through what the tool calls reported, until the turn is busy again.
fn catch_up(actor: &mut ManagedActor<Started, Turn, Supervising>) {
    while let Some(run) = actor.model.run.as_mut().filter(|run| !run.is_closing()) {
        if !matches!(run.stage, Stage::Calling(..)) {
            return;
        }
        let Some(news) = run.news.pop_front() else {
            return;
        };
        if run.identity.line.is_closed() {
            return close(actor, Ending::Interrupted, None);
        }
        let Stage::Calling(machine, driver) = std::mem::replace(&mut run.stage, Stage::Closing)
        else {
            return;
        };
        let event = match news {
            News::Admitted { position } => Event::ToolAdmitted { position },
            News::Finished {
                position,
                outcome,
                executed,
            } => Event::ToolFinished {
                position,
                outcome,
                executed,
            },
            News::Panicked(payload) => return close(actor, Ending::Panicked(payload), None),
        };
        advance(actor, machine, driver, event);
    }
}

/// Fails the turn if `child` is a call that has not finished.
///
/// Whether the tool ran is unknown, so the model cannot be told either way. A
/// checkpointed turn can still be resumed, and settles the call then.
fn lost(actor: &mut ManagedActor<Started, Turn, Supervising>, child: &Ern) {
    let unfinished = actor
        .model
        .run
        .as_ref()
        .is_some_and(|run| run.calls.iter().any(|open| open.call.child == *child));
    if unfinished {
        let error = ActonAIError::prompt_failed("a tool call stopped without answering");
        close(actor, Ending::Failed(error), None);
    }
}

fn caller_left(actor: &mut ManagedActor<Started, Turn, Supervising>) {
    match actor.model.run.as_mut().map(|run| &mut run.stage) {
        Some(Stage::Claiming { abandoned, .. }) => *abandoned = true,
        _ => close(actor, Ending::Interrupted, None),
    }
}

/// Ends the turn, then the actor. Does nothing if the turn is already ending.
fn close(
    actor: &mut ManagedActor<Started, Turn, Supervising>,
    ending: Ending,
    last: Option<(Box<TurnDriver>, Vec<Notice>)>,
) {
    let turn = actor.handle().clone();
    let Some(run) = actor.model.run.as_mut().filter(|run| run.start_closing()) else {
        return;
    };
    run.pending = None;
    run.stage = Stage::Closing;
    let log = run.identity.log.clone();
    let closing = run
        .identity
        .clone()
        .close(ending, run.claimed, run.totals, last);
    turn.tracker().spawn(
        async move {
            if AssertUnwindSafe(closing).catch_unwind().await.is_err() {
                tracing::error!("a turn panicked while finishing");
            }
            tell::while_running(&turn, Closed).await;
        }
        .instrument(log),
    );
}

/// What a turn needs to account for itself, whatever became of its work.
#[derive(Clone)]
struct Identity {
    broker: BrokerRef,
    audit: TurnAuditContext,
    span: TurnSpan,
    checkpoint: CheckpointSink,
    line: Line,
    log: tracing::Span,
}

impl Identity {
    fn of(prompt: &PromptBuilder, line: Line, log: tracing::Span) -> Self {
        let runtime = &prompt.runtime;
        let provider = prompt
            .provider_name
            .clone()
            .unwrap_or_else(|| runtime.default_provider_name().to_string());
        Self {
            broker: runtime.runtime().broker(),
            span: TurnSpan::start(&provider, prompt.structured.is_some()),
            audit: TurnAuditContext {
                audit: runtime
                    .audit()
                    .map(|(handle, config)| (handle.clone(), config.clone())),
                time: runtime.time_source().clone(),
                correlation_id: CorrelationId::new(),
                conversation_id: prompt.conversation_id.clone(),
                // The caller's id when one was supplied, so an embedder that
                // announced the turn to its own client beforehand sees that
                // exact id on every event.
                turn_id: prompt.turn_id.clone().unwrap_or_default(),
                prompt_size_bytes: content_bytes(turn_content(
                    prompt.conversation_history.as_deref(),
                    &prompt.user_content,
                )),
                model: runtime
                    .provider_model(&provider)
                    .unwrap_or_default()
                    .to_string(),
                provider,
                context_sources: prompt.context_sources.clone(),
                origin: prompt.origin.clone(),
            },
            checkpoint: prompt.checkpoint.clone(),
            line,
            log,
        }
    }

    async fn refuse(&self, admission: AdmissionState) {
        let error = ActonAIError::turns_not_admitted(admission);
        let outcome = TurnAuditOutcome::Refused {
            decision: admission.as_str().to_string(),
            reason: error.to_string(),
        };
        self.audit.record(outcome, 0, Usage::default()).await;
        self.broker
            .broadcast(TurnLifecycle::TurnRefused {
                turn_id: self.audit.turn_id.clone(),
                reason: error.to_string(),
            })
            .await;
        self.line.finish(Err(error));
    }

    /// Settles everything the turn opened, then tells the caller.
    ///
    /// The caller hears last, so by the time it has an answer the checkpoint
    /// is free, the audit entry is written, and the finish is announced.
    async fn close(
        self,
        ending: Ending,
        claimed: bool,
        totals: Totals,
        last: Option<(Box<TurnDriver>, Vec<Notice>)>,
    ) {
        if let Some((driver, notices)) = last {
            driver.publish(notices).await;
        }

        // A refused claim belongs to the turn that holds it, so neither the
        // record nor the claim is touched then.
        if claimed {
            // The record stays exactly as it was, so it is still resumable.
            // Only its status changes, which lets an operator list the turns
            // that fell over separately from the ones still running. Failing
            // to record that must not replace the caller's real error.
            if matches!(ending, Ending::Failed(_)) {
                if let Err(error) = self.checkpoint.mark_failed().await {
                    tracing::warn!(%error, "could not mark the turn's checkpoint failed");
                }
            }
            self.checkpoint.release().await;
        }

        let (outcome, audited, label, size) = match &ending {
            Ending::Answered(answer) => (
                TurnOutcome::Completed,
                TurnAuditOutcome::Completed,
                metrics::OUTCOME_OK,
                byte_count(&answer.0.text),
            ),
            Ending::Failed(error) => (
                TurnOutcome::Failed,
                TurnAuditOutcome::Failed,
                outcome_for(error),
                0,
            ),
            Ending::Interrupted | Ending::Panicked(_) => (
                TurnOutcome::Interrupted,
                TurnAuditOutcome::Interrupted,
                metrics::OUTCOME_INTERRUPTED,
                0,
            ),
        };
        self.audit.record(audited, size, totals.usage).await;
        self.broker
            .broadcast(TurnLifecycle::TurnFinished {
                turn_id: self.audit.turn_id.clone(),
                outcome,
            })
            .await;
        self.span.finish(totals.rounds, &totals.usage, label);

        match ending {
            Ending::Answered(answer) => self.line.finish(Ok(*answer)),
            Ending::Failed(error) => self.line.finish(Err(error)),
            // Nobody is listening.
            Ending::Interrupted => {}
            Ending::Panicked(payload) => self.line.panicked(payload),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;

    #[test]
    fn only_a_wait_that_ran_out_says_work_is_still_open() {
        let ran_out: Result<NoTurns, AskError> = Err(AskError::TimedOut {
            after: Duration::from_secs(45),
        });
        assert!(
            !nothing_left_open(&ran_out),
            "a question still unanswered when the wait ends means work is open"
        );

        assert!(nothing_left_open(&Ok(NoTurns)));
        // An actor that has stopped has nothing open, however the question
        // to it failed.
        for stopped in [
            AskError::Undeliverable,
            AskError::Cancelled,
            AskError::NoReply,
        ] {
            let answer: Result<NoTurns, AskError> = Err(stopped.clone());
            assert!(nothing_left_open(&answer), "{stopped:?}");
        }
    }

    /// Has the actor of every open turn go without a word: it loses what it
    /// needs to account for the turn, and stops. A handler that panics does
    /// not end an actor, so this stands in for whatever would.
    #[acton_message]
    pub(super) struct Crash;

    /// What an application's actor is sent about the end of a turn.
    #[acton_actor]
    struct Told {
        log: Option<tokio::sync::mpsc::UnboundedSender<&'static str>>,
    }

    /// Nothing in the turn is left to say how it went, so whoever waits for
    /// it depends on the supervisor.
    #[tokio::test]
    async fn a_turn_whose_actor_crashed_ends_and_settles_once() {
        // Accepts the connection and never answers, so the turn is waiting.
        let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", silent.local_addr().unwrap());
        let ai = crate::facade::ActonAI::builder()
            .app_name("crashed-turn")
            .provider(crate::llm::ProviderConfig::openai_compatible(url, "m"))
            .launch()
            .await
            .unwrap();
        let (log, mut told) = tokio::sync::mpsc::unbounded_channel();
        let mut actor = ai.runtime().clone().new_actor::<Told>();
        actor.model.log = Some(log);
        actor.mutate_on_sync::<crate::conversation::TurnEnded>(|actor, ctx| {
            assert!(ctx.message().result.is_err());
            let _ = actor.model.log.as_ref().map(|log| log.send("ended"));
        });
        actor.mutate_on_sync::<TurnSettled>(|actor, _| {
            let _ = actor.model.log.as_ref().map(|log| log.send("settled"));
        });
        let session = actor.start().await;

        let prompt = ai.prompt("Hello?").report_to(&session).start();
        prompt.await.unwrap();
        silent.accept().await.unwrap();
        ai.inner.turns.send(Crash).await;

        let patience = Duration::from_secs(20);
        for expected in ["ended", "settled"] {
            let heard = tokio::time::timeout(patience, told.recv()).await;
            assert_eq!(heard.expect("told in time"), Some(expected));
        }
        let more = tokio::time::timeout(Duration::from_millis(300), told.recv()).await;
        assert!(more.is_err(), "told once: {more:?}");
        ai.shutdown().await.unwrap();
    }

    #[test]
    fn a_supervisor_is_not_quiet_until_it_is_asked_to_be() {
        let mut turns = Turns::default();
        assert!(!turns.quiet(), "a running supervisor keeps tidying up");

        turns.close();

        assert!(turns.quiet());
    }

    #[test]
    fn a_supervisor_with_a_release_in_flight_is_quiet_when_it_lands() {
        let mut turns = Turns::default();
        assert!(turns.child_stopped(), "a stopped turn is forgotten");

        turns.close();
        assert!(!turns.quiet(), "the release is still on its way here");

        turns.released();
        assert!(turns.quiet());
    }

    #[test]
    fn a_child_that_stops_during_shutdown_is_left_alone() {
        let mut turns = Turns::default();
        turns.close();

        assert!(
            !turns.child_stopped(),
            "nothing new is sent to a mailbox that is about to close"
        );
        assert!(turns.quiet());
    }

    /// A child that stopped a moment ago, as the framework reports it.
    fn stopped_child() -> ChildTerminated {
        ChildTerminated::new(
            Ern::with_root("turn-gone").expect("a name"),
            TerminationReason::Normal,
            RestartPolicy::Temporary,
        )
    }

    #[tokio::test]
    async fn an_idle_supervisor_goes_quiet_at_once() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("launch");
        let (turns, _) = start_turns(&mut runtime).await;

        assert!(turns.ask(Quiesce).await.is_ok(), "the supervisor answers");
        runtime.shutdown_all().await.expect("shutdown");
    }

    /// Two handles to one runtime can shut it down at the same moment. The
    /// second to ask used to take the first one's place, and the first then
    /// waited for an answer that never came.
    #[tokio::test]
    async fn everyone_who_asks_for_quiet_is_answered() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("launch");
        let (turns, _) = start_turns(&mut runtime).await;

        // A release is in flight, so neither is answered on the spot: both
        // are waiting when it lands.
        turns.send(stopped_child()).await;
        let (first, second, third) =
            tokio::join!(turns.ask(Quiesce), turns.ask(Quiesce), turns.ask(Quiesce));
        assert!(first.is_ok() && second.is_ok() && third.is_ok());

        runtime.shutdown_all().await.expect("shutdown");
    }

    #[tokio::test]
    async fn the_supervisor_goes_quiet_only_after_a_release_in_flight_lands() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("launch");
        let (turns, _) = start_turns(&mut runtime).await;

        // The child's stop is handled first, so its release is in flight
        // when the supervisor is asked to go quiet. The answer waits for it.
        turns.send(stopped_child()).await;
        assert!(turns.ask(Quiesce).await.is_ok(), "the supervisor answers");

        runtime.shutdown_all().await.expect("shutdown");
    }

    #[tokio::test]
    async fn asking_a_stopped_supervisor_does_not_wait() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("launch");
        let (turns, _) = start_turns(&mut runtime).await;
        runtime.shutdown_all().await.expect("shutdown");

        quiesce(&turns).await;
    }
}
