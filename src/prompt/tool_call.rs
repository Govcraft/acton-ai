//! One tool call, as an actor.
//!
//! A [`Turn`](super::turn) starts a [`ToolCaller`] for each call the model
//! makes and gets exactly one [`ToolCallFinished`] back, after a
//! [`ToolCallAdmitted`] if the call was let through. In between, the call
//! decides whether it may run, runs, and writes down what happened. Each of
//! those is work done off the mailbox, so the actor can react while a tool or
//! an approval hook takes its time.
//!
//! ```text
//! Begin ─→ Deciding ─→ Running ─→ Settling ─→ ToolCallFinished ─→ stopped
//!             │           │          ↑
//!             └───────────┴──────────┘
//!          refused     returned, panicked, overdue
//! ```
//!
//! A call whose turn has ended is cut short and answers nobody.

use super::caller::{Line, PanicPayload};
use super::turn::Parcel;
use super::{Delegation, Origin, ToolExecutorFn};
use crate::agent::{task_result, CancelTask, Delegate as AgentDelegate, RunTask, TaskAnswer};
use crate::audit::{AuditConfig, AuditDecision, AuditOutcome};
use crate::messages::{LLMStreamToolResult, ToolCall, TurnLifecycle};
use crate::policy::{Decider, DenialReason, GateOutcome, ToolPolicy, TurnCounts};
use crate::stream::ExecutedToolCall;
use crate::telemetry::metrics;
use crate::telemetry::spans::{ToolSpan, TurnSpan};
use crate::tell;
use crate::tools::{MayChange, PersonSaid, ToolError};
use crate::types::{ConversationId, CorrelationId, TaskId, TurnId};
use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use futures::FutureExt;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, watch};
use tracing::Instrument;

/// Longest preview of a result or an error, in characters.
const SUMMARY_LIMIT: usize = 200;

/// A tool call got past its gate, and its tool is about to run.
///
/// Counts toward the caps of the tool policy from here on, and lets the turn
/// start a call that may overlap with this one.
#[acton_message]
pub(super) struct ToolCallAdmitted {
    /// The turn's own number for this call.
    pub(super) number: u64,
}

/// A call asks the turn that keeps the counts for a place under the caps of
/// the tool policy.
///
/// One turn keeps the counts for itself and for every turn delegated below
/// it, so calls that run side by side in different turns are still held to
/// one cap. The place is taken from here on. A call that does not run gives
/// it back with a [`Release`].
#[acton_message]
pub(super) struct Claim {
    pub(super) tool: String,
    /// What the model proposed, so the turn can say whether an approval
    /// hook has already refused this very call.
    pub(super) arguments: serde_json::Value,
}

/// The answer to a [`Claim`]: what had been used before it.
#[acton_message]
pub(super) struct Claimed {
    pub(super) counts: TurnCounts,
    /// What the person was told when they declined this very call earlier
    /// in the turn. They are not asked again.
    pub(super) refused_before: Option<String>,
}

/// A call that claimed a place did not run its tool.
#[acton_message]
pub(super) struct Release {
    pub(super) tool: String,
    /// Set when the person declined the call and said nothing more: what the
    /// model proposed and what it was told. The turn keeps it until it ends,
    /// and refuses the same call again without asking.
    pub(super) refused: Option<(serde_json::Value, String)>,
}

/// From a turn this call delegated: one of its tools started or stopped
/// waiting on an approval hook, or one of its requests for room under a cap.
///
/// A person may be the one deciding, and the room is taken by the work of
/// others, so neither wait counts toward the time the task is given.
#[acton_message]
pub(super) struct Deliberating {
    pub(super) waiting: bool,
}

/// What a tool call tells the turn that asked for it.
#[acton_message]
pub(super) struct ToolCallFinished {
    /// The turn's own number for this call.
    pub(super) number: u64,
    pub(super) answer: Parcel<Answer>,
}

pub(super) enum Answer {
    Finished {
        outcome: ToolOutcome,
        executed: ExecutedToolCall,
    },
    /// The tool or the approval hook panicked.
    Panicked(PanicPayload),
}

/// The turn's hold on a call it started.
pub(super) struct Call {
    pub(super) child: Ern,
    /// Any change, or its loss, stops the call.
    ///
    /// A message would not do: the call may still be starting, and then its
    /// turn has no handle to send one to.
    leash: watch::Sender<()>,
}

impl Call {
    /// Cuts the call short, wherever it has got to.
    pub(super) fn stop(&self) {
        self.leash.send_replace(());
    }
}

struct Assignment {
    step: ToolStep,
    recipient: Recipient,
    number: u64,
    leash: watch::Receiver<()>,
    log: tracing::Span,
}

/// A hosted turn can overlap admitted calls. A portable turn waits for the
/// final outcome of its single delegated call before considering another.
#[derive(Clone)]
enum Recipient {
    Turn(ActorHandle),
    Portable(Parcel<oneshot::Sender<Answer>>),
}

#[acton_message]
pub(super) struct Delegate(Parcel<Assignment>);

/// Use the same supervised tool actor for a command originating on a device.
/// Dropping the waiting future releases its hold on the call.
pub(super) async fn delegate(
    turns: &ActorHandle,
    step: ToolStep,
) -> Result<Answer, crate::error::ActonAIError> {
    let (leash, held) = watch::channel(());
    let (send, answer) = oneshot::channel();
    let assignment = Assignment {
        step,
        recipient: Recipient::Portable(Parcel::new(send)),
        number: 0,
        leash: held,
        log: tracing::Span::current(),
    };
    turns
        .create_envelope(None)
        .try_send(Delegate(Parcel::new(assignment)))
        .await
        .map_err(|_| crate::error::ActonAIError::runtime_shutdown())?;
    let result = answer.await.map_err(|_| {
        crate::error::ActonAIError::prompt_failed("the delegated tool stopped without a result")
    });
    drop(leash);
    result
}

pub(super) fn start_delegated<T: Default + Send + std::fmt::Debug + 'static>(
    supervisor: &mut ManagedActor<Started, T, Supervising>,
    number: u64,
    message: &Delegate,
) {
    if let Some(mut assignment) = message.0.take() {
        assignment.number = number;
        if let Err(error) = start_child(supervisor, assignment) {
            tracing::error!(%error, "could not start a delegated tool");
        }
    }
}

/// Starts a call as a child of `turn`, to be reported on as `number`.
pub(super) fn start<T: Default + Send + std::fmt::Debug + 'static>(
    turn: &mut ManagedActor<Started, T, Supervising>,
    number: u64,
    step: ToolStep,
    log: tracing::Span,
) -> Result<Call, String> {
    let (leash, held) = watch::channel(());
    let assignment = Assignment {
        step,
        recipient: Recipient::Turn(turn.handle().clone()),
        number,
        leash: held,
        log,
    };
    let child = start_child(turn, assignment)?;
    Ok(Call { child, leash })
}

fn start_child<T: Default + Send + std::fmt::Debug + 'static>(
    turn: &mut ManagedActor<Started, T, Supervising>,
    assignment: Assignment,
) -> Result<Ern, String> {
    let config = ActorConfig::for_supervised_child(
        format!("tool-call-{}", assignment.number),
        turn.handle().clone(),
        Some(turn.broker().clone()),
    )
    .map_err(|error| error.to_string())?
    // Never restarted: running a tool twice is not the supervisor's call.
    .with_restart_policy(RestartPolicy::Temporary);

    let assignment = Parcel::new(assignment);
    let child = turn
        .supervise_deferred(config, move |call| configure(call, assignment.take()))
        .map_err(|error| error.to_string())?;
    Ok(child.ern().clone())
}

#[derive(Default)]
struct ToolCaller {
    assignment: Option<Assignment>,
    run: Option<Run>,
    /// The place this call claimed under the caps and has not used: who
    /// keeps the counts, and the tool. Given back if the call stops first.
    held: Option<(ActorHandle, String)>,
    /// Set once the call has begun to stop. Messages already queued are
    /// still handled after that, and must not start anything the call has
    /// already said goodbye for.
    stopping: AtomicBool,
}

impl std::fmt::Debug for ToolCaller {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolCaller")
            .field("stage", &self.run.as_ref().map(|run| run.stage.name()))
            .finish_non_exhaustive()
    }
}

/// Starts the assigned call.
#[acton_message]
struct Begin;

/// The current stage's work is done.
#[acton_message]
struct Reported(Parcel<Report>);

/// The tool has had all the time it gets.
#[acton_message]
struct Overdue {
    /// Which arming of the deadline this is. A deadline that was put off
    /// while an approval was pending may still arrive, and is ignored.
    alarm: u64,
}

/// What a piece of work came to, or the panic that ended it.
enum Report {
    Decided(GateOutcome),
    /// The tool panicked while it was asked whether the call can work.
    CheckPanicked(PanicPayload),
    /// The approval hook panicked.
    HookPanicked(PanicPayload),
    Returned(Result<Result<serde_json::Value, ToolError>, PanicPayload>),
}

enum Stage {
    /// Consulting the audit guard, the rules, and the approval hook.
    Deciding,
    Running(Admission),
    /// Telling everyone who has to know how the call went.
    Settling,
}

impl Stage {
    fn name(&self) -> &'static str {
        match self {
            Self::Deciding => "deciding",
            Self::Running(_) => "running",
            Self::Settling => "settling",
        }
    }
}

struct Run {
    step: Arc<ToolStep>,
    recipient: Recipient,
    number: u64,
    leash: watch::Receiver<()>,
    log: tracing::Span,
    stage: Stage,
    work: Option<runtime::task::JoinHandle<()>>,
    deadline: Option<ScheduledSend>,
    clock: Clock,
    /// The task an agent is running for this call.
    task: Option<OpenTask>,
    /// The call above this turn, while it has been told that this call
    /// waits on an approval.
    asking: Option<ActorHandle>,
}

/// A task that has been sent to an agent and not answered.
struct OpenTask {
    id: TaskId,
    agent: ActorHandle,
}

/// The time a call has left.
///
/// It runs only while nothing below the call waits on an approval. For an
/// ordinary tool that is always; for a task an agent runs, each of the
/// agent's tools that asks a hook stops it until the hook answers.
#[derive(Default)]
struct Clock {
    /// `None` when the call may take as long as it likes.
    left: Option<Duration>,
    /// When the time last started to run.
    running_since: Option<Instant>,
    /// How many approvals are pending below this call.
    waiting: usize,
    /// Numbers each arming of the deadline.
    alarm: u64,
}
impl Run {
    fn stop_work(&mut self) {
        if let Some(work) = self.work.take() {
            work.abort();
        }
        if let Some(deadline) = self.deadline.take() {
            deadline.cancel();
        }
    }
}

/// A call torn down with its actor leaves no work behind it.
impl Drop for Run {
    fn drop(&mut self) {
        self.stop_work();
    }
}

fn configure(call: &mut ManagedActor<Idle, ToolCaller>, assignment: Option<Assignment>) {
    call.model.assignment = assignment;

    call.after_start(|actor| {
        let call = actor.handle().clone();
        Reply::pending(async move { call.send(Begin).await })
    });
    call.mutate_on::<Begin>(|actor, _| {
        if actor.model.stopping.load(Ordering::SeqCst) {
            return Reply::ready();
        }
        let Some(assignment) = actor.model.assignment.as_ref() else {
            return stop(actor);
        };
        let Some(keeper) = assignment.step.keeper.clone() else {
            return begin(actor);
        };
        // Addressed from this call, so the counts come back to its mailbox.
        let tool = assignment.step.call.name.clone();
        let arguments = assignment.step.call.arguments.clone();
        let claim = actor.handle().create_envelope(Some(keeper.reply_address()));
        actor.model.held = Some((keeper, tool.clone()));
        Reply::pending(async move { claim.send(Claim { tool, arguments }).await })
    });
    call.mutate_on::<Claimed>(|actor, ctx| {
        // The place was given back when the call began to stop.
        if actor.model.stopping.load(Ordering::SeqCst) {
            return Reply::ready();
        }
        if let Some(assignment) = actor.model.assignment.as_mut() {
            assignment.step.counts.clone_from(&ctx.message().counts);
            assignment
                .step
                .refused_before
                .clone_from(&ctx.message().refused_before);
        }
        begin(actor)
    });
    call.mutate_on::<Reported>(|actor, ctx| {
        let decided = decided(actor);
        if let Some(report) = ctx.message().0.take() {
            reported(actor, report);
        }
        match decided {
            Some(above) => Reply::pending(async move {
                above.send(Deliberating { waiting: false }).await;
            }),
            None => Reply::ready(),
        }
    });
    call.mutate_on_sync::<Overdue>(|actor, ctx| overdue(actor, ctx.message().alarm));
    call.mutate_on_sync::<TaskAnswer>(|actor, ctx| task_answered(actor, ctx.message()));
    call.mutate_on::<Deliberating>(|actor, ctx| deliberating(actor, ctx.message().waiting));
    call.before_stop(leave);
}

/// Settles what the call still owes others, however it ends.
///
/// An agent still working for it is told to stop. A place under the caps
/// that it claimed and did not use is given back. And the call above is told
/// that nothing below here waits any more: a wait this call was in, or one it
/// had passed on, would otherwise hold that call's clock for good.
fn leave(actor: &ManagedActor<Started, ToolCaller>) -> BoxFuture<'static, ()> {
    actor.model.stopping.store(true, Ordering::SeqCst);
    let run = actor.model.run.as_ref();
    let open = run
        .and_then(|run| run.task.as_ref())
        .map(|task| (task.agent.clone(), task.id.clone()));
    let held = actor.model.held.clone();
    let waits = run.map_or(0, |run| {
        run.clock.waiting + usize::from(run.asking.is_some())
    });
    let above = run
        .and_then(|run| run.step.origin.delegation.as_ref())
        .map(|above| above.call.clone())
        .filter(|_| waits > 0);
    if open.is_none() && held.is_none() && above.is_none() {
        return Reply::ready();
    }
    Reply::pending(async move {
        if let Some((agent, task_id)) = open {
            agent.send(CancelTask { task_id }).await;
        }
        if let Some((keeper, tool)) = held {
            let refused = None;
            keeper.send(Release { tool, refused }).await;
        }
        if let Some(above) = above {
            for _ in 0..waits {
                above.send(Deliberating { waiting: false }).await;
            }
        }
    })
}

/// Ends this call's own wait on an approval, when a decision has come.
/// Returns the call above, which has to hear of it.
fn decided(actor: &mut ManagedActor<Started, ToolCaller>) -> Option<ActorHandle> {
    let run = actor.model.run.as_mut()?;
    matches!(run.stage, Stage::Deciding)
        .then(|| run.asking.take())
        .flatten()
}

fn stop(actor: &ManagedActor<Started, ToolCaller>) -> BoxFuture<'static, ()> {
    let call = actor.handle().clone();
    Reply::pending(async move { tell::while_running(&call, SystemSignal::Terminate).await })
}

fn begin(actor: &mut ManagedActor<Started, ToolCaller>) -> BoxFuture<'static, ()> {
    let Some(assignment) = actor.model.assignment.take() else {
        return Reply::ready();
    };
    let Assignment {
        step,
        recipient,
        number,
        leash,
        log,
    } = assignment;
    let step = Arc::new(step);
    // A hook may take as long as a person does, and that is not time the
    // task this turn was delegated spent working. The call waiting for the
    // task is told before the hook is asked, and again once it has answered
    // or this call has stopped.
    let asking = step.asks().then(|| step.origin.delegation.as_ref());
    let asking = asking.flatten().map(|above| above.call.clone());
    actor.model.run = Some(Run {
        step: Arc::clone(&step),
        recipient,
        number,
        leash,
        log,
        stage: Stage::Deciding,
        work: None,
        deadline: None,
        clock: Clock::default(),
        task: None,
        asking: asking.clone(),
    });
    launch(actor, async move {
        match caught(step.decide()).await {
            Ok(Ok(outcome)) => Report::Decided(outcome),
            Ok(Err(payload)) => Report::CheckPanicked(payload),
            Err(payload) => Report::HookPanicked(payload),
        }
    });
    match asking {
        Some(above) => Reply::pending(async move {
            above.send(Deliberating { waiting: true }).await;
        }),
        None => Reply::ready(),
    }
}

/// Runs the current stage's work off the mailbox.
fn launch(
    actor: &mut ManagedActor<Started, ToolCaller>,
    work: impl Future<Output = Report> + Send + 'static,
) {
    let call = actor.handle().clone();
    spawn(actor, async move {
        let report = Parcel::new(work.await);
        call.send(Reported(report)).await;
    });
}

/// Runs `work` until it is done or the turn lets go of the call.
fn spawn(
    actor: &mut ManagedActor<Started, ToolCaller>,
    work: impl Future<Output = ()> + Send + 'static,
) {
    let call = actor.handle().clone();
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    let mut leash = run.leash.clone();
    run.work = Some(
        call.tracker().spawn(
            async move {
                tokio::select! {
                    biased;
                    _ = leash.changed() => tell::while_running(&call, SystemSignal::Terminate).await,
                    () = work => {}
                }
            }
            .instrument(run.log.clone()),
        ),
    );
}

async fn caught<T>(work: impl Future<Output = T>) -> Result<T, PanicPayload> {
    AssertUnwindSafe(work).catch_unwind().await
}

fn reported(actor: &mut ManagedActor<Started, ToolCaller>, report: Report) {
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    match (&run.stage, report) {
        (
            Stage::Deciding,
            Report::Decided(GateOutcome::Allow {
                arguments,
                decided_by,
            }),
        ) => {
            execute(actor, arguments, decided_by);
        }
        (Stage::Deciding, Report::Decided(GateOutcome::Deny { reason, decided_by })) => {
            refuse(actor, reason, decided_by, None);
        }
        // Nobody approved the call, so it does not run.
        (Stage::Deciding, Report::CheckPanicked(payload)) => {
            let why = panic_message(&payload);
            let why = format!("the tool's check of its arguments panicked: {why}");
            let reason = DenialReason::CannotWork { why };
            refuse(actor, reason, Decider::Rules, Some(payload));
        }
        (Stage::Deciding, Report::HookPanicked(payload)) => {
            let reason = DenialReason::Callback {
                reason: format!("it panicked: {}", panic_message(&payload)),
            };
            refuse(actor, reason, Decider::Callback, Some(payload));
        }
        (Stage::Running(_), Report::Returned(Ok(result))) => conclude(actor, result, None),
        (Stage::Running(_), Report::Returned(Err(payload))) => {
            let error = ToolError::execution_failed(
                &run.step.call.name,
                format!("it panicked: {}", panic_message(&payload)),
            );
            conclude(actor, Err(error), Some(payload));
        }
        // From a tool that has already been given up on.
        _ => {}
    }
}

/// Runs the tool with the arguments the gate settled on.
fn execute(
    actor: &mut ManagedActor<Started, ToolCaller>,
    arguments: serde_json::Value,
    decided_by: Decider,
) {
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    let step = Arc::clone(&run.step);
    if step.pass.as_ref().is_some_and(|pass| !pass.is_heard()) {
        // The turn was let go of while this was decided. Its history says
        // that the call did not run, and the end of the turn stops this
        // actor.
        return;
    }
    run.stage = Stage::Running(step.admit(&arguments, decided_by));
    run.clock.left = step.timeout;
    let (recipient, number) = (run.recipient.clone(), run.number);
    // The tool runs, so the place it claimed is used.
    actor.model.held = None;
    start_clock(actor);

    let delegate = step.tool.as_ref().and_then(|tool| tool.executor.delegate());
    match delegate {
        Some(delegate) => hand_over(actor, &step, delegate, &arguments),
        None => launch(actor, async move {
            step.admitted(&recipient, number).await;
            Report::Returned(caught(step.execute(arguments)).await)
        }),
    }
}

/// Sends the call's task to the agent it names.
///
/// The answer arrives as a [`TaskAnswer`]. Until then the call is as free as
/// it is while a tool runs: its deadline can pass, and its turn can let go.
fn hand_over(
    actor: &mut ManagedActor<Started, ToolCaller>,
    step: &Arc<ToolStep>,
    delegate: &AgentDelegate,
    arguments: &serde_json::Value,
) {
    let task = match delegate.task_in(arguments) {
        Ok(task) => task,
        Err(error) => return conclude(actor, Err(error), None),
    };
    let depth = step.origin.depth() + 1;
    if depth > delegate.depth_limit() {
        let reason = format!(
            "this would be {depth} agents deep and at most {} are allowed. \
             Do the work yourself, or answer with what you have",
            delegate.depth_limit(),
        );
        let error = ToolError::execution_failed(&step.call.name, reason);
        return conclude(actor, Err(error), None);
    }

    let call = actor.handle().clone();
    let task_id = TaskId::new();
    // Without a turn above that keeps the counts, the agent's turn keeps
    // them, and starts from everything used so far, this call included.
    let mut counts = step.counts.clone();
    counts.record(&step.call.name);
    let order = RunTask {
        task_id: task_id.clone(),
        task,
        called_as: step.call.name.clone(),
        delegation: Delegation {
            by: step.turn_id.clone(),
            begun_by: step.origin.begun_by().unwrap_or(&step.turn_id).clone(),
            conversation: step.conversation(),
            depth,
            call: call.clone(),
            keeper: step.keeper.clone(),
            counts,
            waits_for_room: step.origin.waits_for_room,
        },
        recorder: step.recorder.clone(),
        files: step.files.clone(),
        known: step.known.as_ref().map(|known| known.0.for_another()),
    };
    // Addressed from this call, so the agent's reply comes to its mailbox.
    let outbound = call.create_envelope(Some(delegate.agent().reply_address()));
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    run.task = Some(OpenTask {
        id: task_id.clone(),
        agent: delegate.agent().clone(),
    });
    let (recipient, number) = (run.recipient.clone(), run.number);
    let step = Arc::clone(step);
    spawn(actor, async move {
        step.admitted(&recipient, number).await;
        if outbound.try_send(order).await.is_err() {
            let result = Err("the agent is not running".to_string());
            call.send(TaskAnswer { task_id, result }).await;
        }
        // Held open so the turn letting go still reaches the call.
        std::future::pending::<()>().await;
    });
}

/// Concludes the call with what the agent made of its task.
fn task_answered(actor: &mut ManagedActor<Started, ToolCaller>, answer: &TaskAnswer) {
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    if run.task.as_ref().map(|task| &task.id) != Some(&answer.task_id) {
        return;
    }
    run.task = None;
    let result = match &answer.result {
        Ok(response) => Ok(task_result(response)),
        Err(reason) => Err(ToolError::execution_failed(&run.step.call.name, reason)),
    };
    conclude(actor, result, None);
}

/// Stops or restarts the clock as waits below this call come and go, and
/// tells the call above, whose clock they hold up too.
fn deliberating(
    actor: &mut ManagedActor<Started, ToolCaller>,
    waiting: bool,
) -> BoxFuture<'static, ()> {
    // A call that is stopping has already told the call above that every
    // wait below it is over. Passing on one more would never be taken back.
    if actor.model.stopping.load(Ordering::SeqCst) {
        return Reply::ready();
    }
    let Some(run) = actor.model.run.as_mut() else {
        return Reply::ready();
    };
    if waiting {
        run.clock.waiting += 1;
        stop_clock(run);
    } else {
        run.clock.waiting = run.clock.waiting.saturating_sub(1);
        start_clock(actor);
    }
    let above = actor
        .model
        .run
        .as_ref()
        .and_then(|run| run.step.origin.delegation.clone());
    match above {
        Some(above) => Reply::pending(async move {
            above.call.send(Deliberating { waiting }).await;
        }),
        None => Reply::ready(),
    }
}

/// Lets the call's time run, if it is running a tool and nothing below it
/// waits on an approval or for room.
///
/// The deadline is a message rather than a wrapper around the tool: a tool
/// that blocks its thread cannot be stopped, but its turn still gets an
/// answer.
fn start_clock(actor: &mut ManagedActor<Started, ToolCaller>) {
    let call = actor.handle().clone();
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    let idle = run.clock.running_since.is_none() && run.clock.waiting == 0;
    if !idle || !matches!(run.stage, Stage::Running(_)) {
        return;
    }
    run.clock.running_since = Some(Instant::now());
    run.clock.alarm += 1;
    let alarm = run.clock.alarm;
    run.deadline = run
        .clock
        .left
        .map(|left| call.send_after(Overdue { alarm }, left));
}

/// Holds the call's time where it is.
fn stop_clock(run: &mut Run) {
    let Some(since) = run.clock.running_since.take() else {
        return;
    };
    run.clock.left = run
        .clock
        .left
        .map(|left| left.saturating_sub(since.elapsed()));
    if let Some(deadline) = run.deadline.take() {
        deadline.cancel();
    }
}

/// Gives up on a tool that has run out of time.
fn overdue(actor: &mut ManagedActor<Started, ToolCaller>, alarm: u64) {
    let Some(run) = actor.model.run.as_ref() else {
        return;
    };
    let (Stage::Running(_), Some(limit)) = (&run.stage, run.step.timeout) else {
        return;
    };
    if alarm != run.clock.alarm || run.clock.running_since.is_none() {
        return;
    }
    let error = ToolError::timeout(&run.step.call.name, limit);
    conclude(actor, Err(error), None);
}

fn refuse(
    actor: &mut ManagedActor<Started, ToolCaller>,
    reason: DenialReason,
    decided_by: Decider,
    panic: Option<PanicPayload>,
) {
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    let step = Arc::clone(&run.step);
    run.stage = Stage::Settling;
    // The place goes back before the turn hears that the call is over, or
    // the turn's next call could claim while this one still counted.
    let held = actor.model.held.take();
    // A person's no to this call is the turn's to remember. Another reason
    // may depend on something that changes within the turn ("run the tests
    // first"), so such a hook is asked every time, and so is the person when
    // they said something with their no: the model may have done it. A call
    // refused from memory is already there.
    let refused = match (&reason, decided_by) {
        (
            DenialReason::Declined {
                tool_name,
                words: None,
            },
            Decider::Callback,
        ) => Some((
            step.call.arguments.clone(),
            crate::approval::refusal::declined(tool_name),
        )),
        _ => None,
    };
    settle(actor, panic, async move {
        if let Some((keeper, tool)) = held {
            keeper.send(Release { tool, refused }).await;
        }
        step.refuse(&reason, decided_by).await
    });
}

fn conclude(
    actor: &mut ManagedActor<Started, ToolCaller>,
    result: Result<serde_json::Value, ToolError>,
    panic: Option<PanicPayload>,
) {
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    let Stage::Running(admission) = std::mem::replace(&mut run.stage, Stage::Settling) else {
        return;
    };
    let step = Arc::clone(&run.step);
    let panicked = panic.is_some();
    settle(actor, panic, async move {
        // A panic reaches the caller as a panic, not as a result.
        if !panicked {
            step.line.tool_returned(&step.call.name, &result).await;
        }
        step.conclude(admission, result).await
    });
}

/// Records how the call went, answers the turn, and ends the actor.
fn settle(
    actor: &mut ManagedActor<Started, ToolCaller>,
    panic: Option<PanicPayload>,
    record: impl Future<Output = (ToolOutcome, ExecutedToolCall)> + Send + 'static,
) {
    let call = actor.handle().clone();
    let Some(run) = actor.model.run.as_mut() else {
        return;
    };
    run.stop_work();
    let (recipient, number) = (run.recipient.clone(), run.number);
    spawn(actor, async move {
        let recorded = caught(record).await;
        let answer = match (panic, recorded) {
            (Some(payload), _) | (None, Err(payload)) => Answer::Panicked(payload),
            (None, Ok((outcome, executed))) => Answer::Finished { outcome, executed },
        };
        match recipient {
            Recipient::Turn(turn) => {
                let answer = Parcel::new(answer);
                tell::while_running(&turn, ToolCallFinished { number, answer }).await;
            }
            Recipient::Portable(reply) => {
                if let Some(sender) = reply.take() {
                    let _ = sender.send(answer);
                }
            }
        }
        tell::while_running(&call, SystemSignal::Terminate).await;
    });
}

/// The text a panic was raised with.
pub(crate) fn panic_message(payload: &PanicPayload) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message")
}

/// What happened to one tool call, in the form the next round needs it.
///
/// The loop cannot use a plain `Result` here because refusal is a third
/// thing: not a value the tool returned, and not a failure it suffered. The
/// model is told about all three, but in different words.
#[derive(Debug)]
pub(super) enum ToolOutcome {
    /// The tool ran, successfully or not.
    Ran(Result<serde_json::Value, ToolError>),
    /// The tool ran, and has a text for the model in place of its result.
    InWords(String),
    /// The gate refused the call, with the text the model reads.
    Refused(String),
}

impl ToolOutcome {
    /// The string that goes back to the model as this call's tool result.
    pub(super) fn as_tool_result(&self) -> String {
        match self {
            Self::Ran(Ok(value)) => serde_json::to_string(value).unwrap_or_default(),
            Self::Ran(Err(error)) => format!("Error: {error}"),
            Self::InWords(told) | Self::Refused(told) => told.clone(),
        }
    }
}

/// One call and everything needed to run it and account for it.
pub(super) struct ToolStep {
    pub(super) call: ToolCall,
    /// The tool the call names. `None` when the turn has no such tool.
    pub(super) tool: Option<Tool>,
    /// How long the tool may run. The gate's deliberation is not timed: a
    /// person may be the one deciding.
    pub(super) timeout: Option<Duration>,
    /// The provider actor, used only as a broadcast source.
    pub(super) broadcaster: ActorHandle,
    /// The turn's span, parent of this call's tool span.
    pub(super) span: TurnSpan,
    pub(super) turn_id: TurnId,
    /// The correlation ID of the round that asked for this call.
    pub(super) correlation_id: CorrelationId,
    pub(super) conversation_id: Option<ConversationId>,
    /// Where the caller hears the call's result.
    pub(super) line: Line,
    /// The gate, when one is configured.
    pub(super) policy: Option<ToolPolicy>,
    /// The calls already run, for the policy's caps. Replaced by the
    /// keeper's answer when there is a keeper.
    pub(super) counts: TurnCounts,
    /// The turn that keeps the counts: this call's own, or the one at the
    /// top of the delegations that led here. `None` when the caller of the
    /// call keeps them itself and runs one call at a time.
    pub(super) keeper: Option<ActorHandle>,
    /// The audit log and its settings, when a trail is configured.
    pub(super) audit: Option<(ActorHandle, AuditConfig)>,
    /// Where the audit entry's timestamp comes from.
    pub(super) time: crate::clock::TimeSource,
    /// Whether the call runs inside a turn resumed from a checkpoint.
    ///
    /// Stamped onto the audit entry, so the trail distinguishes a first-run
    /// execution from one performed by a restarted process picking up an
    /// interrupted turn.
    pub(super) resumed: bool,
    pub(super) started: Instant,
    /// The caller's full record of the turn, when it asked for one.
    pub(super) recorder: Option<crate::record::RunRecorder>,
    /// What keeps the files the turn's tools change, when anything does.
    pub(super) files: Option<crate::kept_files::TurnFiles>,
    /// What the model knows of the files that `write_file` may replace, when
    /// it has to have read them.
    pub(super) known: Option<super::KnownToTools>,
    /// The agent running the turn and the call that delegated it, if any.
    pub(super) origin: Origin,
    /// How often the turn has made this very call before, when the tool is
    /// one that is told. Handed to the tool as it runs: the gate, the trail
    /// and the record are given the call's arguments without it.
    pub(super) sent_before: Option<usize>,
    /// What the model was told when the person declined this very call
    /// earlier in the turn, as the turn that keeps the counts remembers it.
    /// They are not asked a second time.
    pub(super) refused_before: Option<String>,
    /// Says that the call runs to whoever keeps the turn's rounds. `None`
    /// when nobody does.
    pub(super) pass: Option<super::kept::Pass>,
}

/// The part of a tool a single call needs.
pub(super) struct Tool {
    pub(super) executor: Arc<dyn ToolExecutorFn>,
    pub(super) idempotent: bool,
}

/// What the gate settled on for a call it let through.
struct Admission {
    /// What the trail will say ran, which a hook may have rewritten into
    /// something the model never proposed. `None` without a trail.
    arguments: Option<serde_json::Value>,
    decided_by: Decider,
    span: ToolSpan,
}

/// Every path through a call ends in [`refuse`](Self::refuse) or
/// [`conclude`](Self::conclude), and both produce an outcome for the model and
/// a record for the caller. A refused call and a failed call are as reportable
/// as a successful one, and an audit trail with holes in it is not evidence of
/// anything.
impl ToolStep {
    /// Announces the call, then asks whether it may run. An error is the
    /// panic of the tool's own check of the arguments.
    async fn decide(&self) -> Result<GateOutcome, PanicPayload> {
        // The bracket opens before the gate is consulted, so a call the gate
        // goes on to refuse is announced exactly like one that runs. This is
        // the doctrine `TurnLifecycle` documents: a consumer mapping these
        // onto a protocol where a result may only follow an announced call
        // must never have to synthesize a start it never saw. The cost is
        // that a refused tool appears in an observer's status line for as
        // long as the gate deliberates, which is the honest picture — the
        // call was proposed, and something had to decide about it.
        self.announce().await;

        // The strict trail's guard comes before the policy: a call the trail
        // cannot record is refused whatever the policy would have said, and
        // the refusal itself goes through the same recording path so the
        // attempt is in the trail — or, if the trail is what failed, in the
        // failure count.
        if let Some((reason, decided_by)) = self.audit_guard().await {
            return Ok(GateOutcome::Deny { reason, decided_by });
        }
        self.consult_policy().await
    }

    /// Tells the turn the call got past its gate.
    async fn admitted(&self, recipient: &Recipient, number: u64) {
        if let Recipient::Turn(turn) = recipient {
            tell::while_running(turn, ToolCallAdmitted { number }).await;
        }
    }

    /// Whether the gate will ask a hook about this call. It does not ask
    /// again about a call the person has already declined this turn.
    fn asks(&self) -> bool {
        self.refused_before.is_none() && self.needs_approval()
    }

    /// What the tool says of a call whose arguments alone show that it
    /// cannot work. One that the turn does not have never does.
    fn cannot_work(&self) -> Option<ToolError> {
        let Some(tool) = &self.tool else {
            return Some(ToolError::not_found(&self.call.name));
        };
        let arguments = &self.call.arguments;
        tool.executor.cannot_work(arguments, self.sent_before)
    }

    /// What the tool says of a call that is sure to fail on its file as that
    /// is now. The calls before it that change something have ended.
    async fn fails_on_its_file(&self) -> Option<ToolError> {
        let (tool, known) = (self.tool.as_ref()?, self.known.as_ref()?);
        let executor = &tool.executor;
        executor
            .fails_on_its_file(&self.call.arguments, known)
            .await
    }

    /// What the tool says that the call may change.
    fn may_change(&self) -> MayChange {
        let tool = self.tool.as_ref();
        tool.map_or(MayChange::Nothing, |tool| {
            tool.executor.may_change(&self.call.arguments)
        })
    }

    /// Whether the rules leave this call to a hook.
    fn needs_approval(&self) -> bool {
        self.policy.as_ref().is_some_and(|policy| {
            matches!(
                policy.classify(&self.call.name, &self.counts),
                crate::policy::ToolClassification::NeedsApproval
            )
        })
    }

    /// Opens the observation bracket for one call.
    ///
    /// Carries the arguments the *model* proposed, not the ones that will
    /// run: at this point the gate has not been consulted, so a hook has had
    /// no chance to rewrite them and the proposed set is the only one that
    /// exists. What actually ran is the audit trail's business.
    ///
    /// When a trail is configured, the arguments pass through its redactor
    /// first, exactly as the trail's own entries do: this broadcast fans out
    /// to every [`TurnLifecycle`] subscriber's mailbox — the introspection
    /// actor, an embedder's lifecycle forwarder — and those mailboxes are
    /// precisely the places the redaction config promises a secret never
    /// reaches. Publishing raw here would keep the secret out of the audit
    /// file while delivering it to every UI and log downstream of the
    /// broker.
    async fn announce(&self) {
        let arguments = match &self.audit {
            Some((_, config)) => config.redactor().redact(&self.call.arguments),
            None => self.call.arguments.clone(),
        };
        // First to the caller's own line, where it keeps its place among
        // the tokens, and redacted as the broadcast is.
        if self.line.reports_tools() {
            self.line.tool_started(crate::conversation::ToolStarted {
                turn_id: self.turn_id.clone(),
                tool_call_id: self.call.id.clone(),
                tool_name: self.call.name.clone(),
                arguments: arguments.clone(),
            });
        }
        self.broadcaster
            .broadcast(TurnLifecycle::ToolStarted {
                turn_id: self.turn_id.clone(),
                tool_call_id: self.call.id.clone(),
                tool_name: self.call.name.clone(),
                arguments,
            })
            .await;
    }

    /// Closes the bracket [`Self::announce`] opened, however the call ended.
    ///
    /// Both events carry the same verdict and the same text, so an observer
    /// watching only one of them reaches the same conclusion. Callers settle
    /// `success` and `summary` before calling this, which is what makes that
    /// possible.
    async fn finish_tool(
        &self,
        success: bool,
        summary: String,
        output: Option<serde_json::Value>,
        refused: Option<crate::policy::Refused>,
    ) {
        if self.line.reports_tools() {
            self.line.tool_ended(crate::conversation::ToolEnded {
                turn_id: self.turn_id.clone(),
                tool_call_id: self.call.id.clone(),
                tool_name: self.call.name.clone(),
                success,
                summary: summary.clone(),
                output: output.clone(),
                refused: refused.clone(),
            });
        }
        self.broadcaster
            .broadcast(TurnLifecycle::ToolFinished {
                turn_id: self.turn_id.clone(),
                tool_call_id: self.call.id.clone(),
                success,
                summary: summary.clone(),
            })
            .await;

        self.broadcaster
            .broadcast(LLMStreamToolResult {
                correlation_id: self.correlation_id.clone(),
                turn_id: self.turn_id.clone(),
                tool_call_id: self.call.id.clone(),
                tool_name: self.call.name.clone(),
                success,
                summary,
                output,
                refused,
            })
            .await;
    }

    /// The strict trail's guard: refuses a mutating call the trail can no
    /// longer vouch for.
    ///
    /// `None` — no opinion — unless the trail is configured strict *and* the
    /// tool is not declared idempotent. A tool the loop cannot find is
    /// treated as non-idempotent: not knowing what a call does is no reason
    /// to let it run unrecorded. Otherwise the audit actor is asked for its
    /// health, and both a degraded answer and no answer at all are refusals.
    /// Fail closed: an unreachable writer is exactly the case a strict trail
    /// exists to be strict about.
    ///
    /// This is race-free against the previous call's append because under
    /// strict durability that append was acknowledged — and its outcome
    /// folded into the health — before this call was considered. Calls never
    /// overlap under a strict trail.
    async fn audit_guard(&self) -> Option<(DenialReason, Decider)> {
        let (handle, config) = self.audit.as_ref()?;
        let idempotent = self.tool.as_ref().is_some_and(|tool| tool.idempotent);
        if !config.is_strict() || idempotent {
            return None;
        }

        let reason = match handle.ask(crate::audit::GetAuditHealth).await {
            Ok(health) if health.is_degraded() => DenialReason::AuditDegraded {
                failures: health.failures,
                last_error: health.last_error,
            },
            Ok(_) => return None,
            Err(error) => DenialReason::AuditUnreachable {
                error: error.to_string(),
            },
        };

        Some((reason, Decider::AuditGuard))
    }

    /// The conversation a person would look for the call in: the one the
    /// delegating turn belongs to, and for a turn a caller started its own.
    /// An agent's turn has a conversation too, which nobody else knows.
    fn conversation(&self) -> Option<ConversationId> {
        self.origin
            .delegation
            .as_ref()
            .and_then(|delegation| delegation.conversation.clone())
            .or_else(|| self.conversation_id.clone())
    }

    /// Applies the policy, or admits everything when there is none.
    async fn consult_policy(&self) -> Result<GateOutcome, PanicPayload> {
        let Some(policy) = &self.policy else {
            return Ok(GateOutcome::Allow {
                arguments: self.call.arguments.clone(),
                decided_by: Decider::NoPolicy,
            });
        };

        // The person declined this very call earlier in the turn, and their
        // no stands: they are not asked twice. Only where the rules would
        // still have asked. A call the rules now refuse themselves,
        // over a cap for one, gets the rules' own reason below.
        if self.refused_before.is_some() && self.needs_approval() {
            return Ok(GateOutcome::Deny {
                reason: DenialReason::DeclinedAlready {
                    tool_name: self.call.name.clone(),
                },
                decided_by: Decider::Callback,
            });
        }

        // Nobody is asked to allow what would fail whatever they say. A call
        // the rules let through unasked runs, and the tool says it itself.
        if self.needs_approval() {
            let error = std::panic::catch_unwind(AssertUnwindSafe(|| self.cannot_work()))?;
            let error = match error {
                None => self.fails_on_its_file().await,
                error => error,
            };
            if let Some(error) = error {
                let why = error.to_string();
                return Ok(GateOutcome::Deny {
                    reason: DenialReason::CannotWork { why },
                    decided_by: Decider::Rules,
                });
            }
        }

        let may_change = std::panic::catch_unwind(AssertUnwindSafe(|| self.may_change()))?;
        let invocation = crate::policy::ToolInvocation {
            tool_name: self.call.name.clone(),
            arguments: self.call.arguments.clone(),
            tool_call_id: self.call.id.clone(),
            correlation_id: self.correlation_id.clone(),
            turn_id: self.turn_id.clone(),
            conversation: self.conversation(),
            agent: self.origin.agent.clone(),
            delegated_by: self.origin.delegated_by().cloned(),
            begun_by: self.origin.begun_by().cloned(),
            may_change,
        };

        Ok(policy.decide(invocation, &self.counts).await)
    }

    /// Handles a call the gate refused.
    async fn refuse(
        &self,
        reason: &DenialReason,
        decided_by: Decider,
    ) -> (ToolOutcome, ExecutedToolCall) {
        tracing::info!(
            tool = %self.call.name,
            decided_by = %decided_by,
            %reason,
            "tool call refused by policy",
        );

        // Closes the bracket `decide` opened before the gate was consulted. A
        // refusal is something an operator watching a chat session needs to
        // see, and `success: false` is exactly what the REPL already renders
        // as a failed call.
        let summary = summarize_error(&reason.to_string(), SUMMARY_LIMIT);
        self.finish_tool(false, summary, None, Some(reason.into()))
            .await;

        self.record(
            &self.call.arguments,
            AuditOutcome::Denied {
                reason: reason.to_string(),
            },
            AuditDecision::refused(decided_by),
            None,
        )
        .await;

        // `ExecutedToolCall` has no refusal variant and public fields, so
        // adding one would break every caller that builds it by literal. The
        // caller-facing record says the call did not happen and why; the
        // structured decision lives in the audit entry, which is the artifact
        // that has to be precise about it.
        let executed = ExecutedToolCall::error(
            &self.call.id,
            &self.call.name,
            self.call.arguments.clone(),
            format!("denied by policy: {reason}"),
        );
        self.note(
            None,
            crate::record::ToolDecision::Refused,
            decided_by,
            crate::record::ToolResult::Error(reason.to_string()),
            None,
            None,
        )
        .await;

        (
            ToolOutcome::Refused(crate::policy::denial_feedback(reason)),
            executed,
        )
    }

    /// Opens the record of a call the gate let through.
    fn admit(&self, arguments: &serde_json::Value, decided_by: Decider) -> Admission {
        Admission {
            arguments: (self.audit.is_some() || self.recorder.is_some()).then(|| arguments.clone()),
            decided_by,
            // Child of the turn, not of the round: the tool runs after its
            // round has closed, and nesting it under a finished span would
            // misreport when it ran.
            span: self.span.tool(&self.call.name),
        }
    }

    /// Runs the tool.
    ///
    /// The call the model asked for and the call that runs are not always the
    /// same: an approval hook may rewrite the arguments, and that difference
    /// is exactly what the gate exists to express.
    async fn execute(&self, arguments: serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let Some(tool) = &self.tool else {
            return Err(ToolError::not_found(&self.call.name));
        };
        // Asked of the arguments that will run, and before they do.
        let kept = match &self.files {
            Some(files) => {
                let may = match tool.executor.may_change(&arguments) {
                    // It would be counted with each call that only looks.
                    MayChange::Anything if tool.idempotent => MayChange::Nothing,
                    may => may,
                };
                Some(files.before(may).await)
            }
            None => None,
        };
        let result = match (&self.known, self.sent_before) {
            (Some(known), before) => tool.executor.call_knowing(arguments, before, known).await,
            (None, Some(before)) => tool.executor.call_again(arguments, before).await,
            (None, None) => tool.executor.call(arguments).await,
        };
        // Also after a failure: the tool may have come some of the way.
        if let Some(kept) = kept {
            kept.after().await;
        }
        result
    }

    /// Records a call that was let through, however it ended.
    async fn conclude(
        &self,
        admission: Admission,
        result: Result<serde_json::Value, ToolError>,
    ) -> (ToolOutcome, ExecutedToolCall) {
        let Admission {
            arguments,
            decided_by,
            span,
        } = admission;

        // Settled before the bracket closes, because `finish_tool` puts the
        // same verdict and the same text on both events it publishes: an
        // observer watching only one of them has to reach the same conclusion
        // as one watching the other.
        let (success, summary) = match &result {
            Ok(value) => (true, summarize_tool_value(value, SUMMARY_LIMIT)),
            Err(e) => (false, summarize_error(&e.to_string(), SUMMARY_LIMIT)),
        };
        // The whole result for a screen that shows more than the summary:
        // what the tool returned, or why it failed.
        let output = match &result {
            Ok(value) => value.clone(),
            Err(e) => serde_json::Value::String(e.to_string()),
        };
        self.finish_tool(success, summary.clone(), Some(output), None)
            .await;

        let tool_outcome = if result.is_ok() {
            metrics::OUTCOME_OK
        } else {
            metrics::OUTCOME_ERROR
        };
        metrics::record_tool_duration(
            &self.call.name,
            tool_outcome,
            self.started.elapsed().as_secs_f64(),
        );
        // Name and outcome only. The arguments and the result are user data
        // of unbounded size and are never recorded — see
        // `crate::telemetry::spans`.
        span.finish(tool_outcome);

        let audit_outcome = match (&result, &self.audit) {
            // Summarized from a redacted copy of the result, not the raw one.
            // A tool that echoes part of its input back — and plenty do —
            // would otherwise write into the file the very secret that was
            // stripped out of the arguments one field earlier.
            (Ok(value), Some((_, config))) => AuditOutcome::Success {
                summary: summarize_tool_value(&config.redactor().redact(value), SUMMARY_LIMIT),
            },
            (Ok(_), None) => AuditOutcome::Success { summary },
            // An error is prose, not structured data, so key-based redaction
            // has nothing to match on. It is bounded, and it is the tool's own
            // words about its own failure.
            (Err(_), _) => AuditOutcome::Error { message: summary },
        };
        let response_size_bytes = result
            .as_ref()
            .ok()
            .map(|value| u64::try_from(value.to_string().len()).unwrap_or(u64::MAX));
        let in_words = match (&self.tool, &result) {
            (Some(tool), Ok(value)) => tool.executor.in_words(value),
            _ => None,
        };
        // The policy let the call ask. Whether anything came of it was the
        // person's to say.
        let said = match (&self.tool, &result) {
            (Some(tool), Ok(value)) => tool.executor.person_said(value),
            _ => None,
        };
        let decision = match said {
            Some(PersonSaid::No { .. } | PersonSaid::Nothing | PersonSaid::NotAsked) => {
                crate::record::ToolDecision::Refused
            }
            Some(PersonSaid::Yes) | None => crate::record::ToolDecision::Approved,
        };
        self.note(
            arguments.as_ref(),
            decision,
            decided_by,
            match &result {
                Ok(value) => crate::record::ToolResult::Ok(value.clone()),
                Err(error) => crate::record::ToolResult::Error(error.to_string()),
            },
            in_words.clone(),
            said,
        )
        .await;
        self.record(
            arguments.as_ref().unwrap_or(&self.call.arguments),
            audit_outcome,
            AuditDecision::approved(decided_by),
            response_size_bytes,
        )
        .await;

        let executed = match &result {
            Ok(value) => ExecutedToolCall::success(
                &self.call.id,
                &self.call.name,
                self.call.arguments.clone(),
                value.clone(),
            ),
            Err(e) => ExecutedToolCall::error(
                &self.call.id,
                &self.call.name,
                self.call.arguments.clone(),
                e.to_string(),
            ),
        };

        let outcome = in_words.map_or(ToolOutcome::Ran(result), ToolOutcome::InWords);
        (outcome, executed)
    }

    /// Writes the settlement's verdict on a call it declined to re-run.
    ///
    /// A started, non-idempotent call from an interrupted round may or may
    /// not have had its effect, and the decision not to run it again is
    /// itself an auditable event. The first attempt crashed before it could
    /// record anything, so without this entry the trail would hold no trace
    /// of a call the response's `tool_calls` reports — on the one path whose
    /// stated purpose is making crash recovery auditable.
    pub(super) async fn record_uncertain(&self, feedback: &str) {
        self.note(
            None,
            crate::record::ToolDecision::Refused,
            Decider::Settlement,
            crate::record::ToolResult::Error(feedback.to_string()),
            None,
            None,
        )
        .await;
        self.record(
            &self.call.arguments,
            AuditOutcome::Uncertain {
                message: feedback.to_string(),
            },
            AuditDecision::refused(Decider::Settlement),
            None,
        )
        .await;
    }

    /// Writes the call into the caller's run record, if it asked for one.
    ///
    /// Unredacted, unlike the trail: the record holds the conversation
    /// itself, and the same arguments and result are in its messages.
    async fn note(
        &self,
        arguments_run: Option<&serde_json::Value>,
        decision: crate::record::ToolDecision,
        decided_by: Decider,
        result: crate::record::ToolResult,
        in_words: Option<String>,
        said: Option<PersonSaid>,
    ) {
        let Some(recorder) = &self.recorder else {
            return;
        };
        recorder
            .tool_call_finished(crate::record::ToolCallFinished {
                turn_id: self.turn_id.to_string(),
                agent: self.origin.agent.clone(),
                delegated_by: self.origin.delegated_by().map(|turn| turn.to_string()),
                correlation_id: self.correlation_id.to_string(),
                call: self.call.clone(),
                arguments_run: arguments_run.cloned(),
                decision,
                decided_by: decided_by.to_string(),
                elapsed: self.started.elapsed(),
                result,
                in_words,
                said,
            })
            .await;
    }

    /// Appends one entry to the trail, if a trail is configured.
    ///
    /// Best effort is fire-and-forget by design: the entry is `send`, not
    /// `ask`, so the turn is never blocked waiting on a disk. Ordering still
    /// holds — the audit actor's mailbox is FIFO and its handler is
    /// sequential — which is what the hash chain needs and all it needs.
    ///
    /// Strict is an `ask`: the loop waits for the entry's receipt, so the
    /// record of one call is durable before the next call is considered.
    async fn record(
        &self,
        arguments: &serde_json::Value,
        outcome: AuditOutcome,
        decision: AuditDecision,
        response_size_bytes: Option<u64>,
    ) {
        let Some((handle, config)) = &self.audit else {
            return;
        };

        let record = crate::audit::InvocationRecord {
            timestamp: self.time.now().to_rfc3339(),
            correlation_id: self.correlation_id.clone(),
            conversation_id: self.conversation_id.clone(),
            user: config.user().map(str::to_owned),
            turn_id: self.turn_id.clone(),
            tool_call_id: self.call.id.clone(),
            tool_name: self.call.name.clone(),
            // Redacted here, at the boundary, so a secret never reaches the
            // actor's mailbox — let alone its file.
            arguments: config.redactor().redact(arguments),
            outcome,
            decision,
            duration_ms: u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX),
            response_size_bytes,
            resumed: self.resumed,
            agent: self.origin.agent.clone(),
            delegated_by: self.origin.delegated_by().cloned(),
        };

        if !config.is_strict() {
            handle
                .send(crate::audit::RecordInvocation::new(record))
                .await;
            return;
        }

        // Strict: wait for the receipt. The entry is on disk — or known not
        // to be — before the loop considers the next call, which is what
        // lets `audit_guard` read the health without racing this append.
        // Enforcement is the guard's job on the next call; here a failure
        // is only logged, because the tool already ran.
        match handle
            .ask(crate::audit::RecordInvocationDurably::new(record))
            .await
        {
            Ok(crate::audit::AppendReceipt::Failed { sequence, error }) => {
                tracing::error!(
                    tool = %self.call.name,
                    sequence,
                    %error,
                    "the audit entry for this call did not reach the disk",
                );
            }
            Ok(_) => {}
            Err(error) => {
                tracing::error!(
                    tool = %self.call.name,
                    %error,
                    "the audit log did not acknowledge this call's entry",
                );
            }
        }
    }
}

/// Render a successful tool result as a single-line preview for the
/// [`LLMStreamToolResult`] broadcast. Picks a salient string field when the
/// payload is a JSON object (`output`, `stdout`, `content`, `text`,
/// `result`), otherwise falls back to a compact JSON rendering. Newlines
/// are flattened so the preview stays on one line; oversized strings are
/// truncated with an ellipsis.
fn summarize_tool_value(value: &serde_json::Value, max: usize) -> String {
    if let Some(obj) = value.as_object() {
        for key in ["output", "stdout", "content", "text", "result"] {
            if let Some(v) = obj.get(key).and_then(|v| v.as_str()) {
                return flatten_and_truncate(v, max);
            }
        }
    }
    if let Some(s) = value.as_str() {
        return flatten_and_truncate(s, max);
    }
    let rendered = serde_json::to_string(value).unwrap_or_else(|_| "<result>".to_string());
    flatten_and_truncate(&rendered, max)
}

/// Render a tool error message as a compact single-line preview.
fn summarize_error(msg: &str, max: usize) -> String {
    flatten_and_truncate(msg, max)
}

fn flatten_and_truncate(s: &str, max: usize) -> String {
    let flat: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    if flat.chars().count() <= max {
        flat
    } else {
        let cut: String = flat.chars().take(max).collect();
        format!("{cut}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;
    use crate::prompt::{caller, ClosureToolExecutor, StreamCallbacks};
    use tokio::sync::mpsc;

    const PATIENCE: Duration = Duration::from_secs(5);

    /// Stands in for a turn: starts one call and passes on what it hears.
    #[derive(Default)]
    struct Asker {
        call: Option<Call>,
    }

    impl std::fmt::Debug for Asker {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Asker")
        }
    }

    #[acton_message]
    struct Ask {
        step: Parcel<ToolStep>,
        /// Whether to let go of the call before it can begin.
        change_of_mind: bool,
    }

    #[derive(Debug, PartialEq)]
    enum Heard {
        Admitted { number: u64 },
        Answered { number: u64 },
        Stopped,
    }

    async fn asker(runtime: &mut ActorRuntime) -> (ActorHandle, mpsc::UnboundedReceiver<Heard>) {
        let (heard, receiver) = mpsc::unbounded_channel();
        let mut asker = runtime.new_supervisor::<Asker>(SupervisionStrategy::OneForOne);
        asker.mutate_on_sync::<Ask>(|actor, ctx| {
            let step = ctx.message().step.take().expect("a step");
            let call = start(actor, 7, step, tracing::Span::none()).expect("a call");
            if ctx.message().change_of_mind {
                call.stop();
            }
            actor.model.call = Some(call);
        });
        let (admissions, answers) = (heard.clone(), heard.clone());
        asker.mutate_on_sync::<ToolCallAdmitted>(move |_actor, ctx| {
            let number = ctx.message().number;
            let _ = admissions.send(Heard::Admitted { number });
        });
        asker.mutate_on_sync::<ToolCallFinished>(move |actor, ctx| {
            // Exactly what a turn does: the call is over, so it lets go.
            actor.model.call = None;
            if let Some(Answer::Finished { .. }) = ctx.message().answer.take() {
                let number = ctx.message().number;
                let _ = answers.send(Heard::Answered { number });
            }
        });
        asker.mutate_on_sync::<ChildTerminated>(move |_actor, _ctx| {
            let _ = heard.send(Heard::Stopped);
        });
        (asker.start().await.into(), receiver)
    }

    async fn hear(receiver: &mut mpsc::UnboundedReceiver<Heard>) -> Heard {
        tokio::time::timeout(PATIENCE, receiver.recv())
            .await
            .expect("the asker must hear something")
            .expect("the asker is alive")
    }

    fn step(broadcaster: ActorHandle, tool: Option<Tool>) -> ToolStep {
        let (line, _listener) = caller::connect(TurnId::new(), StreamCallbacks::default(), &mut []);
        ToolStep {
            call: ToolCall {
                id: "call_1".to_string(),
                name: "look".to_string(),
                arguments: serde_json::json!({}),
            },
            tool,
            timeout: None,
            broadcaster,
            span: TurnSpan::start("test", false),
            turn_id: TurnId::new(),
            correlation_id: CorrelationId::new(),
            conversation_id: None,
            line,
            policy: None,
            counts: TurnCounts::new(),
            keeper: None,
            audit: None,
            time: crate::clock::TimeSource::system(),
            resumed: false,
            started: Instant::now(),
            recorder: None,
            files: None,
            known: None,
            origin: Origin::default(),
            sent_before: None,
            refused_before: None,
            pass: None,
        }
    }

    fn tool<F, Fut>(run: F) -> Tool
    where
        F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<serde_json::Value, ToolError>> + Send + 'static,
    {
        Tool {
            executor: Arc::new(ClosureToolExecutor { func: run }),
            idempotent: true,
        }
    }

    #[tokio::test]
    async fn a_call_answers_once_and_then_stops() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("launch");
        let (asker, mut heard) = asker(&mut runtime).await;
        let look = tool(|_| async { Ok(serde_json::json!("seen")) });

        let step = Parcel::new(step(asker.clone(), Some(look)));
        asker
            .send(Ask {
                step,
                change_of_mind: false,
            })
            .await;

        assert_eq!(hear(&mut heard).await, Heard::Admitted { number: 7 });
        assert_eq!(hear(&mut heard).await, Heard::Answered { number: 7 });
        // A call that outlived its answer would pile up in a long turn.
        assert_eq!(hear(&mut heard).await, Heard::Stopped);
        runtime.shutdown_all().await.expect("shutdown");
    }

    #[tokio::test]
    async fn a_call_stopped_before_it_begins_never_runs_its_tool() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("launch");
        let (asker, mut heard) = asker(&mut runtime).await;
        let look = tool(|_| async { panic!("nobody wants this any more") });

        let step = Parcel::new(step(asker.clone(), Some(look)));
        asker
            .send(Ask {
                step,
                change_of_mind: true,
            })
            .await;

        assert_eq!(hear(&mut heard).await, Heard::Stopped);
        runtime.shutdown_all().await.expect("shutdown");
    }
}
