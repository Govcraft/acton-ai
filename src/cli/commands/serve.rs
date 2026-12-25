//! The `serve` command — a resident process that runs the heartbeat on ticks.
//!
//! `acton-ai heartbeat` is a whole process per wake-up: launch, run what is
//! due, exit. `serve` is the long-lived alternative. It launches once, listens
//! on its introspection socket, and runs one heartbeat pass per tick, where a
//! tick is `acton-ai tick` — normally fired by a systemd timer — arriving over
//! that socket:
//!
//! ```text
//! acton-ai-tick.timer ──► acton-ai tick ──► socket ──► clock ──► serve: heartbeat pass at tick.at
//! ```
//!
//! # What a pass acts on
//!
//! Each pass runs against the *tick's* time, not the clock at the moment the
//! pass starts: what counts as due, and what each entry's `last_run` records,
//! are both the tick's `at`. A tick that waited behind a long pass therefore
//! does what it would have done on time.
//!
//! # Ticks that arrive during a pass
//!
//! Coalesced. When a pass finishes and several ticks are waiting, only the
//! latest runs: a pass at time *T* already runs everything due by *T*, so the
//! earlier ticks would find nothing the latest one does not. Every tick is
//! still in the journal; coalescing decides which ones start work.
//!
//! # Admission
//!
//! A tick is recorded whatever the admission state. While paused, a pass
//! defers every entry (the report says how many), and the next tick after
//! `acton-ai resume` picks them up. Once draining — `acton-ai drain` or
//! `SIGTERM` — the actor finishes the pass in progress, starts no more, and
//! exits.
//!
//! # Shape
//!
//! The work is done by the [`Serve`] actor, subscribed to [`Ticked`] on the
//! broker. `execute` launches the runtime, starts the actor, and waits to be
//! told it has drained.

use std::path::PathBuf;
use std::sync::Arc;

use acton_reactive::prelude::*;
use tokio::sync::oneshot;

use crate::cli::commands::heartbeat;
use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::cli::runtime::CliRuntime;
use crate::cli::ConfigSource;
use crate::clock::Ticked;
use crate::introspection::AdmissionState;

/// Options for `acton-ai serve`.
#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    /// Append every tick to this journal before acting on it.
    ///
    /// Created with owner-only permissions if absent; if present, the
    /// timeline continues from its last entry. Without it, ticks are
    /// sequenced but not recorded.
    #[arg(long, value_name = "PATH")]
    pub tick_journal: Option<PathBuf>,

    /// Only process heartbeat entries for this session.
    #[arg(long)]
    pub session: Option<String>,
}

/// Executes `acton-ai serve`.
///
/// # Errors
///
/// Fails at launch when no introspection socket is configured — without one
/// no tick can ever arrive — or when the tick journal cannot be opened. Once
/// running, a failed pass is reported and the actor carries on: one bad
/// wake-up is not a reason for a resident process to exit.
pub async fn execute<'a>(
    args: &ServeArgs,
    output: &OutputWriter,
    config_path: impl Into<ConfigSource<'a>>,
    provider_override: Option<&str>,
    trust: &crate::cli::trust::TrustArgs,
) -> Result<(), CliError> {
    let journal = args.tick_journal.clone();
    let rt = CliRuntime::with_builder(config_path, provider_override, &[], trust, move |builder| {
        match journal {
            Some(path) => builder.tick_journal(path),
            None => builder,
        }
    })
    .await?;

    let Some(socket) = rt.ai.introspection_socket().map(ToOwned::to_owned) else {
        rt.shutdown().await?;
        return Err(CliError::configuration(
            "`acton-ai serve` waits for ticks on the introspection socket, but this \
             configuration does not open one; add an [introspection] section with a \
             socket_path, and point `acton-ai tick --socket` at the same path",
        ));
    };

    let rt = Arc::new(rt);
    let (drained, wait) = oneshot::channel();
    Serve::spawn(
        Passes {
            rt: Arc::clone(&rt),
            session: args.session.clone(),
            output: output.clone(),
        },
        drained,
    )
    .await;
    let _ = output.status(&format!(
        "serve: waiting for ticks on {} (send one with `acton-ai tick`)",
        socket.display()
    ));

    // Resolves when the actor has drained, or when it stopped without saying
    // so because the runtime went down under it. Either way serving is over.
    let _ = wait.await;
    let _ = output.status("serve: draining; no more ticks will start work");

    // The actor let go of the runtime when it drained, so the runtime can be
    // shut down by value. Shutting it down is also what stops the actor.
    match Arc::try_unwrap(rt) {
        Ok(rt) => rt.shutdown().await?,
        Err(_) => tracing::warn!("a heartbeat pass still holds the runtime; skipping shutdown"),
    }
    Ok(())
}

/// What a heartbeat pass needs, shared between the actor and the pass it
/// has running.
#[derive(Clone)]
struct Passes {
    rt: Arc<CliRuntime>,
    session: Option<String>,
    output: OutputWriter,
}

impl std::fmt::Debug for Passes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Passes")
            .field("session", &self.session)
            .finish_non_exhaustive()
    }
}

impl Passes {
    /// Runs one pass at the tick's time and writes its report.
    async fn run(self, tick: Ticked) {
        let pass = heartbeat::run_pass(
            &self.rt,
            self.session.as_deref(),
            tick.at,
            Some(tick.seq),
            &self.output,
        )
        .await;
        match pass.map(|report| self.output.write_json(&report)) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                let _ = self.output.error(&format!(
                    "serve: could not write the report for tick {}: {error}",
                    tick.seq
                ));
            }
            Err(error) => {
                let _ = self
                    .output
                    .error(&format!("serve: tick {} failed: {error}", tick.seq));
            }
        }
    }
}

/// The pass the actor started has ended.
#[acton_message]
struct PassFinished;

/// Time to look at the admission gate.
#[acton_message]
struct CheckAdmission;

/// What became of a tick the actor was handed.
#[derive(Debug, PartialEq, Eq)]
enum Taken {
    /// Nothing was running, so a pass starts on it.
    Start(Ticked),
    /// A pass is running; the tick waits, replacing any that waited before.
    Waiting,
}

/// Which ticks start work: one pass at a time, the latest tick next.
///
/// Kept apart from the actor so the rule can be tested without a runtime.
#[derive(Debug, Default)]
struct Queue {
    /// Whether a pass is running.
    running: bool,
    /// The latest tick to arrive during that pass.
    waiting: Option<Ticked>,
    /// How many earlier ticks `waiting` replaced.
    folded: usize,
}

impl Queue {
    /// A tick arrived.
    fn take(&mut self, tick: Ticked) -> Taken {
        if self.running {
            if self.waiting.replace(tick).is_some() {
                self.folded += 1;
            }
            return Taken::Waiting;
        }
        self.running = true;
        Taken::Start(tick)
    }

    /// The running pass ended. Returns the tick to run next, if one waited,
    /// and how many earlier ticks it stands for.
    fn finished(&mut self) -> Option<(Ticked, usize)> {
        let folded = std::mem::take(&mut self.folded);
        let next = self.waiting.take();
        self.running = next.is_some();
        next.map(|tick| (tick, folded))
    }

    /// Forgets the waiting tick, for a drain. It stays in the journal.
    fn discard(&mut self) {
        self.waiting = None;
        self.folded = 0;
        self.running = false;
    }
}

/// How often an idle actor looks for a drain.
///
/// The admission gate is an atomic that announces nothing, so the actor asks
/// itself to look. A second is well inside any `TimeoutStopSec`.
const ADMISSION_CHECK_SECS: u64 = 1;

/// Runs one heartbeat pass per tick, and ends when the process drains.
///
/// Subscribed to [`Ticked`]. A pass runs as tracked work off the mailbox, so
/// the actor keeps hearing ticks while one is in progress, and its end comes
/// back as [`PassFinished`]. Every decision — start, fold, stop — is made
/// here, in mailbox order.
#[acton_actor]
struct Serve {
    passes: Option<Passes>,
    queue: Queue,
    /// Where `execute` hears that serving is over.
    drained: Option<oneshot::Sender<()>>,
}

impl Serve {
    /// Spawns the actor, subscribed to [`Ticked`] **on the builder**, so no
    /// tick broadcast after this returns is missed.
    async fn spawn(passes: Passes, drained: oneshot::Sender<()>) -> ActorHandle {
        let mut runtime = passes.rt.ai.runtime().clone();
        let mut builder = runtime.new_actor_with_name::<Serve>("serve".to_string());
        builder.model.passes = Some(passes);
        builder.model.drained = Some(drained);

        // `mutate_on`: ticks are taken in timeline order, one at a time.
        builder.mutate_on_sync::<Ticked>(|actor, envelope| {
            if actor.model.is_draining() {
                return;
            }
            if let Taken::Start(tick) = actor.model.queue.take(envelope.message().clone()) {
                actor.model.start(actor.handle(), tick);
            }
        });

        builder.mutate_on_sync::<PassFinished>(|actor, _envelope| {
            if actor.model.is_draining() {
                actor.model.finish();
                return;
            }
            if let Some((tick, folded)) = actor.model.queue.finished() {
                if folded > 0 {
                    actor.model.say(&format!(
                        "serve: {folded} earlier tick(s) folded into tick {}",
                        tick.seq
                    ));
                }
                actor.model.start(actor.handle(), tick);
            }
        });

        // A pass in progress is left to finish; `PassFinished` ends the actor.
        builder.mutate_on_sync::<CheckAdmission>(|actor, _envelope| {
            if actor.model.is_draining() && !actor.model.queue.running {
                actor.model.finish();
            }
        });

        builder.handle().subscribe::<Ticked>().await;
        let serve = builder.start().await;
        // The receipt is dropped on purpose: the schedule ends with the
        // actor's inbox, when the runtime shuts down.
        if let Some(every) = Interval::from_secs(ADMISSION_CHECK_SECS) {
            let _ = serve.send_every(CheckAdmission, every, Cadence::FixedDelay);
        }
        serve
    }

    fn is_draining(&self) -> bool {
        self.passes
            .as_ref()
            .is_none_or(|passes| passes.rt.ai.admission_state() == AdmissionState::Draining)
    }

    /// Starts a pass on `tick` as work tracked by this actor.
    fn start(&self, owner: &ActorHandle, tick: Ticked) {
        let Some(passes) = self.passes.clone() else {
            return;
        };
        let recipient = owner.clone();
        owner.tracker().spawn(async move {
            passes.run(tick).await;
            recipient.send(PassFinished).await;
        });
    }

    /// Ends serving: no hold on the runtime, and the waiting `execute` is
    /// told.
    fn finish(&mut self) {
        self.queue.discard();
        self.passes = None;
        if let Some(drained) = self.drained.take() {
            let _ = drained.send(());
        }
    }

    fn say(&self, line: &str) {
        if let Some(passes) = &self.passes {
            let _ = passes.output.status(line);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{EventTime, TickOrigin};

    fn tick(seq: u64) -> Ticked {
        Ticked {
            seq,
            at: EventTime::parse_rfc3339("2026-09-23T03:00:00Z").unwrap(),
            origin: TickOrigin::Socket,
            replayed: false,
        }
    }

    #[test]
    fn the_first_tick_starts_a_pass() {
        let mut queue = Queue::default();
        assert_eq!(queue.take(tick(1)), Taken::Start(tick(1)));
        assert!(queue.running);
    }

    #[test]
    fn ticks_during_a_pass_fold_into_the_latest() {
        let mut queue = Queue::default();
        queue.take(tick(1));
        assert_eq!(queue.take(tick(2)), Taken::Waiting);
        assert_eq!(queue.take(tick(3)), Taken::Waiting);
        assert_eq!(queue.take(tick(4)), Taken::Waiting);

        assert_eq!(queue.finished(), Some((tick(4), 2)));
        // The folded tick's pass is now the one running.
        assert!(queue.running);
        assert_eq!(queue.finished(), None);
        assert!(!queue.running);
    }

    #[test]
    fn a_lone_waiting_tick_replaced_nothing() {
        let mut queue = Queue::default();
        queue.take(tick(1));
        queue.take(tick(7));
        assert_eq!(queue.finished(), Some((tick(7), 0)));
    }

    #[test]
    fn a_pass_with_nothing_waiting_leaves_the_queue_idle() {
        let mut queue = Queue::default();
        queue.take(tick(1));
        assert_eq!(queue.finished(), None);
        assert_eq!(queue.take(tick(2)), Taken::Start(tick(2)));
    }
}
