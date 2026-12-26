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

use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use futures::FutureExt;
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
    let (drained, wait) = oneshot::channel();
    let started = Arc::new(OnceLock::new());
    let slot = Arc::clone(&started);
    let rt = CliRuntime::with_builder(config_path, provider_override, &[], trust, move |builder| {
        // Started during launch, ahead of the clock and the socket, so a
        // tick sent the moment the socket answers is already heard.
        let builder = builder.spawn_before_clock(move |runtime| {
            Box::pin(async move {
                let _ = slot.set(Serve::spawn(runtime, drained).await);
            })
        });
        match journal {
            Some(path) => builder.tick_journal(path),
            None => builder,
        }
    })
    .await?;
    rt.warn_of_instructions_left_out();

    let (Some(socket), Some(serve)) = (
        rt.ai.introspection_socket().map(ToOwned::to_owned),
        started.get().cloned(),
    ) else {
        rt.shutdown().await?;
        return Err(CliError::configuration(
            "`acton-ai serve` waits for ticks on the introspection socket, but this \
             configuration does not open one; add an [introspection] section with a \
             socket_path, and point `acton-ai tick --socket` at the same path",
        ));
    };

    let rt = Arc::new(rt);
    serve
        .send(Begin(Work::passes(
            Arc::clone(&rt),
            args.session.clone(),
            output.clone(),
        )))
        .await;
    let _ = output.status(&format!(
        "serve: waiting for ticks on {} (send one with `{} tick`)",
        socket.display(),
        crate::cli::program_name()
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

type Pass = Arc<dyn Fn(Ticked) -> BoxFuture<'static, ()> + Send + Sync>;
type Say = Arc<dyn Fn(&str) + Send + Sync>;

/// What the actor does with a tick, and how it reads the admission gate.
///
/// Closures rather than the runtime itself, so the actor's rules can be
/// tested against a pass that blocks, panics, or merely counts.
#[derive(Clone)]
struct Work {
    /// Runs one pass for a tick and reports it.
    pass: Pass,
    /// The admission state right now.
    admission: Arc<dyn Fn() -> AdmissionState + Send + Sync>,
    /// Tells the operator something.
    say: Say,
}

impl std::fmt::Debug for Work {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Work")
    }
}

impl Work {
    /// Heartbeat passes against `rt`.
    fn passes(rt: Arc<CliRuntime>, session: Option<String>, output: OutputWriter) -> Self {
        let gate = Arc::clone(&rt);
        let status = output.clone();
        Self {
            pass: Arc::new(move |tick| {
                Box::pin(run_pass(
                    Arc::clone(&rt),
                    session.clone(),
                    output.clone(),
                    tick,
                ))
            }),
            admission: Arc::new(move || gate.ai.admission_state()),
            say: Arc::new(move |line| {
                let _ = status.status(line);
            }),
        }
    }
}

/// Runs one pass at the tick's time and writes its report.
async fn run_pass(
    rt: Arc<CliRuntime>,
    session: Option<String>,
    output: OutputWriter,
    tick: Ticked,
) {
    let pass = heartbeat::run_pass(&rt, session.as_deref(), tick.at, Some(tick.seq), &output).await;
    match pass.map(|report| output.write_json(&report)) {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            let _ = output.error(&format!(
                "serve: could not write the report for tick {}: {error}",
                tick.seq
            ));
        }
        Err(error) => {
            let _ = output.error(&format!("serve: tick {} failed: {error}", tick.seq));
        }
    }
}

/// The runtime is up: here is the work to do for each tick.
#[acton_message]
struct Begin(Work);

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
///
/// The actor starts before it has anything to run passes with: it is
/// subscribed while the runtime is still launching, and [`Begin`] hands it
/// the work once launch is over. A tick that arrives in between waits, like
/// one that arrives during a pass.
#[acton_actor]
struct Serve {
    /// `None` until [`Begin`], and again once drained.
    work: Option<Work>,
    queue: Queue,
    /// Set once the actor has drained; nothing starts after it.
    finished: bool,
    /// Where `execute` hears that serving is over.
    drained: Option<oneshot::Sender<()>>,
}

impl Serve {
    /// Spawns the actor, subscribed to [`Ticked`] **on the builder**, so no
    /// tick broadcast after this returns is missed.
    async fn spawn(runtime: &mut ActorRuntime, drained: oneshot::Sender<()>) -> ActorHandle {
        let mut builder = runtime.new_actor_with_name::<Serve>("serve".to_string());
        builder.model.drained = Some(drained);
        // Launch counts as a pass in progress: ticks wait until `Begin`.
        builder.model.queue.running = true;

        // `mutate_on`: ticks are taken in timeline order, one at a time.
        builder.mutate_on_sync::<Ticked>(|actor, envelope| {
            if actor.model.finished || actor.model.is_draining() {
                return;
            }
            if let Taken::Start(tick) = actor.model.queue.take(envelope.message().clone()) {
                actor.model.start(actor.handle(), tick);
            }
        });

        builder.mutate_on_sync::<Begin>(|actor, envelope| {
            if actor.model.finished || actor.model.work.is_some() {
                return;
            }
            actor.model.work = Some(envelope.message().0.clone());
            let owner = actor.handle().clone();
            actor.model.next(&owner);
        });

        builder.mutate_on_sync::<PassFinished>(|actor, _envelope| {
            let owner = actor.handle().clone();
            actor.model.next(&owner);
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

    /// Whether the process is draining. Unknown, so `false`, before `Begin`.
    fn is_draining(&self) -> bool {
        self.work
            .as_ref()
            .is_some_and(|work| (work.admission)() == AdmissionState::Draining)
    }

    /// The pass in progress — or launch — is over: drain, or start on the
    /// tick that waited.
    fn next(&mut self, owner: &ActorHandle) {
        if self.finished {
            return;
        }
        if self.is_draining() {
            self.finish();
            return;
        }
        if let Some((tick, folded)) = self.queue.finished() {
            if folded > 0 {
                self.say(&format!(
                    "serve: {folded} earlier tick(s) folded into tick {}",
                    tick.seq
                ));
            }
            self.start(owner, tick);
        }
    }

    /// Starts a pass on `tick` as work tracked by this actor.
    ///
    /// The pass always ends in [`PassFinished`], a panic included: a pass
    /// that died without saying so would leave every later tick waiting
    /// behind it, and a drain waiting for it for ever.
    fn start(&self, owner: &ActorHandle, tick: Ticked) {
        let Some(work) = self.work.clone() else {
            return;
        };
        let recipient = owner.clone();
        owner.tracker().spawn(async move {
            let seq = tick.seq;
            let pass = AssertUnwindSafe(async move { (work.pass)(tick).await }).catch_unwind();
            if pass.await.is_err() {
                (work.say)(&format!(
                    "serve: the pass for tick {seq} panicked; the next tick will try again"
                ));
            }
            recipient.send(PassFinished).await;
        });
    }

    /// Ends serving: no hold on the runtime, and the waiting `execute` is
    /// told.
    fn finish(&mut self) {
        self.finished = true;
        self.queue.discard();
        self.work = None;
        if let Some(drained) = self.drained.take() {
            let _ = drained.send(());
        }
    }

    fn say(&self, line: &str) {
        if let Some(work) = &self.work {
            (work.say)(line);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{EventTime, TickOrigin};
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;
    use tokio::sync::{mpsc, Notify};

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

    /// A `Serve` actor on a bare runtime, with a pass the test controls.
    struct Bench {
        runtime: ActorRuntime,
        serve: ActorHandle,
        /// The sequence number of each pass, as it starts.
        started: mpsc::UnboundedReceiver<u64>,
        /// Lets one waiting pass finish.
        release: Arc<Notify>,
        admission: Arc<AtomicU8>,
        drained: oneshot::Receiver<()>,
        work: Work,
    }

    const RUNNING: u8 = 0;
    const DRAINING: u8 = 1;
    /// The longest a wait here may take. Nothing waits this long unless it
    /// is stuck: a loaded CI runner has taken more than five seconds to
    /// print the backtrace of a pass that panics on purpose.
    const PATIENCE: Duration = Duration::from_secs(30);

    impl Bench {
        /// `panics` names the ticks whose pass panics instead of waiting.
        async fn new(panics: &'static [u64]) -> Self {
            let mut runtime = ActonApp::launch_async().await;
            let (drained, wait) = oneshot::channel();
            let serve = Serve::spawn(&mut runtime, drained).await;

            let (sender, started) = mpsc::unbounded_channel();
            let release = Arc::new(Notify::new());
            let admission = Arc::new(AtomicU8::new(RUNNING));
            let (gate, held) = (Arc::clone(&admission), Arc::clone(&release));
            let said = Arc::new(Mutex::new(Vec::<String>::new()));
            let work = Work {
                pass: Arc::new(move |tick: Ticked| {
                    let (sender, held) = (sender.clone(), Arc::clone(&held));
                    Box::pin(async move {
                        let _ = sender.send(tick.seq);
                        assert!(!panics.contains(&tick.seq), "pass {} panics", tick.seq);
                        held.notified().await;
                    })
                }),
                admission: Arc::new(move || match gate.load(Ordering::Relaxed) {
                    RUNNING => AdmissionState::Running,
                    _ => AdmissionState::Draining,
                }),
                say: Arc::new(move |line| said.lock().unwrap().push(line.to_string())),
            };
            Self {
                runtime,
                serve,
                started,
                release,
                admission,
                drained: wait,
                work,
            }
        }

        async fn begin(&self) {
            self.serve.send(Begin(self.work.clone())).await;
        }

        async fn tick(&self, seq: u64) {
            self.runtime.broker().broadcast(tick(seq)).await;
        }

        async fn next_pass(&mut self) -> u64 {
            tokio::time::timeout(PATIENCE, self.started.recv())
                .await
                .expect("a pass starts")
                .expect("the pass channel is open")
        }

        async fn no_pass(&mut self) {
            let waited =
                tokio::time::timeout(Duration::from_millis(200), self.started.recv()).await;
            assert!(waited.is_err(), "no pass should have started: {waited:?}");
        }

        async fn drained(&mut self) {
            tokio::time::timeout(PATIENCE, &mut self.drained)
                .await
                .expect("serve drains")
                .expect("serve says it drained");
        }
    }

    #[tokio::test]
    async fn a_tick_during_launch_runs_once_the_runtime_is_up() {
        let mut bench = Bench::new(&[]).await;
        // The socket answers before `execute` has handed over the work.
        bench.tick(1).await;
        bench.no_pass().await;

        bench.begin().await;
        assert_eq!(bench.next_pass().await, 1);
        bench.release.notify_one();
        bench.runtime.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn ticks_behind_a_pass_run_as_one_pass_on_the_latest() {
        let mut bench = Bench::new(&[]).await;
        bench.begin().await;
        bench.tick(1).await;
        assert_eq!(bench.next_pass().await, 1);

        bench.tick(2).await;
        bench.tick(3).await;
        bench.no_pass().await;

        bench.release.notify_one();
        assert_eq!(bench.next_pass().await, 3);
        bench.release.notify_one();
        bench.no_pass().await;
        bench.runtime.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_pass_that_panics_does_not_hold_up_later_ticks_or_a_drain() {
        let mut bench = Bench::new(&[1]).await;
        bench.begin().await;
        bench.tick(1).await;
        assert_eq!(bench.next_pass().await, 1);

        bench.tick(2).await;
        assert_eq!(bench.next_pass().await, 2);
        bench.release.notify_one();

        bench.admission.store(DRAINING, Ordering::Relaxed);
        bench.drained().await;
        bench.runtime.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_drain_lets_the_running_pass_finish_and_starts_no_more() {
        let mut bench = Bench::new(&[]).await;
        bench.begin().await;
        bench.tick(1).await;
        assert_eq!(bench.next_pass().await, 1);
        bench.tick(2).await;

        bench.admission.store(DRAINING, Ordering::Relaxed);
        // Still running its pass, so not drained yet.
        let early = tokio::time::timeout(Duration::from_millis(1500), &mut bench.drained).await;
        assert!(early.is_err(), "serve drained under a running pass");

        bench.release.notify_one();
        bench.drained().await;
        bench.no_pass().await;
        bench.runtime.shutdown_all().await.unwrap();
    }
}
