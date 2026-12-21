#![no_std]
#![forbid(unsafe_code, missing_docs)]

//! A bounded turn controller with ordered checkpoints and a typed actor port.
//!
//! The controller owns budgets, policy and recovery. The actor behind the port
//! owns history, model access, host tools and the durable reply for each request.
//! Bind it to a mailbox or authenticated gateway outside the decision loop.
//! A checkpoint of a pending request is also the outbound intent. Recovery
//! sends that same request to the same logical turn host. Never reuse a turn
//! key, start a blank host for a live key, or retry an uncertain external effect
//! unless the receiving service can reconcile it.

mod port;
pub use port::{Answer, Step};

use acton_ai_core::Turn;
pub use acton_ai_core::{
    Call, Checkpoint, Command, Decision, Limits, Outcome, Request, Response, Stop, TurnKey,
};
use acton_core::{
    routing::{self, ActorRef, Exchange},
    storage::{self, Flash, Journal, Scope},
};
use core::{fmt, future::Future};

/// Local decisions and actions. Check the tool's exact input and safe
/// retry policy on the device, including when recovering after a reset.
pub trait Tools {
    /// Approve an on-device effect, delegate to the host or refuse.
    fn decide(&mut self, call: Call) -> Decision;

    /// Called only after the permit is durable. Return an explicit outcome.
    fn execute(&mut self, call: Call) -> impl Future<Output = Outcome>;
}

/// A failed step. The last committed checkpoint remains authoritative.
#[derive(Debug, Eq, PartialEq)]
pub enum Error<E> {
    /// A request failed or its result is uncertain.
    Actor(routing::Error),
    /// Reload the partition before continuing after an I/O error.
    Storage(storage::Error<E>),
    /// A late answer or invalid local policy decision.
    Turn(acton_ai_core::Error),
    /// Interrupted while awaiting a local effect. Restore its checkpoint.
    Interrupted,
}

impl<E> From<storage::Error<E>> for Error<E> {
    fn from(error: storage::Error<E>) -> Self {
        Self::Storage(error)
    }
}
impl<E> From<acton_ai_core::Error> for Error<E> {
    fn from(error: acton_ai_core::Error) -> Self {
        Self::Turn(error)
    }
}
impl<E> From<routing::Error> for Error<E> {
    fn from(error: routing::Error) -> Self {
        Self::Actor(error)
    }
}
impl<E: fmt::Display> fmt::Display for Error<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Actor(e) => e.fmt(f),
            Self::Storage(e) => e.fmt(f),
            Self::Turn(e) => e.fmt(f),
            Self::Interrupted => f.write_str("restore the interrupted local operation"),
        }
    }
}
impl<E: core::error::Error + 'static> core::error::Error for Error<E> {}

/// One serialized turn and its two-bank flash journal.
pub struct Agent<F> {
    turn: Turn,
    journal: Journal<F, { Checkpoint::LEN }>,
}

impl<F: Flash> Agent<F> {
    /// Bind a new identity to an erased partition and save the initial intent.
    pub fn create(
        flash: F,
        scope: Scope,
        key: TurnKey,
        limits: Limits,
    ) -> Result<Self, Error<F::Error>> {
        let mut turn = Turn::new(key, limits);
        let Command::Save(checkpoint) = turn.command() else {
            return Err(Error::Interrupted);
        };
        let journal = Journal::create(flash, scope, checkpoint.as_bytes())?;
        if turn.saved(&checkpoint)?.is_some() {
            return Err(Error::Interrupted);
        }
        Ok(Self { turn, journal })
    }

    /// Resume exactly one known turn with its original limits.
    pub fn resume(
        flash: F,
        scope: Scope,
        key: TurnKey,
        limits: Limits,
    ) -> Result<Self, Error<F::Error>> {
        let journal = Journal::resume(flash, scope)?;
        let turn = Turn::restore(key, limits, journal.load()?)?;
        Ok(Self { turn, journal })
    }

    /// Run until a durable terminal state, transport interruption, or error.
    ///
    /// The same call site works with local and remote bindings. The turn host
    /// must save dispatch intent and cache each reply under its exact request.
    /// A routine network failure leaves the pending request unchanged.
    /// After dropping the future in a local effect, resume from the journal.
    pub async fn run<T: Exchange, const MAX: usize, const N: usize>(
        &mut self,
        host: &mut ActorRef<'_, '_, Step, T, MAX, N>,
        tools: &mut impl Tools,
    ) -> Result<Stop, Error<F::Error>> {
        loop {
            match self.turn.command() {
                Command::Save(checkpoint) => {
                    self.journal.store(checkpoint.as_bytes())?;
                    if let Some(permit) = self.turn.saved(&checkpoint)? {
                        let outcome = tools.execute(permit.call()).await;
                        self.turn.complete(permit, outcome)?;
                    }
                }
                Command::Request(request) => {
                    let Answer(response) = host.ask(Step(request)).await?;
                    self.turn.accept(response)?;
                }
                Command::Review(call) => self.turn.decide(call, tools.decide(call))?,
                Command::Waiting => return Err(Error::Interrupted),
                Command::Finished(stop) => return Ok(stop),
            }
        }
    }

    /// Persist cancellation. An admitted effect may still need reconciliation.
    pub fn cancel(&mut self) -> Result<(), Error<F::Error>> {
        self.turn.cancel();
        if let Command::Save(checkpoint) = self.turn.command() {
            self.journal.store(checkpoint.as_bytes())?;
            if self.turn.saved(&checkpoint)?.is_some() {
                return Err(Error::Interrupted);
            }
        }
        Ok(())
    }

    /// Return the backing partition without erasing the committed state.
    pub fn into_flash(self) -> F {
        self.journal.into_flash()
    }
}
