use crate::{
    next_round, recover, Call, Error, Outcome, Progress, Recovery, Reply, Request, Response, Round,
    TurnKey,
};

mod checkpoint;
pub use checkpoint::Checkpoint;

/// Hard caps chosen by device policy for this turn.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Limits {
    rounds: u16,
    calls: u16,
}

impl Limits {
    /// Allow at least one model round. Zero calls permits inference only.
    /// Refusals count toward the call limit. Retries share the original slot.
    pub fn new(max_rounds: u16, max_calls: u16) -> Result<Self, Error> {
        if max_rounds == 0 {
            return Err(Error::InvalidLimits);
        }
        Ok(Self {
            rounds: max_rounds,
            calls: max_calls,
        })
    }

    /// Maximum number of model rounds, including the final answer.
    #[must_use]
    pub const fn rounds(self) -> u16 {
        self.rounds
    }

    /// Maximum proposals considered in all rounds combined.
    #[must_use]
    pub const fn calls(self) -> u16 {
        self.calls
    }
}

/// The device's decision about the exact current proposal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Decision {
    /// Run on-device after the corresponding `Started` checkpoint commits.
    Local {
        /// Whether repeating an interrupted operation is safe. Choose this
        /// from the local implementation, independently of model output.
        idempotent: bool,
    },
    /// Authorize this one invocation through the host's tool policy.
    Delegate,
    /// Refuse this call and continue with the remaining proposals.
    Refuse,
}

/// Why the device stopped driving this turn.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stop {
    /// The final answer is in host history.
    Answered,
    /// The device cancelled the turn.
    Cancelled,
    /// Continuing would exceed the model round limit.
    RoundLimit,
    /// Another proposal would exceed the total call limit.
    CallLimit,
    /// The host could not validate the model proposal.
    InvalidProposal,
}

/// The sole outstanding operation. Polling never advances the turn.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Command {
    /// Commit this exact checkpoint durably, then call [`Turn::saved`].
    Save(Checkpoint),
    /// Send or retry this request to the same turn host.
    Request(Request),
    /// Validate the code and input against current device policy.
    Review(Call),
    /// A local invocation has its permit and is awaiting completion.
    Waiting,
    /// Terminal state, including after recovery.
    Finished(Stop),
}

/// Permission to execute one approved local tool, issued only after its
/// start is recorded. Consume it with [`Turn::complete`].
#[must_use = "a local effect needs an outcome or explicit cancellation"]
#[derive(Debug)]
pub struct Execution(Call);

impl Execution {
    /// The exact proposal for the authorized invocation.
    #[must_use]
    pub const fn call(&self) -> Call {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Phase {
    Send(Request),
    Review { call: Call, interrupted: bool },
    Started { call: Call, idempotent: bool },
    Finished(Round, Stop),
}

impl Phase {
    fn round(self) -> Round {
        match self {
            Self::Send(request) => request.round(),
            Self::Review { call, .. } | Self::Started { call, .. } => call.round(),
            Self::Finished(round, _) => round,
        }
    }

    fn resume(self) -> Self {
        let (call, progress, idempotent) = match self {
            Self::Review {
                call,
                interrupted: false,
            } => (call, Progress::Pending, false),
            Self::Started { call, idempotent } => (call, Progress::Started, idempotent),
            Self::Send(Request::Report(call, outcome)) => {
                (call, Progress::Completed(outcome), false)
            }
            _ => return self,
        };
        match recover(progress, idempotent) {
            Recovery::Review => Self::Review {
                call,
                interrupted: progress == Progress::Started,
            },
            Recovery::UseStored(outcome) => Self::Send(Request::Report(call, outcome)),
            Recovery::Uncertain => Self::Send(Request::Report(call, Outcome::Uncertain)),
        }
    }
}

/// Bounded turn controller. A deployment must keep a single live writer per
/// turn and restore only the latest committed checkpoint. Assign a fresh
/// key before admitting another prompt.
#[derive(Debug)]
pub struct Turn {
    phase: Phase,
    limits: Limits,
    calls: u16,
    dirty: bool,
}

impl Turn {
    /// Start with a save before the first inference.
    #[must_use]
    pub fn new(key: TurnKey, limits: Limits) -> Self {
        Self {
            phase: Phase::Send(Request::Infer(Round { key, number: 1 })),
            limits,
            calls: 0,
            dirty: true,
        }
    }

    /// Resume the latest committed image, checking identity, limits and
    /// integrity. An interrupted local call requires renewed authorization
    /// if safe to repeat. Otherwise the host receives [`Outcome::Uncertain`].
    pub fn restore(key: TurnKey, limits: Limits, bytes: &[u8]) -> Result<Self, Error> {
        let (phase, calls) =
            Checkpoint::read(key, limits, bytes).map_err(|_| Error::InvalidCheckpoint)?;
        let resumed = phase.resume();
        Ok(Self {
            phase: resumed,
            limits,
            calls,
            dirty: resumed != phase,
        })
    }

    /// Inspect the next action. Save failures leave the save outstanding.
    #[must_use]
    pub fn command(&self) -> Command {
        if self.dirty {
            return Command::Save(Checkpoint::of(self));
        }
        match self.phase {
            Phase::Send(request) => Command::Request(request),
            Phase::Review { call, .. } => Command::Review(call),
            Phase::Started { .. } => Command::Waiting,
            Phase::Finished(_, why) => Command::Finished(why),
        }
    }

    /// Acknowledge exactly the outstanding image after durable commit.
    /// Only one acknowledgement may yield a local execution permit.
    pub fn saved(&mut self, checkpoint: &Checkpoint) -> Result<Option<Execution>, Error> {
        if !self.dirty || *checkpoint != Checkpoint::of(self) {
            return Err(Error::UnexpectedSave);
        }
        self.dirty = false;
        Ok(match self.phase {
            Phase::Started { call, .. } => Some(Execution(call)),
            _ => None,
        })
    }

    /// Consume a reply only if it echoes the outstanding request in full.
    pub fn accept(&mut self, response: Response) -> Result<(), Error> {
        if self.dirty || self.phase != Phase::Send(response.request()) {
            return Err(Error::UnexpectedEvent);
        }
        let round = response.request().round();
        self.phase = match response.reply() {
            Reply::Answer => Phase::Finished(round, Stop::Answered),
            Reply::Invalid => Phase::Finished(round, Stop::InvalidProposal),
            Reply::NextRound => {
                match next_round(usize::from(round.number), usize::from(self.limits.rounds)) {
                    Some(number) => Phase::Send(Request::Infer(Round {
                        number: number as u16,
                        ..round
                    })),
                    None => Phase::Finished(round, Stop::RoundLimit),
                }
            }
            Reply::Tool { .. } if self.calls >= self.limits.calls => {
                Phase::Finished(round, Stop::CallLimit)
            }
            Reply::Tool { .. } => {
                let call = response.proposal().ok_or(Error::InvalidFrame)?;
                self.calls += 1;
                Phase::Review {
                    call,
                    interrupted: false,
                }
            }
        };
        self.dirty = true;
        Ok(())
    }

    /// Apply local policy for a pending proposal. On a recovered attempt,
    /// refusing another run reports uncertainty about the first attempt.
    pub fn decide(&mut self, call: Call, decision: Decision) -> Result<(), Error> {
        let Phase::Review {
            call: pending,
            interrupted,
        } = self.phase
        else {
            return Err(Error::UnexpectedEvent);
        };
        if self.dirty || pending != call {
            return Err(Error::UnexpectedEvent);
        }
        self.phase = match decision {
            Decision::Refuse => {
                let outcome = if interrupted {
                    Outcome::Uncertain
                } else {
                    Outcome::Refused
                };
                Phase::Send(Request::Report(call, outcome))
            }
            Decision::Delegate | Decision::Local { idempotent: false } if interrupted => {
                return Err(Error::UnsafeRetry);
            }
            Decision::Delegate => Phase::Send(Request::Delegate(call)),
            Decision::Local { idempotent } => Phase::Started { call, idempotent },
        };
        self.dirty = true;
        Ok(())
    }

    /// Supply the result of this turn's in-flight local operation.
    pub fn complete(&mut self, permit: Execution, outcome: Outcome) -> Result<(), Error> {
        let Phase::Started { call, .. } = self.phase else {
            return Err(Error::UnexpectedEvent);
        };
        if self.dirty || permit.0 != call || outcome == Outcome::Refused {
            return Err(Error::UnexpectedEvent);
        }
        self.phase = Phase::Send(Request::Report(call, outcome));
        self.dirty = true;
        Ok(())
    }

    /// Stop issuing commands and reject late replies. Commit the terminal
    /// image. A previously issued operation may already have taken effect.
    pub fn cancel(&mut self) {
        if !matches!(self.phase, Phase::Finished(..)) {
            self.phase = Phase::Finished(self.phase.round(), Stop::Cancelled);
            self.dirty = true;
        }
    }
}
