//! Where a turn came from.
//!
//! Most turns come from a caller: an application, a conversation, the CLI.
//! Some are run by an [`Agent`](crate::agent::Agent), and some of those were
//! asked for by another turn through a
//! [`Delegate`](crate::agent::Delegate). The turn carries that with it, so
//! the approval hook, the audit trail and the run record can say whose work
//! a call was.

use crate::policy::TurnCounts;
use crate::types::{ConversationId, TurnId};
use acton_reactive::prelude::*;

/// Who runs a turn, and on whose behalf.
#[derive(Debug, Clone, Default)]
pub(crate) struct Origin {
    /// The agent running the turn. `None` for a turn no agent runs.
    pub(crate) agent: Option<String>,
    /// The call that asked for the turn. `None` unless it was delegated.
    pub(crate) delegation: Option<Delegation>,
    /// Whether the turn's requests wait for room under a spending cap
    /// instead of being refused, see
    /// [`PromptBuilder::wait_for_room`](super::PromptBuilder::wait_for_room).
    /// A turn it delegates does the same.
    pub(crate) waits_for_room: bool,
}

impl Origin {
    /// How many delegations lie between this turn and the one a caller
    /// started. Zero for that turn itself.
    pub(crate) fn depth(&self) -> usize {
        self.delegation
            .as_ref()
            .map_or(0, |delegation| delegation.depth)
    }

    /// The turn that delegated this one.
    pub(crate) fn delegated_by(&self) -> Option<&TurnId> {
        self.delegation.as_ref().map(|delegation| &delegation.by)
    }

    /// The turn a caller started that this one works for, through any
    /// number of delegations.
    pub(crate) fn begun_by(&self) -> Option<&TurnId> {
        self.delegation
            .as_ref()
            .map(|delegation| &delegation.begun_by)
    }
}

/// The tool call a delegated turn answers to.
#[derive(Debug, Clone)]
pub(crate) struct Delegation {
    /// The turn that made the call.
    pub(crate) by: TurnId,
    /// The turn at the start of the chain, which a caller started.
    pub(crate) begun_by: TurnId,
    /// The conversation that turn belongs to, through any number of
    /// delegations. A question about a tool of the delegated turn is for
    /// the person in that conversation.
    pub(crate) conversation: Option<ConversationId>,
    /// The delegated turn's depth: one when a caller's own turn delegated it.
    pub(crate) depth: usize,
    /// The call itself, which is an actor. It hears when one of the
    /// delegated turn's tools waits on an approval.
    pub(crate) call: ActorHandle,
    /// The turn that keeps the counts the tool policy caps, for itself and
    /// every turn below it. `None` when no turn above does, and then the
    /// delegated turn keeps them.
    pub(crate) keeper: Option<ActorHandle>,
    /// What the delegating turn and everything above it had used when the
    /// call was made, this call included. Where the delegated turn's counts
    /// start when it keeps them itself.
    pub(crate) counts: TurnCounts,
    /// Whether the delegating turn's requests wait for room under a cap, and
    /// so those of the delegated one.
    pub(crate) waits_for_room: bool,
}
