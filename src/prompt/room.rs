//! Waiting for room under a spending cap, and saying so.

use super::tool_call::Deliberating;
use crate::accounting::allowances::Under;
use crate::accounting::{BudgetDecision, ReserveBudget, ReserveIfRoom, ReserveInTurn};
use crate::facade::ActonAI;
use crate::messages::TurnLifecycle;
use crate::prompt::Origin;
use crate::tell;
use crate::types::TurnId;
use acton_reactive::prelude::*;
use std::time::Duration;

/// How long a request waits for room under a cap: as long as those on their
/// way take.
///
/// A year stands in for "no limit". Each of them ends by its own limits, and
/// a caller that leaves gives up its place.
const PATIENCE: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// How the requests of one turn wait for room, when they may wait.
#[derive(Clone, Debug)]
pub(crate) struct RoomWait {
    broker: BrokerRef,
    turn: TurnId,
    begun_by: Option<TurnId>,
    /// The tool call that delegated the turn. The wait is no part of the
    /// time its task is given.
    above: Option<ActorHandle>,
}

impl RoomWait {
    /// How the requests of `turn` wait. `None` when they are refused instead.
    pub(super) fn of(origin: &Origin, turn: &TurnId, runtime: &ActonAI) -> Option<Self> {
        origin.waits_for_room.then(|| Self {
            broker: runtime.runtime().broker(),
            turn: turn.clone(),
            begun_by: origin.begun_by().cloned(),
            above: origin.delegation.as_ref().map(|above| above.call.clone()),
        })
    }

    /// Asks `accountant` to let a request go, and waits for room if there is
    /// none beside the others on their way.
    ///
    /// Whoever is told of the wait is told of its end too, unless the turn
    /// ends first.
    pub(super) async fn ask(
        &self,
        accountant: &ActorHandle,
        request: ReserveBudget,
        under: Under,
    ) -> Result<BudgetDecision, AskError> {
        let at_once = accountant
            .ask(ReserveIfRoom(request.clone(), under.clone()))
            .await?;
        if !matches!(at_once, BudgetDecision::OthersOnTheirWay(_)) {
            return Ok(at_once);
        }
        self.began().await;
        let in_turn = ReserveInTurn(request, under);
        let answer = accountant.ask_with_timeout(in_turn, PATIENCE).await;
        self.is_over().await;
        answer
    }

    async fn began(&self) {
        self.hold_the_clock(true).await;
        let (turn_id, begun_by) = (self.turn.clone(), self.begun_by.clone());
        self.broker
            .broadcast(TurnLifecycle::WaitingForRoom { turn_id, begun_by })
            .await;
    }

    async fn is_over(&self) {
        let (turn_id, begun_by) = (self.turn.clone(), self.begun_by.clone());
        self.broker
            .broadcast(TurnLifecycle::WaitForRoomOver { turn_id, begun_by })
            .await;
        self.hold_the_clock(false).await;
    }

    async fn hold_the_clock(&self, waiting: bool) {
        if let Some(above) = &self.above {
            tell::while_running(above, Deliberating { waiting }).await;
        }
    }
}
