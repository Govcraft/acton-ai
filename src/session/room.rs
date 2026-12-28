//! How full a chat is: its history against the room the model has for it.
//!
//! The engine measures it before each request of a turn. That holds for the
//! model that was asked, so nothing is known once another one is to answer,
//! until that one has been asked.

use super::chat::{publish, ChatSession};
use crate::messages::TurnLifecycle;
use crate::providers::ProviderInfo;
use crate::record::HistoryRoom;
use crate::types::TurnId;
use acton_reactive::prelude::*;

/// What is known of the room in one open chat.
#[derive(Clone, Debug, Default)]
pub(super) struct Gauge {
    room: Option<HistoryRoom>,
    /// What the next question goes to: the provider's name and the model's.
    asks: Option<(String, String)>,
    /// Whether [`turn`](Self::turn) says nothing any more of what the next
    /// question finds.
    outdated: bool,
    /// The turn that runs, or the one that ended last. Its last measure can
    /// arrive after its end, which comes another way.
    turn: Option<TurnId>,
}

impl Gauge {
    /// The chat runs `turn`.
    pub(super) fn runs(&mut self, turn: &TurnId) {
        if self.turn.as_ref() != Some(turn) {
            self.turn = Some(turn.clone());
            self.outdated = false;
        }
    }

    /// The next question goes to `asks`. A turn that runs goes on with the
    /// model before.
    pub(super) fn answered_by(&mut self, asks: Option<&ProviderInfo>) {
        let same = self.asks.as_ref().map(|(name, model)| (name, model))
            == asks.map(|asks| (&asks.name, &asks.model));
        if same {
            return;
        }
        self.asks = asks.map(|asks| (asks.name.clone(), asks.model.clone()));
        self.starts_over();
    }

    /// The history or the model is another one than the one that was
    /// measured, and what is still to come of this turn is of the old one.
    pub(super) fn starts_over(&mut self) {
        self.room = None;
        self.outdated = true;
    }

    pub(super) const fn room(&self) -> Option<HistoryRoom> {
        self.room
    }

    /// Whether it counts for this chat.
    fn measured(&mut self, turn: &TurnId, room: HistoryRoom) -> bool {
        let counts = !self.outdated && self.turn.as_ref() == Some(turn);
        if counts {
            self.room = Some(room);
        }
        counts
    }
}

pub(super) fn handlers(chat: &mut ManagedActor<Idle, ChatSession>) {
    // The engine tells of every turn it runs, those of agents and other
    // chats too.
    chat.mutate_on_sync::<TurnLifecycle>(|actor, ctx| {
        let TurnLifecycle::ContextMeasured {
            turn_id,
            history_tokens,
            history_room,
            ..
        } = ctx.message()
        else {
            return;
        };
        let room = HistoryRoom {
            used: *history_tokens,
            available: *history_room,
        };
        if actor.model.carried.gauge.measured(turn_id, room) {
            publish(&mut actor.model);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::ProviderLocation;

    const HALF: HistoryRoom = HistoryRoom {
        used: 50,
        available: 100,
    };

    fn model(name: &str, model: &str) -> ProviderInfo {
        ProviderInfo {
            name: name.to_string(),
            model: model.to_string(),
            service: name.to_string(),
            is_default: false,
            location: ProviderLocation::ThisMachine,
            context_window: None,
            reasoning_efforts: Vec::new(),
            thinking: None,
            uses_chatgpt_plan: false,
        }
    }

    /// A chat on `local/small` that runs a turn.
    fn running() -> (Gauge, TurnId) {
        let (mut gauge, turn) = (Gauge::default(), TurnId::new());
        gauge.answered_by(Some(&model("local", "small")));
        gauge.runs(&turn);
        (gauge, turn)
    }

    #[test]
    fn another_model_has_a_room_of_its_own() {
        for other in [model("local", "large"), model("hosted", "small")] {
            let (mut gauge, turn) = running();
            assert!(gauge.measured(&turn, HALF));
            gauge.answered_by(Some(&model("local", "small")));
            assert_eq!(gauge.room(), Some(HALF));

            gauge.answered_by(Some(&other));
            assert_eq!(gauge.room(), None);
            let next = TurnId::new();
            gauge.runs(&next);
            assert!(gauge.measured(&next, HALF));
            assert_eq!(gauge.room(), Some(HALF));
        }
    }

    /// The end of a turn does not wait for what was measured in it, and a
    /// quick turn is over first.
    #[test]
    fn a_measure_that_arrives_after_its_turn_ended_counts() {
        let (mut gauge, ended) = running();
        // Nothing runs any more, and the gauge is told of no other turn.
        assert!(gauge.measured(&ended, HALF));
        assert_eq!(gauge.room(), Some(HALF));

        // It does not count any more once another turn runs.
        gauge.runs(&TurnId::new());
        let late = HistoryRoom { used: 1, ..HALF };
        assert!(!gauge.measured(&ended, late));
        assert!(!gauge.measured(&TurnId::new(), late));
        assert_eq!(gauge.room(), Some(HALF));
    }

    #[test]
    fn a_turn_from_before_a_change_says_nothing_of_what_comes_after_it() {
        // The turn goes on with the model it began with.
        let (mut moved, turn) = running();
        moved.measured(&turn, HALF);
        moved.answered_by(Some(&model("local", "large")));
        // Told again of the same turn, as with every piece of an answer.
        moved.runs(&turn);
        assert!(!moved.measured(&turn, HALF));
        assert_eq!(moved.room(), None);

        // Cleared or taken back.
        let (mut anew, ended) = running();
        anew.starts_over();
        assert!(!anew.measured(&ended, HALF));
        assert_eq!(anew.room(), None);
    }
}
