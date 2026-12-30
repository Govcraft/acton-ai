//! Which other chats work while this one is open.
//!
//! The chats of a runtime share its workspace, so two that work at the same
//! time can change the same files. Nothing is locked and nothing is refused:
//! [`View::others_at_work`](super::view::View::others_at_work) names the
//! others, and a front end can say so where the person answers a call.
//!
//! Each session tells [`Sessions`](super::sessions::Sessions) when it begins
//! and ends to work. That one keeps the list, and every session listens to
//! it, so that it never waits for one of them.

use super::chat::{publish, Chat, ChatSession, Doing};
use crate::prompt::BackgroundTurn;
use crate::types::ConversationId;
use acton_reactive::prelude::*;
use std::sync::Arc;
use tokio::sync::watch;

/// The chats at work, the one that began first in front.
pub(super) type AtWork = Arc<[ConversationId]>;

/// From a session: whether something of its chat runs that can change files.
#[acton_message]
pub(super) struct ChatWorks {
    pub(super) conversation: ConversationId,
    /// Which of its sessions.
    pub(super) number: usize,
    pub(super) works: bool,
}

/// To itself: another list of the chats at work.
#[acton_message]
struct OthersChanged;

/// What a session knows of the others.
#[derive(Debug, Default)]
pub(super) struct Beside {
    at_work: Option<watch::Receiver<AtWork>>,
    /// All of them but this chat.
    pub(super) others: AtWork,
    watching: Option<BackgroundTurn>,
    /// What this run of the actor has told of its own chat.
    told: Option<bool>,
}

impl Beside {
    pub(super) fn of(at_work: watch::Receiver<AtWork>) -> Self {
        Self {
            at_work: Some(at_work),
            ..Self::default()
        }
    }

    /// Listens to the others no more. What is known of them stays. Returns
    /// what is to be ended.
    pub(super) fn wait_for_nothing(&mut self) -> Option<BackgroundTurn> {
        self.at_work = None;
        self.watching.take()
    }
}

pub(super) fn handlers(chat: &mut ManagedActor<Idle, ChatSession>) {
    chat.mutate_on_sync::<OthersChanged>(|actor, _| {
        let before = Arc::clone(&actor.model.beside.others);
        watch(actor);
        if actor.model.beside.others != before {
            publish(&mut actor.model);
        }
    });
}

/// All that work but the chat itself.
fn others(at_work: &AtWork, own: &ConversationId) -> AtWork {
    at_work.iter().filter(|id| *id != own).cloned().collect()
}

/// Reads which others work now, and waits until it is not the same ones.
pub(super) fn watch(actor: &mut Chat) {
    let me = actor.handle().clone();
    let own = actor.model.setup().conversation.id().clone();
    let beside = &mut actor.model.beside;
    let Some(at_work) = &mut beside.at_work else {
        return;
    };
    let known = others(&at_work.borrow_and_update(), &own);
    beside.others = Arc::clone(&known);
    let mut at_work = at_work.clone();
    let changed = async move {
        let news = at_work.wait_for(|now| others(now, &own) != known).await;
        if news.map(drop).is_err() {
            // Whoever keeps the list has stopped, and stops this too.
            std::future::pending::<()>().await;
        }
        OthersChanged
    };
    beside.watching = Some(BackgroundTurn::start(&me, changed));
}

/// Tells of this chat, when it began or ended to work.
pub(super) fn tell(actor: &mut Chat, doing: &mut Doing) {
    let works = actor.model.rules.works();
    if actor.model.beside.told.replace(works) == Some(works) {
        return;
    }
    let setup = actor.model.setup();
    let told = ChatWorks {
        conversation: setup.conversation.id().clone(),
        number: actor.model.number,
        works,
    };
    doing.then(async move { setup.sessions.send(told).await });
}
