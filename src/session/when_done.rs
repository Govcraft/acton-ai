//! A chat that goes on without the person, and closes once its work is over.
//!
//! A person can leave a chat while it works. Told to [close when it is
//! done](CloseWhenDone), it stops nothing: the turn that runs ends, what
//! waits behind it goes, and then the session lets go of the chat as it
//! does for [`Close`](super::chat::Close).
//!
//! It never closes over something. While a question waits for the person,
//! while messages wait that do not go by themselves, and while the store has
//! not taken everything, it stays open, and
//! [`View::still_open`](super::view::View::still_open) says why. Whoever
//! leaves the chat goes on holding a [`Presence`](super::asked::Presence) if
//! the person can still be asked. Without one, a call that needs a yes is
//! refused and the chat goes on.
//!
//! A person who comes back [takes it back](StayOpen). The answer says whether
//! the chat stays, because it may have begun to close a moment before.
//!
//! What the session does not know of can hold the chat open too: whoever has
//! such work keeps a [`HeldOpen`] for as long as it lasts. So does a second
//! front end that shows the chat.

use super::chat::{apply, Chat, ChatSession, Doing};
use super::choices;
use super::rules::{Event, Outside};
use super::view::StillOpen;
use crate::prompt::BackgroundTurn;
use acton_reactive::prelude::*;
use tokio::sync::watch;

/// To the session: close by yourself, once nothing keeps the chat open.
///
/// Until then it takes everything it took before. What the store refused is
/// tried once more, each time this is sent. The answer is
/// [`ClosesWhenDone`]. [`Session::close_when_done`] sends it.
///
/// [`Session::close_when_done`]: super::sessions::Session::close_when_done
#[acton_message]
pub struct CloseWhenDone;

/// Reply to [`CloseWhenDone`].
#[acton_message]
pub struct ClosesWhenDone {
    /// What keeps the chat open for now. `None` when it closes.
    pub still_open: Option<StillOpen>,
}

impl Request for CloseWhenDone {
    type Response = ClosesWhenDone;
}

/// To the session: do not close by yourself after all.
///
/// The answer is [`StaysOpen`]. A session that has closed gives none.
/// [`Session::stay_open`] sends it, and minds both.
///
/// [`Session::stay_open`]: super::sessions::Session::stay_open
#[acton_message]
pub struct StayOpen;

/// Reply to [`StayOpen`].
#[acton_message]
pub struct StaysOpen {
    /// Whether it does. `false` when it had begun to close. Nothing takes
    /// that back, and the chat can be opened again once it is over.
    pub stays: bool,
}

impl Request for StayOpen {
    type Response = StaysOpen;
}

/// To the session: there is a new [`HeldOpen`].
#[acton_message]
pub(super) struct HoldOpen;

impl Request for HoldOpen {
    type Response = StaysOpen;
}

/// To itself: there was a moment with no [`HeldOpen`].
#[acton_message]
struct NobodyHolds;

/// Somebody has work for the chat that its session does not know of.
///
/// [`Session::hold_open`](super::sessions::Session::hold_open) gives it. A
/// chat that is to [close when it is done](CloseWhenDone) does not while
/// there is one. When the last is dropped it does, if nothing else keeps it
/// open.
#[derive(Debug)]
#[must_use = "the chat may close once it is dropped"]
pub struct HeldOpen {
    _held: watch::Receiver<()>,
}

impl HeldOpen {
    pub(super) fn of(holders: &watch::Sender<()>) -> Self {
        Self {
            _held: holders.subscribe(),
        }
    }
}

pub(super) fn handlers(chat: &mut ManagedActor<Idle, ChatSession>) {
    chat.mutate_on::<CloseWhenDone>(|actor, ctx| {
        if !actor.model.rules.is_closing() {
            // Another try for these too.
            choices::save(actor);
        }
        let (mut doing, _) = apply(actor, |_| Event::CloseWhenDone);
        let still_open = actor.model.rules.view().still_open;
        let asker = ctx.reply_envelope();
        doing.then(async move { asker.send(ClosesWhenDone { still_open }).await });
        doing.all()
    });
    chat.mutate_on::<StayOpen>(|actor, ctx| {
        let doing = apply(actor, |_| Event::StayOpen).0;
        whether_it_stays(actor, doing, ctx.reply_envelope()).all()
    });
    chat.mutate_on::<HoldOpen>(|actor, ctx| {
        watch(actor);
        let doing = look(actor);
        whether_it_stays(actor, doing, ctx.reply_envelope()).all()
    });
    chat.mutate_on::<NobodyHolds>(|actor, _| {
        actor.model.held_open = None;
        // Somebody may have come since.
        watch(actor);
        look(actor).all()
    });
}

fn whether_it_stays(actor: &Chat, mut doing: Doing, asker: OutboundEnvelope) -> Doing {
    let stays = !actor.model.rules.is_closing();
    doing.then(async move { asker.send(StaysOpen { stays }).await });
    doing
}

/// What keeps the chat open besides what its rules know.
pub(super) fn outside(chat: &ChatSession) -> Outside {
    let setup = chat.setup();
    let stored = chat.carried.choices.as_deref();
    Outside {
        held_open: setup.holders.receiver_count() > 0,
        choices: chat.choices.kept(&setup, stored),
    }
}

/// Lets the rules see whether that has changed.
pub(super) fn look(actor: &mut Chat) -> Doing {
    let outside = outside(&actor.model);
    apply(actor, |_| Event::Outside(outside)).0
}

/// Waits for the last one to go who holds the chat open, if anybody does.
pub(super) fn watch(actor: &mut Chat) {
    let setup = actor.model.setup();
    let holders = setup.holders.clone();
    let is_open = setup.stage.borrow().is_open();
    if !is_open || holders.receiver_count() == 0 || actor.model.held_open.is_some() {
        return;
    }
    let gone = async move {
        holders.closed().await;
        NobodyHolds
    };
    let me = actor.handle().clone();
    actor.model.held_open = Some(BackgroundTurn::start(&me, gone));
}
