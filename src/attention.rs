//! When to call a person back to a conversation.
//!
//! Someone who starts a long piece of work looks at something else
//! meanwhile. They want to hear that the model needs an answer, or is
//! done, and nothing when they are there anyway. Which of these is worth
//! telling, and when, is decided here. How it is told is the front end's:
//! a terminal rings or sends its notification codes, a desktop app shows a
//! notification of the system.
//!
//! A front end sends the actor behind [`Attention`] what happens, each as
//! a [`Happening`]: work began or ended, a question went up or was
//! answered, the person left the window, came back or used the keyboard.
//! The actor broadcasts
//!
//! - a [`Notice`] when the person should be told something, once for each
//!   question and each piece of work, and
//! - a [`StandingChanged`] whenever a conversation stands differently, for
//!   the title of a tab or a mark in a list.
//!
//! Neither holds anything that a person, a model or a tool wrote. A
//! notification can show on a locked screen.
//!
//! # The rules
//!
//! - A question is told once it has been open for a few seconds and the
//!   person is away. Someone who was there for those seconds has seen it,
//!   and is not told when they leave.
//! - Work is told at its end when it took [`LONG_WORK`] or longer and the
//!   person is away. Work that is followed at once by more, as with
//!   messages that waited, is told at the end of the last. Work the person
//!   stopped is not told.
//! - Someone who is in the application and at another conversation,
//!   [`Presence::Elsewhere`], is told nothing: the application shows how
//!   each one [stands](Standing). A question they have not been to is told
//!   once they leave the application.
//! - A front end that cannot tell whether its window is in use says so with
//!   [`Presence::Unknown`]. The person then counts as away once the
//!   keyboard has been still for [`STILL`].
//!
//! ```
//! use acton_ai::attention::{Happened, Presence, Standing, Watch, WorkEnd};
//! use std::time::{Duration, Instant};
//!
//! let began = Instant::now();
//! let mut watch = Watch::new(began);
//! watch.happened(Happened::Presence(Presence::Away), began);
//! watch.happened(Happened::WorkBegan, began);
//! assert_eq!(watch.standing(), Standing::Working);
//!
//! let ended = began + Duration::from_secs(60);
//! watch.happened(Happened::WorkEnded(WorkEnd::Finished), ended);
//! let due = watch.due().expect("there is something to tell");
//! assert!(watch.take_notice(due).is_some());
//! assert!(watch.take_notice(due).is_none(), "once");
//! ```

mod watch;

use std::collections::HashMap;
use std::time::Instant;

use acton_reactive::prelude::*;
use futures::future::BoxFuture;

use crate::types::ConversationId;

pub use watch::{About, Happened, Presence, Standing, Watch, WorkEnd, LONG_WORK, STILL};

/// Something happened in a conversation. Send it to the actor behind
/// [`Attention`].
#[acton_message]
pub struct Happening {
    /// The conversation. `None` in an application that has only one.
    pub conversation: Option<ConversationId>,
    /// What happened.
    pub what: Happened,
}

/// The person should be told something about a conversation. Broadcast.
#[acton_message]
#[non_exhaustive]
pub struct Notice {
    /// The conversation, as the [`Happening`] named it.
    pub conversation: Option<ConversationId>,
    /// What to tell.
    pub about: About,
}

/// A conversation stands differently. Broadcast.
#[acton_message]
#[non_exhaustive]
pub struct StandingChanged {
    /// The conversation, as the [`Happening`] named it.
    pub conversation: Option<ConversationId>,
    /// How it stands now.
    pub standing: Standing,
}

/// A conversation is closed: nothing more is told about it. Send it to the
/// actor behind [`Attention`].
#[acton_message]
pub struct Forget {
    /// The conversation, as the [`Happening`] named it.
    pub conversation: Option<ConversationId>,
}

/// Time to look whether something is due.
#[acton_message]
struct Look {
    conversation: Option<ConversationId>,
}

/// One conversation, and the timer that looks at it next.
#[derive(Debug)]
struct Watched {
    watch: Watch,
    timer: Option<(Instant, ScheduledSend)>,
}

/// The actor behind [`Attention`].
#[acton_actor]
struct AttentionDesk {
    watched: HashMap<Option<ConversationId>, Watched>,
}

/// The handle of the actor that decides when to call a person back.
///
/// It stops with the runtime it was started in.
#[derive(Debug, Clone)]
pub struct Attention {
    desk: ActorHandle,
}

impl Attention {
    /// Starts the actor.
    pub async fn start(runtime: &mut ActorRuntime) -> Self {
        let mut desk = runtime.new_actor::<AttentionDesk>();
        desk.mutate_on::<Happening>(|actor, ctx| {
            let Happening { conversation, what } = ctx.message().clone();
            let now = Instant::now();
            let watched = actor
                .model
                .watched
                .entry(conversation.clone())
                .or_insert_with(|| Watched {
                    watch: Watch::new(now),
                    timer: None,
                });
            let before = watched.watch.standing();
            watched.watch.happened(what, now);
            let after = watched.watch.standing();
            let changed = (before != after).then(|| StandingChanged {
                conversation: conversation.clone(),
                standing: after,
            });
            look(actor, conversation, changed, now)
        })
        .mutate_on::<Look>(|actor, ctx| {
            let conversation = ctx.message().conversation.clone();
            if let Some(watched) = actor.model.watched.get_mut(&conversation) {
                watched.timer = None;
            }
            look(actor, conversation, None, Instant::now())
        })
        .mutate_on_sync::<Forget>(|actor, ctx| {
            let gone = actor.model.watched.remove(&ctx.message().conversation);
            if let Some((_, timer)) = gone.and_then(|watched| watched.timer) {
                timer.cancel();
            }
        });
        Self {
            desk: desk.start().await,
        }
    }

    /// Says what happened.
    pub async fn happened(&self, conversation: Option<ConversationId>, what: Happened) {
        self.desk.send(Happening { conversation, what }).await;
    }

    /// The actor's handle, to send it a [`Happening`] from another actor.
    #[must_use]
    pub const fn handle(&self) -> &ActorHandle {
        &self.desk
    }
}

/// Broadcasts what is due in `conversation`, after `changed`, and sets the
/// timer for what comes next.
fn look(
    actor: &mut ManagedActor<Started, AttentionDesk>,
    conversation: Option<ConversationId>,
    changed: Option<StandingChanged>,
    now: Instant,
) -> BoxFuture<'static, ()> {
    let me = actor.handle().clone();
    let broker = actor.broker().clone();
    let notice = actor
        .model
        .watched
        .get_mut(&conversation)
        .and_then(|watched| {
            let about = watched.watch.take_notice(now);
            let due = watched.watch.due();
            if watched.timer.as_ref().map(|(at, _)| *at) != due {
                if let Some((_, timer)) = watched.timer.take() {
                    timer.cancel();
                }
                watched.timer = due.map(|at| {
                    let look = Look {
                        conversation: conversation.clone(),
                    };
                    (at, me.send_after(look, at.saturating_duration_since(now)))
                });
            }
            about
        })
        .map(|about| Notice {
            conversation,
            about,
        });
    Reply::pending(async move {
        if let Some(changed) = changed {
            broker.broadcast(changed).await;
        }
        if let Some(notice) = notice {
            broker.broadcast(notice).await;
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::ActorHost;
    use std::time::Duration;
    use tokio::sync::mpsc;

    #[acton_actor(no_default)]
    struct Listener {
        heard: mpsc::UnboundedSender<String>,
    }

    impl Default for Listener {
        fn default() -> Self {
            Self {
                heard: mpsc::unbounded_channel().0,
            }
        }
    }

    async fn listening(runtime: &mut ActorRuntime) -> (Attention, mpsc::UnboundedReceiver<String>) {
        let (heard, hears) = mpsc::unbounded_channel();
        let mut listener = runtime.new_actor::<Listener>();
        listener.model.heard = heard;
        listener
            .mutate_on_sync::<Notice>(|actor, ctx| {
                let _ = actor.model.heard.send(format!("{:?}", ctx.message().about));
            })
            .mutate_on_sync::<StandingChanged>(|actor, ctx| {
                let _ = actor
                    .model
                    .heard
                    .send(format!("{:?}", ctx.message().standing));
            });
        listener.handle().subscribe::<Notice>().await;
        listener.handle().subscribe::<StandingChanged>().await;
        listener.start().await;
        (Attention::start(runtime).await, hears)
    }

    async fn next(hears: &mut mpsc::UnboundedReceiver<String>) -> String {
        tokio::time::timeout(Duration::from_secs(20), hears.recv())
            .await
            .expect("something is broadcast in time")
            .expect("the listener runs")
    }

    #[tokio::test]
    async fn a_question_nobody_sees_is_told_once_by_the_actors_own_timer() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (attention, mut hears) = listening(&mut runtime).await;
        attention
            .happened(None, Happened::Presence(Presence::Away))
            .await;
        attention.happened(None, Happened::WorkBegan).await;
        attention.happened(None, Happened::Asked(1)).await;
        assert_eq!(next(&mut hears).await, "Working");
        assert_eq!(next(&mut hears).await, "NeedsAnswer");
        assert_eq!(next(&mut hears).await, "Question");

        attention.happened(None, Happened::Answered(1)).await;
        assert_eq!(next(&mut hears).await, "Working");
        runtime.shutdown_all().await.expect("a clean shutdown");
        assert!(hears.try_recv().is_err());
    }

    #[tokio::test]
    async fn one_conversation_says_nothing_about_another() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (attention, mut hears) = listening(&mut runtime).await;
        let (seen, unseen) = (ConversationId::new(), ConversationId::new());
        for (conversation, presence) in [(&seen, Presence::Here), (&unseen, Presence::Away)] {
            let conversation = Some(conversation.clone());
            attention
                .happened(conversation.clone(), Happened::Presence(presence))
                .await;
            attention.happened(conversation, Happened::Asked(1)).await;
        }
        assert_eq!(next(&mut hears).await, "NeedsAnswer");
        assert_eq!(next(&mut hears).await, "NeedsAnswer");
        assert_eq!(next(&mut hears).await, "Question");
        runtime.shutdown_all().await.expect("a clean shutdown");
        assert!(hears.try_recv().is_err(), "the one that was seen");
    }

    #[tokio::test]
    async fn a_closed_conversation_is_told_nothing_about() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (attention, mut hears) = listening(&mut runtime).await;
        attention
            .happened(None, Happened::Presence(Presence::Away))
            .await;
        attention.happened(None, Happened::Asked(1)).await;
        assert_eq!(next(&mut hears).await, "NeedsAnswer");
        attention.handle().send(Forget { conversation: None }).await;
        // Longer than a question waits before it is told.
        tokio::time::sleep(watch::SEEN + Duration::from_millis(300)).await;
        assert!(hears.try_recv().is_err());
        runtime.shutdown_all().await.expect("a clean shutdown");
    }
}
