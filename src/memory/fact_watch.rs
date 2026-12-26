//! Tells a panel when a project's facts change.
//!
//! Another application's changes arrive in the file and nowhere else, so
//! somebody has to look. That is this actor, one for each panel that is
//! open. It looks every [`LOOK_EVERY`] and is stopped when the panel closes,
//! so nothing is read for a panel nobody has open.

use crate::memory::fact_store::{ChangesSince, FactPosition, ListFacts};
use crate::memory::facts::Fact;
use crate::memory::persistence::BUSY_WAIT;
use acton_reactive::prelude::*;
use std::time::Duration;

/// How often the watch looks. A look that finds nothing is one read of an
/// index.
pub const LOOK_EVERY: Duration = Duration::from_secs(2);

/// Watches one project's facts for one listener.
#[acton_actor]
pub struct FactWatch {
    /// Set before the actor starts.
    watched: Option<Watched>,
    /// How far in the history it has read. `None` before the first look.
    position: Option<FactPosition>,
    /// Whether a look is under way. A slow disk is not asked twice.
    looking: bool,
}

#[derive(Debug, Clone)]
struct Watched {
    store: ActorHandle,
    project: String,
    listener: ActorHandle,
}

/// A project's facts as they are now. Sent to the listener of a
/// [`FactWatch`] once when it starts, and after every change.
#[acton_message]
pub struct ProjectMemoryChanged {
    /// The project.
    pub project: String,
    /// Its facts, in the order they were saved.
    pub facts: Vec<Fact>,
}

#[acton_message]
struct Look;

#[acton_message]
struct Looked {
    /// Where the history ends, and the facts when they are news. `None`
    /// when the store did not say: the next look asks again.
    found: Option<(FactPosition, Option<Vec<Fact>>)>,
}

impl FactWatch {
    /// Watches `project` in `store`, a [`FactStore`](super::FactStore), and
    /// sends `listener` a [`ProjectMemoryChanged`] now and after each
    /// change. Stop the actor to stop watching.
    pub async fn start(
        runtime: &mut ActorRuntime,
        store: &ActorHandle,
        project: impl Into<String>,
        listener: &ActorHandle,
    ) -> ActorHandle {
        let mut watch = runtime.new_actor::<Self>();
        watch.model.watched = Some(Watched {
            store: store.clone(),
            project: project.into(),
            listener: listener.clone(),
        });

        watch.mutate_on::<Look>(|actor, _| {
            if actor.model.looking {
                return Reply::ready();
            }
            if let Some(watched) = actor.model.watched.clone() {
                actor.model.looking = true;
                let position = actor.model.position;
                let me = actor.handle().clone();
                actor.handle().tracker().spawn(async move {
                    let found = watched.look(position).await;
                    me.send(Looked { found }).await;
                });
            }
            Reply::ready()
        });
        watch.mutate_on::<Looked>(|actor, ctx| {
            actor.model.looking = false;
            let Some((position, facts)) = ctx.message().found.clone() else {
                return Reply::ready();
            };
            actor.model.position = Some(position);
            let (Some(facts), Some(watched)) = (facts, actor.model.watched.clone()) else {
                return Reply::ready();
            };
            Reply::pending(async move {
                let changed = ProjectMemoryChanged {
                    project: watched.project,
                    facts,
                };
                watched.listener.send(changed).await;
            })
        });

        let watch = watch.start().await;
        watch.send(Look).await;
        if let Some(every) = Interval::new(LOOK_EVERY) {
            // It runs for as long as the actor does.
            let _ = watch.send_every(Look, every, Cadence::FixedDelay);
        }
        watch
    }
}

impl Watched {
    async fn look(
        &self,
        position: Option<FactPosition>,
    ) -> Option<(FactPosition, Option<Vec<Fact>>)> {
        let wait = Duration::from_secs(5).saturating_add(BUSY_WAIT);
        let request = ChangesSince {
            project: self.project.clone(),
            position,
        };
        let changes = self.store.ask_with_timeout(request, wait).await.ok()?;
        let changes = changes.result.ok()?;
        if position.is_some() && changes.events.is_empty() {
            return Some((changes.position, None));
        }
        let request = ListFacts {
            project: self.project.clone(),
        };
        let listed = self.store.ask_with_timeout(request, wait).await.ok()?;
        Some((changes.position, Some(listed.result.ok()?)))
    }
}
