//! Finds out what other programs did to the project's tasks.
//!
//! The files say it, and nobody is told when they change. So while the person
//! is in the project, the actor has somebody look at the sizes and times of
//! the files every moment. Only a file that changed is read, and all of it is
//! looked at closely only when it says what this program doesn't know: its
//! own changes are in there too.

use std::time::Duration;

use super::super::files::{SeekTasks, Sought, Stamps, TasksSought};
use super::*;

/// How long what another program did may go unseen.
const LOOKS_EVERY: Duration = Duration::from_secs(2);

/// To itself: see whether the files changed.
#[acton_message]
pub(super) struct SeekChanges {
    /// For which visit of the person's: one that is over looks no more.
    visit: usize,
}

/// To itself: what came of that.
#[acton_message]
struct FilesSought {
    visit: usize,
    sought: Sought,
}

pub(super) fn handlers(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.mutate_on_sync::<SeekChanges>(|actor, ctx| {
        let visit = ctx.message().visit;
        let files = actor.model.files.clone();
        let Some(files) = files.filter(|_| is_on(actor, visit)) else {
            return;
        };
        let seen: Arc<Stamps> = Arc::clone(&actor.model.seen);
        let me = actor.handle().clone();
        actor.handle().tracker().spawn(async move {
            let asked = SeekTasks {
                seen: Arc::clone(&seen),
            };
            let sought = match files.ask(asked).await {
                Ok(TasksSought { result: Ok(sought) }) => sought,
                // It is tried again in a moment.
                Ok(TasksSought { result: Err(_) }) | Err(_) => Sought {
                    seen,
                    changed: Vec::new(),
                },
            };
            tell::while_running(&me, FilesSought { visit, sought }).await;
        });
    });
    work.mutate_on_sync::<FilesSought>(|actor, ctx| {
        let FilesSought { visit, sought } = ctx.message().clone();
        if !is_on(actor, visit) {
            return;
        }
        // One that is being handed out here is in its file before it is known.
        if actor.model.adding == 0 {
            let Sought { seen, changed } = sought;
            actor.model.seen = seen;
            let is_news = |task: &Task| {
                let known = actor.model.tasks.get(&task.number);
                // What works here tells the actor itself.
                let is_ours = |entry: &Entry| entry.child.is_some() || entry.is_queued;
                known.is_none_or(|entry| !is_ours(entry) && entry.task.revision < task.revision)
            };
            if changed.iter().any(is_news) {
                look(actor, None);
            }
        }
        seeks(actor);
    });
}

/// Whether the person is still there since they came for this visit.
fn is_on(actor: &Work, visit: usize) -> bool {
    actor.model.entered && actor.model.visits == visit
}

/// Has it look again in a moment.
pub(super) fn seeks(actor: &Work) {
    let visit = actor.model.visits;
    actor
        .handle()
        .send_after(SeekChanges { visit }, LOOKS_EVERY);
}
