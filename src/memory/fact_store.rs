//! The [`MemoryStore`] messages for a project's facts.
//!
//! The store is the one writer of facts, as it is of sessions: a chat's
//! tools, and the `memory` command when a person edits by hand, all send it
//! these messages. Saving, changing and forgetting are `mutate_on`, so they
//! land in the order they were sent, each finished before the next message
//! is taken. The lists are `act_on`, like the store's other reads: one sent
//! after a write is handled after it, so it includes the write, and several
//! lists may overlap each other.
//!
//! What a fact is, and the rules about one, are in [`facts`](super::facts).

use crate::memory::facts::{
    self, Fact, FactAuthor, FactChange, FactError, FactEvent, NewFact, SavedFact,
};
use crate::memory::store::{reply_now, MemoryStore, ReplyFuture};
use acton_reactive::prelude::*;
use libsql::Connection;
use std::future::Future;
use std::pin::Pin;

// =============================================================================
// Messages
// =============================================================================

/// Request to save a fact about a project.
#[acton_message]
pub struct SaveFact {
    /// The fact, its project and who is saving it.
    pub fact: NewFact,
}

/// Reply to [`SaveFact`].
#[acton_message]
pub struct FactSaved {
    /// The fact as the store holds it and whether this request added it, or
    /// why it was not saved.
    pub result: Result<SavedFact, FactError>,
}

impl Request for SaveFact {
    type Response = FactSaved;
}

/// Request to change a fact's text, its tags, or both.
#[acton_message]
pub struct UpdateFact {
    /// The fact's project.
    pub project: String,
    /// The fact's ID, or the end of it.
    pub reference: String,
    /// What to change.
    pub change: FactChange,
    /// Who is changing it.
    pub author: FactAuthor,
}

/// Reply to [`UpdateFact`].
#[acton_message]
pub struct FactUpdated {
    /// The fact as it reads now, or why it was not changed.
    pub result: Result<Fact, FactError>,
}

impl Request for UpdateFact {
    type Response = FactUpdated;
}

/// Request to remove a fact. Its history stays.
#[acton_message]
pub struct ForgetFact {
    /// The fact's project.
    pub project: String,
    /// The fact's ID, or the end of it.
    pub reference: String,
    /// Who is removing it.
    pub author: FactAuthor,
}

/// Reply to [`ForgetFact`].
#[acton_message]
pub struct FactForgotten {
    /// The fact as it last read, or why it was not removed.
    pub result: Result<Fact, FactError>,
}

impl Request for ForgetFact {
    type Response = FactForgotten;
}

/// Request to take a forgotten fact's text out of its history.
///
/// Sent only on a person's behalf. No tool a model is given sends it, so a
/// model cannot remove the record of what it once saved.
#[acton_message]
pub struct EraseFactHistory {
    /// The fact's project.
    pub project: String,
    /// The forgotten fact's ID, or the end of it.
    pub reference: String,
}

/// Reply to [`EraseFactHistory`].
#[acton_message]
pub struct FactHistoryErased {
    /// How many lines of history held the text, or why none was erased.
    pub result: Result<usize, FactError>,
}

impl Request for EraseFactHistory {
    type Response = FactHistoryErased;
}

/// Request for a project's facts, oldest first.
#[acton_message]
pub struct ListFacts {
    /// The project.
    pub project: String,
}

/// Reply to [`ListFacts`].
#[acton_message]
pub struct FactList {
    /// The facts, or why they could not be read.
    pub result: Result<Vec<Fact>, FactError>,
}

impl Request for ListFacts {
    type Response = FactList;
}

/// Request for the history of a project's facts, oldest first.
#[acton_message]
pub struct ListFactEvents {
    /// The project.
    pub project: String,
}

/// Reply to [`ListFactEvents`].
#[acton_message]
pub struct FactEventList {
    /// Every save, change and forget, or why they could not be read.
    pub result: Result<Vec<FactEvent>, FactError>,
}

impl Request for ListFactEvents {
    type Response = FactEventList;
}

/// Request for every project that has a fact.
#[acton_message]
pub struct ListFactProjects;

/// Reply to [`ListFactProjects`].
#[acton_message]
pub struct FactProjectList {
    /// Each project's root directory with how many facts it has, or why
    /// they could not be read.
    pub result: Result<Vec<(String, usize)>, FactError>,
}

impl Request for ListFactProjects {
    type Response = FactProjectList;
}

// =============================================================================
// Handlers
// =============================================================================

/// The database work behind one request.
type FactWork<T> = Pin<Box<dyn Future<Output = Result<T, FactError>> + Send>>;

/// Does one request's work on the store's connection and replies with what
/// came of it. A store that is not ready, or is shutting down, replies with
/// that and does no work.
fn fact_operation<T, R>(
    store: &MemoryStore,
    reply: OutboundEnvelope,
    operation: &'static str,
    answer: fn(Result<T, FactError>) -> R,
    work: impl FnOnce(Connection) -> FactWork<T> + Send + 'static,
) -> ReplyFuture
where
    T: Send + 'static,
    R: ActonMessage + 'static,
{
    let conn = match store.ready_connection() {
        Ok(conn) => conn,
        Err(e) => return reply_now(reply, answer(Err(FactError::Store(e)))),
    };

    Reply::pending(async move {
        let result = work(conn).await;
        // A refused fact or an unknown reference is an answer. Only the
        // database failing is something to log.
        if let Err(FactError::Store(e)) = &result {
            tracing::error!(operation, error = %e, "Memory store operation failed");
        }
        reply.send(answer(result)).await;
    })
}

/// Configures the handlers for a project's facts.
pub(super) fn configure_fact_handlers(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.mutate_on::<SaveFact>(|actor, envelope| {
        let new = envelope.message().fact.clone();
        let now = actor.model.time.now();
        fact_operation(
            &actor.model,
            envelope.reply_envelope(),
            "save_fact",
            |result| FactSaved { result },
            move |conn| Box::pin(async move { facts::save_fact(&conn, &new, now).await }),
        )
    });

    builder.mutate_on::<UpdateFact>(|actor, envelope| {
        let request = envelope.message().clone();
        let now = actor.model.time.now();
        fact_operation(
            &actor.model,
            envelope.reply_envelope(),
            "update_fact",
            |result| FactUpdated { result },
            move |conn| {
                Box::pin(async move {
                    facts::update_fact(
                        &conn,
                        &request.project,
                        &request.reference,
                        &request.change,
                        &request.author,
                        now,
                    )
                    .await
                })
            },
        )
    });

    builder.mutate_on::<ForgetFact>(|actor, envelope| {
        let request = envelope.message().clone();
        let now = actor.model.time.now();
        fact_operation(
            &actor.model,
            envelope.reply_envelope(),
            "forget_fact",
            |result| FactForgotten { result },
            move |conn| {
                Box::pin(async move {
                    facts::forget_fact(
                        &conn,
                        &request.project,
                        &request.reference,
                        &request.author,
                        now,
                    )
                    .await
                })
            },
        )
    });

    builder.mutate_on::<EraseFactHistory>(|actor, envelope| {
        let request = envelope.message().clone();
        let now = actor.model.time.now();
        fact_operation(
            &actor.model,
            envelope.reply_envelope(),
            "erase_fact_history",
            |result| FactHistoryErased { result },
            move |conn| {
                Box::pin(async move {
                    facts::erase_fact_history(&conn, &request.project, &request.reference, now)
                        .await
                })
            },
        )
    });

    builder.act_on::<ListFacts>(|actor, envelope| {
        let project = envelope.message().project.clone();
        fact_operation(
            &actor.model,
            envelope.reply_envelope(),
            "list_facts",
            |result| FactList { result },
            move |conn| Box::pin(async move { Ok(facts::list_facts(&conn, &project).await?) }),
        )
    });

    builder.act_on::<ListFactEvents>(|actor, envelope| {
        let project = envelope.message().project.clone();
        fact_operation(
            &actor.model,
            envelope.reply_envelope(),
            "list_fact_events",
            |result| FactEventList { result },
            move |conn| {
                Box::pin(async move { Ok(facts::list_fact_events(&conn, &project).await?) })
            },
        )
    });

    builder.act_on::<ListFactProjects>(|actor, envelope| {
        fact_operation(
            &actor.model,
            envelope.reply_envelope(),
            "list_fact_projects",
            |result| FactProjectList { result },
            |conn| Box::pin(async move { Ok(facts::list_fact_projects(&conn).await?) }),
        )
    });
}
