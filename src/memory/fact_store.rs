//! The [`FactStore`] actor, which keeps what is known about projects, and
//! its messages.
//!
//! It owns the connection to the file that every application on the machine
//! shares. In one process it is the one writer: a chat's tools, a front
//! end's list of facts, and the `memory` command all send it messages.
//! Saving, changing and forgetting are `mutate_on`, so they land in the order
//! they were sent, each finished before the next message is taken. The lists
//! are `act_on`: one sent after a write is handled after it, so it includes
//! the write, and several lists may overlap each other.
//!
//! Another process has a store of its own on the same file, and the
//! database's write lock puts their changes in an order. So that neither
//! overwrites what it has not seen, a change can name the revision of the
//! fact it was decided on, and is refused with
//! [`FactError::ChangedSince`] when the fact reads otherwise by then.
//!
//! What a fact is, and the rules about one, are in [`facts`](super::facts).

use crate::clock::TimeSource;
use crate::memory::error::PersistenceError;
use crate::memory::fact_file::{self, FactStoreConfig};
use crate::memory::facts::{
    self, Fact, FactAuthor, FactChange, FactError, FactEvent, FactExport, NewFact, SavedFact,
};
use crate::memory::store::{reply_now, MemoryStore, ReplyFuture};
use crate::secrets::{SecretSource, Secrets};
use acton_reactive::prelude::*;
use libsql::Connection;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;

// =============================================================================
// The actor
// =============================================================================

/// Keeps the facts that are known about projects.
#[acton_actor]
pub struct FactStore {
    /// Set before the actor starts.
    connection: Option<Connection>,
    /// Asked before each fact is written.
    secrets: SecretSource,
    time: TimeSource,
}

impl FactStore {
    /// Opens the store's file, copies what an older version kept elsewhere,
    /// and starts the actor. It is ready when this returns.
    ///
    /// ```rust,ignore
    /// // The memory this person's applications share.
    /// let place = FactStoreConfig::shared(&config, None);
    /// let facts = FactStore::start(&mut runtime, &place, ai.secret_source()).await?;
    /// let project = Project::of_folder(&folder)?.key();
    /// let known = facts.ask(ListFacts { project }).await?.result?;
    /// ```
    ///
    /// The keys and tokens `secrets` knows are taken out of every fact
    /// before it is written, whoever saves it: facts are told to later
    /// chats, which can use another model, and to other applications.
    ///
    /// # Errors
    ///
    /// [`FactError::Store`] when the file cannot be opened, was set up by a
    /// version this one may not write after, or is kept busy by another
    /// program for longer than the store waits.
    pub async fn start(
        runtime: &mut ActorRuntime,
        config: &FactStoreConfig,
        secrets: SecretSource,
    ) -> Result<ActorHandle, FactError> {
        Self::start_with_time_source(runtime, config, secrets, TimeSource::system()).await
    }

    /// Starts the store, dating what it writes from `time`, such as a
    /// runtime's own [`time_source`](crate::facade::ActonAI::time_source).
    ///
    /// # Errors
    ///
    /// As [`start`](Self::start).
    pub async fn start_with_time_source(
        runtime: &mut ActorRuntime,
        config: &FactStoreConfig,
        secrets: SecretSource,
        time: TimeSource,
    ) -> Result<ActorHandle, FactError> {
        let connection = fact_file::open(config).await?;
        let mut builder = runtime.new_actor_with_name::<Self>("fact_store".to_string());
        builder.model.connection = Some(connection);
        builder.model.secrets = secrets;
        builder.model.time = time;
        configure_fact_handlers(&mut builder);
        Ok(builder.start().await)
    }
}

// =============================================================================
// Messages
// =============================================================================

/// Request to save a fact about a project.
#[acton_message]
pub struct SaveFact {
    /// The fact, its project and who is saving it.
    pub fact: NewFact,
    /// Whether a fact that says nearly the same in other words is a reason
    /// not to save this one. The reply is then [`FactError::NearlySaved`].
    /// It is for a model, which says one thing in many ways. A person who
    /// words a fact means that wording.
    pub refuse_nearly_the_same: bool,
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
    /// The revision of the fact this was decided on. When the fact is at
    /// another by then, nothing is written and the reply is
    /// [`FactError::ChangedSince`]. `None` changes it whatever it says.
    pub expected_revision: Option<u32>,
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
    /// The revision of the fact this was decided on, as in
    /// [`UpdateFact::expected_revision`].
    pub expected_revision: Option<u32>,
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
    /// The person, and where they asked for it.
    pub author: FactAuthor,
}

/// Reply to [`EraseFactHistory`].
#[acton_message]
pub struct FactHistoryErased {
    /// How many lines of history held the text and which copies are left, or
    /// why none was erased.
    pub result: Result<ErasedHistory, FactError>,
}

/// What an erase came to.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ErasedHistory {
    /// How many lines of history held the text.
    pub lines: usize,
    /// Older session databases that still hold a copy of the text, because
    /// they could not be reached. The store erases them when it next starts.
    /// Tell the person: until then the text is still on the disk.
    pub copies_left: Vec<PathBuf>,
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

/// Request for everything kept about a project's facts: the facts and their
/// history, both as they stood at one moment.
#[acton_message]
pub struct ExportFacts {
    /// The project.
    pub project: String,
}

/// Reply to [`ExportFacts`].
#[acton_message]
pub struct FactsExported {
    /// What is kept, or why it could not be read.
    pub result: Result<FactExport, FactError>,
}

impl Request for ExportFacts {
    type Response = FactsExported;
}

/// How far in the history of the facts somebody has read. Comes from a
/// [`ChangesFound`] and goes back in the next [`ChangesSince`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct FactPosition(i64);

/// Request for what was done to a project's facts since a position, by
/// anyone: this process, another application, the `memory` command.
#[acton_message]
pub struct ChangesSince {
    /// The project.
    pub project: String,
    /// Where the last reading ended. `None` to begin: the reply has no
    /// changes, only where the history ends now.
    pub position: Option<FactPosition>,
}

/// Reply to [`ChangesSince`].
#[acton_message]
pub struct ChangesFound {
    /// The changes, or why they could not be read.
    pub result: Result<FactChanges, FactError>,
}

/// What was done to a project's facts.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FactChanges {
    /// The changes, oldest first.
    pub events: Vec<FactEvent>,
    /// Where the history ends with them.
    pub position: FactPosition,
}

impl Request for ChangesSince {
    type Response = ChangesFound;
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
    store: &FactStore,
    reply: OutboundEnvelope,
    operation: &'static str,
    answer: fn(Result<T, FactError>) -> R,
    work: impl FnOnce(Connection) -> FactWork<T> + Send + 'static,
) -> ReplyFuture
where
    T: Send + 'static,
    R: ActonMessage + 'static,
{
    let Some(conn) = store.connection.clone() else {
        let error = PersistenceError::not_initialized();
        return reply_now(reply, answer(Err(error.into())));
    };

    Reply::pending(async move {
        let result = work(conn).await;
        // A refused fact or an unknown reference is an answer. Only the
        // database failing is something to log.
        if let Err(FactError::Store(e)) = &result {
            tracing::error!(operation, error = %e, "Fact store operation failed");
        }
        reply.send(answer(result)).await;
    })
}

/// Takes the secrets out of what is about to be written.
fn clean<'a>(texts: impl IntoIterator<Item = &'a mut String>, secrets: &Secrets) {
    for text in texts {
        if let Some(cleaned) = secrets.taken_out_of(text) {
            *text = cleaned;
        }
    }
}

/// Configures the handlers for a project's facts.
fn configure_fact_handlers(builder: &mut ManagedActor<Idle, FactStore>) {
    builder.mutate_on::<SaveFact>(|actor, envelope| {
        let mut request = envelope.message().clone();
        let secrets = actor.model.secrets.clone();
        let now = actor.model.time.now();
        fact_operation(
            &actor.model,
            envelope.reply_envelope(),
            "save_fact",
            |result| FactSaved { result },
            move |conn| {
                Box::pin(async move {
                    let NewFact { content, tags, .. } = &mut request.fact;
                    clean(tags.iter_mut().chain([content]), &secrets.now().await);
                    facts::save_fact(&conn, &request.fact, request.refuse_nearly_the_same, now)
                        .await
                })
            },
        )
    });

    builder.mutate_on::<UpdateFact>(|actor, envelope| {
        let mut request = envelope.message().clone();
        let secrets = actor.model.secrets.clone();
        let now = actor.model.time.now();
        fact_operation(
            &actor.model,
            envelope.reply_envelope(),
            "update_fact",
            |result| FactUpdated { result },
            move |conn| {
                Box::pin(async move {
                    let FactChange { content, tags } = &mut request.change;
                    clean(
                        tags.iter_mut().flatten().chain(content),
                        &secrets.now().await,
                    );
                    facts::update_fact(
                        &conn,
                        &request.project,
                        &request.reference,
                        &request.change,
                        request.expected_revision,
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
                        request.expected_revision,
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
                    let lines = facts::erase_fact_history(
                        &conn,
                        &request.project,
                        &request.reference,
                        &request.author,
                        now,
                    )
                    .await?;
                    let copies_left = fact_file::finish_erases(&conn).await?;
                    Ok(ErasedHistory { lines, copies_left })
                })
            },
        )
    });

    // It reads in a transaction, so it needs the store's one connection to
    // itself, as a change does.
    builder.mutate_on::<ExportFacts>(|actor, envelope| {
        let project = envelope.message().project.clone();
        fact_operation(
            &actor.model,
            envelope.reply_envelope(),
            "export_facts",
            |result| FactsExported { result },
            move |conn| Box::pin(async move { Ok(facts::export_facts(&conn, &project).await?) }),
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

    builder.act_on::<ChangesSince>(|actor, envelope| {
        let ChangesSince { project, position } = envelope.message().clone();
        fact_operation(
            &actor.model,
            envelope.reply_envelope(),
            "fact_changes_since",
            |result| ChangesFound { result },
            move |conn| {
                Box::pin(async move {
                    let position = position.map(|FactPosition(line)| line);
                    let (events, line) = facts::changes_since(&conn, &project, position).await?;
                    Ok(FactChanges {
                        events,
                        position: FactPosition(line),
                    })
                })
            },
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

/// Answers messages about facts that were sent to a [`MemoryStore`], which
/// kept them up to 0.43. A handle does not say which actor it is for, so
/// without this the sender would wait for an answer that never comes.
pub(super) fn refuse_fact_messages(builder: &mut ManagedActor<Idle, MemoryStore>) {
    builder.act_on::<SaveFact>(|_, envelope| {
        let result = Err(FactError::WrongStore);
        reply_now(envelope.reply_envelope(), FactSaved { result })
    });
    builder.act_on::<UpdateFact>(|_, envelope| {
        let result = Err(FactError::WrongStore);
        reply_now(envelope.reply_envelope(), FactUpdated { result })
    });
    builder.act_on::<ForgetFact>(|_, envelope| {
        let result = Err(FactError::WrongStore);
        reply_now(envelope.reply_envelope(), FactForgotten { result })
    });
    builder.act_on::<EraseFactHistory>(|_, envelope| {
        let result = Err(FactError::WrongStore);
        reply_now(envelope.reply_envelope(), FactHistoryErased { result })
    });
    builder.act_on::<ExportFacts>(|_, envelope| {
        let result = Err(FactError::WrongStore);
        reply_now(envelope.reply_envelope(), FactsExported { result })
    });
    builder.act_on::<ListFacts>(|_, envelope| {
        let result = Err(FactError::WrongStore);
        reply_now(envelope.reply_envelope(), FactList { result })
    });
    builder.act_on::<ChangesSince>(|_, envelope| {
        let result = Err(FactError::WrongStore);
        reply_now(envelope.reply_envelope(), ChangesFound { result })
    });
    builder.act_on::<ListFactEvents>(|_, envelope| {
        let result = Err(FactError::WrongStore);
        reply_now(envelope.reply_envelope(), FactEventList { result })
    });
    builder.act_on::<ListFactProjects>(|_, envelope| {
        let result = Err(FactError::WrongStore);
        reply_now(envelope.reply_envelope(), FactProjectList { result })
    });
}
