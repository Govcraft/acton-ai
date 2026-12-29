//! Removes what is stored of a conversation once its session is deleted.
//!
//! This is the one place that does it. [`TurnRecords`](super::TurnRecords)
//! comes here once nothing of a conversation is on its way to the disk, a
//! program that keeps its sessions in a runtime without one starts the
//! [`RecordsRemover`] there, and a command that runs neither calls
//! [`remove`].

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;

use super::shelf::{self, OpenMark};
use super::{RecordsConfig, RecordsError, RecordsErrorKind, RecordsRemoved};
use crate::again::kept;
use crate::input::typed;
use crate::memory::SessionDeleted;
use crate::types::ConversationId;

/// How often runs that are out are looked for again, and how many times:
/// about ten seconds. They end soon after their conversation is deleted.
const RUNS_TRIES: usize = 50;
const RUNS_WAIT: Duration = Duration::from_millis(200);

/// Removes the stored records of conversations whose session is deleted.
///
/// [`TurnRecords`](super::TurnRecords) already does this for its own
/// runtime. Start one of these where the sessions are kept in another, such
/// as a desktop application whose saved chats outlive each engine: it needs
/// no [`ActonAI`](crate::facade::ActonAI). It hears the
/// [`SessionDeleted`] that a [`MemoryStore`](crate::memory::MemoryStore) of
/// its runtime broadcasts, removes the records of that conversation, of the
/// [runs](RecordsConfig::with_runs) made of its turns, the
/// [files kept](RecordsConfig::with_kept_files) for it and what was
/// [typed](RecordsConfig::with_typed) in it, sent or not, and broadcasts a
/// [`RecordsRemoved`]. [`ChatFiles::to_remove`](super::ChatFiles::to_remove)
/// names all four.
///
/// Whoever records the conversation has to [let go](super::LetGo) of it
/// before the session is deleted. Records of a conversation that is still
/// kept, here or in another program, are left, and the [`RecordsRemoved`]
/// says so.
///
/// Runs that are out have to be stopped first too. A
/// [`RunsAgain`](crate::again::RunsAgain) hears of the deletion only in its
/// own runtime. Where it runs in another, send it a
/// [`StopRuns`](crate::again::StopRuns) for each batch before the session is
/// deleted. Runs that have not ended within ten seconds of the deletion are
/// left as well.
///
/// ```rust,no_run
/// use acton_ai::prelude::*;
/// use acton_ai::record::{ChatFiles, RecordsRemover};
///
/// # async fn example(store_runtime: ActorRuntime) {
/// let files = ChatFiles::beside("/home/me/app/sessions.db");
/// RecordsRemover::start(&store_runtime, files.to_remove()).await;
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct RecordsRemover;

impl RecordsRemover {
    /// Starts removing records from the folders `config` names, for the
    /// sessions deleted in `runtime`. The limit in `config` is not this
    /// actor's: whoever writes the records keeps to it.
    ///
    /// It stops with the runtime.
    pub async fn start(runtime: &ActorRuntime, config: RecordsConfig) -> ActorHandle {
        let mut remover = runtime.clone().new_actor::<Remover>();
        remover.model.config = Some(config);
        // Before it starts, so that no deletion is missed.
        remover.handle().subscribe::<SessionDeleted>().await;
        remover.act_on::<SessionDeleted>(|remover, ctx| {
            let conversation = ctx.message().conversation.clone();
            let broker = remover.broker().clone();
            if let Some(config) = remover.model.config.clone() {
                // In a task of its own: one that waits for its runs to end
                // holds up no other, and a stop waits for them all.
                remover.handle().tracker().spawn(async move {
                    remove_and_tell(&config, &broker, conversation, None).await;
                });
            }
            Reply::ready()
        });
        remover.start().await
    }
}

/// The actor's state: where the records are.
#[acton_actor]
struct Remover {
    /// Set before the actor starts.
    config: Option<RecordsConfig>,
}

/// Removes what is stored of `conversation`, and tells everybody on
/// `broker` what became of it.
///
/// `mark` is this program's own on the conversation's folder.
pub(super) async fn remove_and_tell(
    config: &RecordsConfig,
    broker: &BrokerRef,
    conversation: ConversationId,
    mark: Option<Arc<OpenMark>>,
) {
    let Removed {
        turns,
        runs,
        kept_files,
        typed,
        left,
    } = remove(config, &conversation, mark).await;
    broker
        .broadcast(RecordsRemoved {
            conversation,
            runs,
            kept_files,
            typed,
            result: left.first().cloned().map_or(Ok(turns), Err),
            left,
        })
        .await;
}

/// What became of a conversation's records.
#[derive(Debug, Default)]
pub(crate) struct Removed {
    /// How many records of turns are gone.
    pub(crate) turns: usize,
    /// How many records of runs are.
    pub(crate) runs: usize,
    /// How many turns had files kept that are.
    pub(crate) kept_files: usize,
    /// Whether there was a file of typed messages, sent or not, that is.
    pub(crate) typed: bool,
    /// Every folder and file that is left, and why.
    pub(crate) left: Vec<RecordsError>,
}

impl Removed {
    /// What `removed` says is gone. What it says is left goes on the list.
    fn or_left<T: Default>(&mut self, removed: Result<T, RecordsError>) -> T {
        removed.unwrap_or_else(|error| {
            self.left.push(error);
            T::default()
        })
    }
}

/// Removes what is stored of `conversation` in the folders of `config`: the
/// records of its turns, those of the runs made of them, the files kept for
/// it and what was typed in it. Each is tried whatever became of the
/// others, so that as little as can be is left.
///
/// Every path is a folder of `config` and the conversation's own name in
/// it. An ID has no character that leads out of the folder.
///
/// `mark` is this program's own on the conversation's folder.
pub(crate) async fn remove(
    config: &RecordsConfig,
    conversation: &ConversationId,
    mark: Option<Arc<OpenMark>>,
) -> Removed {
    let mut gone = Removed::default();
    let folder = config.folder.join(conversation.to_string());
    // Runs made before 0.44 are kept by their turn alone. The turns are
    // known only while their records are there.
    let turns = shelf::turns_in(&folder);
    let at = folder.clone();
    let removed = off_thread(folder, move || shelf::remove(&at, mark.as_deref())).await;
    gone.turns = gone.or_left(removed);
    if let Some(root) = &config.runs {
        let mut folders = vec![root.join(conversation.to_string())];
        folders.extend(turns.iter().map(|turn| root.join(turn)));
        for folder in folders {
            let removed = remove_runs(folder).await;
            gone.runs += gone.or_left(removed);
        }
    }
    if let Some(root) = &config.kept_files {
        let folder = root.join(conversation.to_string());
        let at = folder.clone();
        let removed = off_thread(folder, move || crate::kept_files::remove_kept(&at, None)).await;
        gone.kept_files = gone.or_left(removed);
    }
    if let Some(root) = &config.typed {
        let (any, left) = typed::remove(root, conversation).await;
        gone.typed = any;
        gone.left.extend(
            left.into_iter().map(|(folder, why)| {
                RecordsError::new(RecordsErrorKind::NotRemoved { folder, why })
            }),
        );
    }
    gone
}

/// Removes the runs in `folder`, once none of them is still out.
async fn remove_runs(folder: PathBuf) -> Result<usize, RecordsError> {
    for _ in 0..RUNS_TRIES {
        let at = folder.clone();
        if !off_thread(folder.clone(), move || kept::any_out(&at)).await? {
            break;
        }
        tokio::time::sleep(RUNS_WAIT).await;
    }
    let at = folder.clone();
    off_thread(folder, move || kept::remove(&at)).await
}

/// Runs `work` on a thread that may block. A failure names `folder`.
async fn off_thread<T: Send + 'static>(
    folder: PathBuf,
    work: impl FnOnce() -> std::io::Result<T> + Send + 'static,
) -> Result<T, RecordsError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(std::io::Error::other)
        .and_then(|done| done)
        .map_err(|error| {
            RecordsError::new(RecordsErrorKind::NotRemoved {
                folder,
                why: error.to_string(),
            })
        })
}
