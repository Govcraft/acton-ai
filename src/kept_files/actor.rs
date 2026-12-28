//! The actor behind [`KeptFiles`], which looks after the conversations
//! whose files are kept.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};
use std::time::Duration;

use acton_reactive::prelude::*;
use futures::future::BoxFuture;

use super::chat::{self, Chat};
use super::folder::{Folder, Of};
use super::{
    limit, state, Digest, FileChange, FileNow, KeptFilesError, KeptFilesErrorKind, TurnChanges,
    TurnFiles, WhyLeft,
};
use crate::memory::{ListSessions, SessionDeleted};
use crate::record::shelf::{self, OpenMark};
use crate::tell;
use crate::types::{ConversationId, TurnId};

const MIB: u64 = 1024 * 1024;

/// What the kept files of all conversations may take together, in MiB,
/// when nobody says otherwise.
pub const DEFAULT_KEPT_LIMIT_MB: u64 = 200;

/// The largest file that is kept, in MiB, when nobody says otherwise.
pub const DEFAULT_FILE_LIMIT_MB: u64 = 5;

/// How long the database may take to list its sessions, for the removal of
/// what deleted ones left.
const LONGEST_LIST: Duration = Duration::from_secs(30);

// -- What is asked ---------------------------------------------------------

/// Where files are kept, and how much room they may take.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct KeptFilesConfig {
    /// The folder that holds a folder per conversation. Several programs
    /// can share it.
    pub folder: PathBuf,
    /// The most the copies may take together, in MiB. The oldest turns lose
    /// theirs first. `None` for no limit.
    pub limit_mb: Option<u64>,
    /// The largest file that is kept, in MiB. A larger one is
    /// [listed](super::NotKept::TooLarge) all the same.
    pub file_limit_mb: u64,
    /// The store the conversations' sessions are in, and its database.
    pub sessions: Option<SessionsIn>,
}

/// A database with sessions.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SessionsIn {
    /// Its [`MemoryStore`](crate::memory::MemoryStore).
    pub store: ActorHandle,
    /// Its file.
    pub database: PathBuf,
}

impl KeptFilesConfig {
    /// Keeps files in `folder`, within [`DEFAULT_KEPT_LIMIT_MB`].
    #[must_use]
    pub fn new(folder: impl Into<PathBuf>) -> Self {
        Self {
            folder: folder.into(),
            limit_mb: Some(DEFAULT_KEPT_LIMIT_MB),
            file_limit_mb: DEFAULT_FILE_LIMIT_MB,
            sessions: None,
        }
    }

    /// Forgets the changes of the oldest turns once the copies take more
    /// than this. 0 is no limit.
    #[must_use]
    pub const fn with_limit_mb(mut self, limit_mb: u64) -> Self {
        self.limit_mb = if limit_mb == 0 { None } else { Some(limit_mb) };
        self
    }

    /// Keeps files up to this size.
    #[must_use]
    pub const fn with_file_limit_mb(mut self, file_limit_mb: u64) -> Self {
        self.file_limit_mb = file_limit_mb;
        self
    }

    /// Names the store the conversations' sessions are in, and its file.
    ///
    /// Each conversation's folder then says which database it belongs to.
    /// At the start, what is kept for conversations without a session goes,
    /// if it names this database and nothing was kept there for a day. Until
    /// then the session may still be on its way. Only name a store that every
    /// conversation is saved in.
    #[must_use]
    pub fn with_sessions_in(mut self, store: &ActorHandle, database: impl Into<PathBuf>) -> Self {
        self.sessions = Some(SessionsIn {
            store: store.clone(),
            database: database.into(),
        });
        self
    }
}

/// Keeps the files of a conversation from here on. Answered with
/// [`KeptFilesOpened`]. Asking again is safe.
#[acton_message]
#[non_exhaustive]
pub struct KeepFilesOf {
    /// The conversation, by the ID its messages are saved under.
    pub conversation: ConversationId,
}

/// A conversation's files are kept from now on, or why not.
#[acton_message]
#[non_exhaustive]
pub struct KeptFilesOpened {
    /// The conversation.
    pub conversation: ConversationId,
    /// What stands in the way, when something does.
    pub result: Result<(), KeptFilesError>,
}

/// A turn is about to start. Answered with [`TurnFilesReady`], which has
/// what to give it.
#[acton_message]
#[non_exhaustive]
pub struct KeepTurnFiles {
    /// The conversation, which has to be [kept](KeepFilesOf).
    pub conversation: ConversationId,
    /// The turn, by the ID it is given in
    /// [`TurnOptions::turn_id`](crate::conversation::TurnOptions::turn_id).
    pub turn: TurnId,
}

impl KeepTurnFiles {
    /// Keeps the files that `turn` changes.
    #[must_use]
    pub const fn new(conversation: ConversationId, turn: TurnId) -> Self {
        Self { conversation, turn }
    }
}

/// What to give a turn, or why its files are not kept. It can go on
/// without.
#[acton_message]
#[non_exhaustive]
pub struct TurnFilesReady {
    /// The conversation.
    pub conversation: ConversationId,
    /// The turn.
    pub turn: TurnId,
    /// Give it with
    /// [`TurnOptions::keep_files`](crate::conversation::TurnOptions::keep_files).
    pub result: Result<TurnFiles, KeptFilesError>,
}

/// Asks what the turns of a conversation changed, kept or not at the
/// moment. Answered with [`ChangesListed`].
#[acton_message]
#[non_exhaustive]
pub struct ListChanges {
    /// The conversation.
    pub conversation: ConversationId,
}

/// What the turns of a conversation changed, the oldest turn first, and how
/// each file is now.
///
/// A turn that is missing was not kept, or is forgotten. Nothing is known of
/// what it changed.
#[acton_message]
#[non_exhaustive]
pub struct ChangesListed {
    /// The conversation.
    pub conversation: ConversationId,
    /// Its turns, or why they can't be listed.
    pub result: Result<Vec<TurnChanges>, KeptFilesError>,
}

/// Puts files back to how they were before a turn, for going back. Answered
/// with [`FilesPutBack`].
///
/// A file goes back when it is as the model left it, or as a command left it
/// that ran after ([`FileNow::CommandToo`](super::FileNow::CommandToo)).
/// Others stay unless the person [names](Self::also) them. A file that the
/// model made is removed. Folders stay.
///
/// What is there is kept first, and a file for which that fails stays. So
/// all of it can be [undone](Restored::undo). Refused while a turn of the
/// conversation runs.
///
/// Each file is looked at again right before it is replaced. A program that
/// writes it in the instant after that loses what it wrote.
///
/// A new file takes the place of the old one. It gets the permission bits of
/// the old one and nothing beyond them: another owner, access lists and
/// extended attributes are not carried over. A hard link to the old one
/// keeps the old content. A crash in the middle can leave a file named
/// `.acton-ai-turn_…` beside it, which may be deleted.
#[acton_message]
#[non_exhaustive]
pub struct PutBack {
    /// The conversation, which has to be [kept](KeepFilesOf). Before a
    /// [`BranchSession`](crate::memory::BranchSession) that is the one the
    /// turns were made in. The one that goes on can undo this too when it
    /// [takes over](CopyKept) [`Restored::undo`] with the turns before.
    pub conversation: ConversationId,
    /// The first turn whose changes go, with all that came after it.
    pub before: TurnId,
    /// Files that go back although somebody else changed or removed them.
    pub also: Vec<Named>,
}

impl PutBack {
    /// Puts files back to how they were before `before`.
    #[must_use]
    pub const fn new(conversation: ConversationId, before: TurnId) -> Self {
        Self {
            conversation,
            before,
            also: Vec::new(),
        }
    }

    /// Names a file that somebody else changed or removed, as the person was
    /// shown it.
    #[must_use]
    pub fn and(mut self, file: &FileChange) -> Self {
        self.also.push(Named {
            path: file.path.clone(),
            seen: file.seen.clone(),
        });
        self
    }
}

/// A file the person chose.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Named {
    /// The file.
    pub path: PathBuf,
    /// The content the person was shown it has, or `None` for a file that
    /// was gone. It stays when it has another by now.
    pub seen: Option<Digest>,
}

/// What became of the files.
#[acton_message]
#[non_exhaustive]
pub struct FilesPutBack {
    /// The conversation.
    pub conversation: ConversationId,
    /// The files, or why nothing was tried.
    pub result: Result<Restored, KeptFilesError>,
}

/// The files that were put back, and those that were not.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Restored {
    /// The files that are as they were before the turn again, each with how
    /// it was found. One that was
    /// [`CommandToo`](super::FileNow::CommandToo) may have held work of the
    /// person's, so say of it how to [undo](Self::undo) this.
    pub put_back: Vec<PutBackFile>,
    /// The files that stayed as they are, and why.
    pub left: Vec<(PathBuf, WhyLeft)>,
    /// What to go back to [before](PutBack::before) to undo this, in the
    /// same conversation. `None` when nothing was put back.
    pub undo: Option<TurnId>,
}

/// A file that was put back.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PutBackFile {
    /// The file.
    pub path: PathBuf,
    /// How it was until then.
    pub found: FileNow,
}

/// Has a conversation take over what is kept of some turns of another, as
/// after [`BranchSession`](crate::memory::BranchSession). Both have it then,
/// and unchanged copies take no more room. Answered with [`KeptCopied`].
/// Asking again is safe.
#[acton_message]
#[non_exhaustive]
pub struct CopyKept {
    /// The conversation that has them.
    pub from: ConversationId,
    /// The conversation that takes them over. It has to be
    /// [kept](KeepFilesOf), and is best asked before its first turn.
    pub to: ConversationId,
    /// The turns.
    pub turns: Vec<TurnId>,
}

impl CopyKept {
    /// Has `to` take over `turns` of `from`.
    #[must_use]
    pub fn new(
        from: ConversationId,
        to: ConversationId,
        turns: impl IntoIterator<Item = TurnId>,
    ) -> Self {
        Self {
            from,
            to,
            turns: turns.into_iter().collect(),
        }
    }
}

/// A conversation took over what was kept in another.
#[acton_message]
#[non_exhaustive]
pub struct KeptCopied {
    /// The conversation that asked.
    pub to: ConversationId,
    /// How many turns it did not have yet.
    pub result: Result<usize, KeptFilesError>,
}

/// Removes everything kept for a conversation. One that is kept goes on
/// being kept. Answered with [`KeptForgotten`].
#[acton_message]
#[non_exhaustive]
pub struct ForgetKept {
    /// The conversation.
    pub conversation: ConversationId,
}

/// What was kept for a conversation is gone.
#[acton_message]
#[non_exhaustive]
pub struct KeptForgotten {
    /// The conversation.
    pub conversation: ConversationId,
    /// How many turns had changes kept, or why some are left.
    pub result: Result<usize, KeptFilesError>,
}

/// Lets go of a conversation. What is kept stays, and other programs can
/// open it. Answered with [`KeptLetGone`].
#[acton_message]
#[non_exhaustive]
pub struct LetGoOfFiles {
    /// The conversation.
    pub conversation: ConversationId,
}

/// A conversation was let go of, or was not kept.
#[acton_message]
#[non_exhaustive]
pub struct KeptLetGone {
    /// The conversation.
    pub conversation: ConversationId,
}

/// A session was deleted, and this became of the files kept for its
/// conversation. Broadcast. Tell the person when some are left: they hold
/// what was in the files.
#[acton_message]
#[non_exhaustive]
pub struct KeptFilesRemoved {
    /// The conversation.
    pub conversation: ConversationId,
    /// How many turns had changes kept, or why some are left.
    pub result: Result<usize, KeptFilesError>,
}

macro_rules! asks {
    ($($message:ident => $answer:ident, $what:literal;)*) => {$(
        impl $message {
            #[doc = $what]
            #[must_use]
            pub const fn new(conversation: ConversationId) -> Self {
                Self { conversation }
            }
        }

        impl Request for $message {
            type Response = $answer;
        }
    )*};
}

asks! {
    KeepFilesOf => KeptFilesOpened, "Keeps the files of `conversation`.";
    ListChanges => ChangesListed, "The changes of `conversation`.";
    ForgetKept => KeptForgotten, "Forgets what is kept for `conversation`.";
    LetGoOfFiles => KeptLetGone, "Lets go of `conversation`.";
}

impl Request for KeepTurnFiles {
    type Response = TurnFilesReady;
}

impl Request for PutBack {
    type Response = FilesPutBack;
}

impl Request for CopyKept {
    type Response = KeptCopied;
}

// -- The actor -------------------------------------------------------------

/// Keeps the files that conversations' tools change. See the
/// [module](super) for how to use it.
///
/// One actor for one folder. Each conversation has an actor of its own
/// beneath it, so a slow disk in one does not hold up another.
///
/// When a [`MemoryStore`](crate::memory::MemoryStore) of the same runtime
/// deletes a session, what is kept for its conversation goes too, and
/// [`KeptFilesRemoved`] is broadcast.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct KeptFiles;

/// A conversation whose files are kept.
#[derive(Debug, Clone)]
struct Open {
    chat: SupervisedChild,
    /// What tells other programs that it is open. `None` where the file
    /// system locks no files.
    mark: Option<Arc<OpenMark>>,
    /// The turns that were given something to keep their files with.
    turns: Vec<(TurnId, Weak<()>)>,
}

impl Open {
    /// A turn that can still change files.
    fn running(&self) -> Option<&TurnId> {
        let mut turns = self.turns.iter();
        turns.find_map(|(turn, held)| (held.strong_count() > 0).then_some(turn))
    }
}

/// What is asked about one conversation.
#[derive(Debug, Clone)]
enum Ask {
    Keep(OutboundEnvelope),
    Turn(TurnId, OutboundEnvelope),
    List(OutboundEnvelope),
    Copy(CopyKept, OutboundEnvelope),
    PutBack(PutBack, OutboundEnvelope),
    Forget(OutboundEnvelope),
    LetGo(OutboundEnvelope),
    SessionDeleted,
}

/// The state of [`KeptFiles`].
#[acton_actor]
struct Keeping {
    /// Set before the actor starts.
    config: Option<KeptFilesConfig>,
    /// The database of the sessions, with links resolved.
    database: Option<PathBuf>,
    open: HashMap<ConversationId, Open>,
    /// What was asked about conversations that are being opened or closed.
    /// It is dealt with, in its order, when that is done.
    busy: HashMap<ConversationId, Vec<Ask>>,
    /// Whether a pass that makes room is running, and whether another is to
    /// follow it.
    sweeping: bool,
    again: bool,
}

type Root = ManagedActor<Started, Keeping, Supervising>;

/// A conversation is closed to other programs, or can't be.
#[acton_message]
struct Marked {
    conversation: ConversationId,
    result: Result<Option<Arc<OpenMark>>, KeptFilesError>,
    asked: OutboundEnvelope,
}

/// A conversation is open, or closed again.
#[acton_message]
struct Settled {
    conversation: ConversationId,
    open: Option<Open>,
}

/// A pass is over. These turns of open conversations have to go.
#[acton_message]
struct Swept {
    going: limit::Going,
}

impl KeptFiles {
    /// Starts keeping files as `config` says. Send the returned handle
    /// [`KeepFilesOf`].
    ///
    /// It stops with the runtime. [Let go](LetGoOfFiles) of the
    /// conversations first when the runtime goes on without it.
    pub async fn start(runtime: &ActorRuntime, config: KeptFilesConfig) -> ActorHandle {
        let mut runtime = runtime.clone();
        let mut kept = runtime.new_supervisor::<Keeping>(SupervisionStrategy::OneForOne);
        if let Some(sessions) = config.sessions.clone() {
            let database = off_thread(move || resolved(&sessions.database)).await;
            kept.model.database = database.ok();
        }
        kept.model.config = Some(config);
        // Before it starts, so that no deletion is missed.
        kept.handle().subscribe::<SessionDeleted>().await;

        kept.mutate_on::<KeepFilesOf>(|actor, ctx| {
            let asked = ctx.reply_envelope();
            take(actor, ctx.message().conversation.clone(), Ask::Keep(asked))
        });
        kept.mutate_on::<KeepTurnFiles>(|actor, ctx| {
            let KeepTurnFiles { conversation, turn } = ctx.message().clone();
            take(actor, conversation, Ask::Turn(turn, ctx.reply_envelope()))
        });
        kept.mutate_on::<ListChanges>(|actor, ctx| {
            let asked = ctx.reply_envelope();
            take(actor, ctx.message().conversation.clone(), Ask::List(asked))
        });
        kept.mutate_on::<CopyKept>(|actor, ctx| {
            let copy = ctx.message().clone();
            let asked = ctx.reply_envelope();
            take(actor, copy.to.clone(), Ask::Copy(copy, asked))
        });
        kept.mutate_on::<PutBack>(|actor, ctx| {
            let back = ctx.message().clone();
            let asked = ctx.reply_envelope();
            take(actor, back.conversation.clone(), Ask::PutBack(back, asked))
        });
        kept.mutate_on::<ForgetKept>(|actor, ctx| {
            let asked = ctx.reply_envelope();
            take(
                actor,
                ctx.message().conversation.clone(),
                Ask::Forget(asked),
            )
        });
        kept.mutate_on::<LetGoOfFiles>(|actor, ctx| {
            let asked = ctx.reply_envelope();
            take(actor, ctx.message().conversation.clone(), Ask::LetGo(asked))
        });
        kept.mutate_on::<SessionDeleted>(|actor, ctx| {
            let conversation = ctx.message().conversation.clone();
            take(actor, conversation, Ask::SessionDeleted)
        });
        kept.mutate_on_sync::<Marked>(|actor, ctx| {
            let marked = ctx.message().clone();
            start_chat(actor, marked);
        });
        kept.mutate_on::<Settled>(|actor, ctx| {
            let Settled { conversation, open } = ctx.message().clone();
            if let Some(open) = open {
                actor.model.open.insert(conversation.clone(), open);
            }
            let waited = actor.model.busy.remove(&conversation).unwrap_or_default();
            // Any of them can make it busy again. Then the rest waits on.
            let replies: Vec<_> = waited
                .into_iter()
                .map(|ask| take(actor, conversation.clone(), ask))
                .collect();
            Reply::pending(async move {
                for reply in replies {
                    reply.await;
                }
            })
        });
        kept.mutate_on::<Swept>(|actor, ctx| {
            let drops = actor.model.drops(&ctx.message().going);
            actor.model.sweeping = false;
            if std::mem::take(&mut actor.model.again) {
                make_room(actor);
            }
            Reply::pending(async move {
                for (chat, turns) in drops {
                    chat.send(chat::Drop { turns }).await;
                }
            })
        });
        kept.after_start(|actor| {
            remove_orphans(actor);
            Reply::ready()
        });
        kept.after_stop(|actor| {
            for (conversation, open) in &actor.model.open {
                if let Some(folder) = actor.model.folder_of(conversation) {
                    limit::leave(&folder.path, open.mark.as_deref());
                }
            }
            Reply::ready()
        });

        kept.start().await.into()
    }
}

impl Keeping {
    fn folder_of(&self, conversation: &ConversationId) -> Option<Folder> {
        let config = self.config.as_ref()?;
        Some(Folder::new(
            config.folder.join(conversation.to_string()),
            config.file_limit_mb.saturating_mul(MIB),
        ))
    }

    fn drops(&self, going: &limit::Going) -> Vec<(ActorHandle, HashSet<TurnId>)> {
        let chat = |conversation: &ConversationId, open: &Open| {
            let turns = going.get(&self.folder_of(conversation)?.path)?;
            Some((open.chat.current()?, turns.clone()))
        };
        let open = self.open.iter();
        open.filter_map(|(conversation, open)| chat(conversation, open))
            .collect()
    }
}

/// Does what is asked about a conversation, once it is neither being
/// opened nor closed.
fn take(actor: &mut Root, conversation: ConversationId, ask: Ask) -> BoxFuture<'static, ()> {
    if let Some(waiting) = actor.model.busy.get_mut(&conversation) {
        waiting.push(ask);
        return Reply::ready();
    }
    let Some(folder) = actor.model.folder_of(&conversation) else {
        return Reply::ready();
    };
    let open = actor.model.open.get(&conversation);
    let chat = open.and_then(|open| open.chat.current());
    let not_open = KeptFilesError::new(KeptFilesErrorKind::NotOpen {
        conversation: conversation.clone(),
    });
    match ask {
        Ask::Keep(asked) if open.is_some() => Reply::pending(async move {
            let result = Ok(());
            let opened = KeptFilesOpened {
                conversation,
                result,
            };
            asked.send(opened).await;
        }),
        Ask::Keep(asked) => {
            mark(actor, conversation, folder, asked);
            Reply::ready()
        }
        Ask::Turn(turn, asked) => {
            let given = actor.model.open.get_mut(&conversation).map(|open| {
                let running = Arc::new(());
                open.turns.retain(|(_, held)| held.strong_count() > 0);
                open.turns.push((turn.clone(), Arc::downgrade(&running)));
                TurnFiles {
                    chat: open.chat.clone(),
                    turn: turn.clone(),
                    folder: folder.clone(),
                    _running: running,
                }
            });
            if given.is_some() {
                make_room(actor);
            }
            Reply::pending(async move {
                if let (Some(chat), Some(files)) = (chat, given) {
                    chat.send(chat::Begin { files, asked }).await;
                } else {
                    let ready = TurnFilesReady {
                        conversation,
                        turn,
                        result: Err(not_open),
                    };
                    asked.send(ready).await;
                }
            })
        }
        Ask::List(asked) => {
            if let Some(chat) = chat {
                return Reply::pending(async move { chat.send(chat::List { asked }).await });
            }
            actor.handle().tracker().spawn(async move {
                let path = folder.path.clone();
                let result = off_thread(move || state::listed(&folder)).await;
                let result = result
                    .map_err(|why| KeptFilesError::folder(&path, why))
                    .and_then(|listed| listed);
                let listed = ChangesListed {
                    conversation,
                    result,
                };
                asked.send(listed).await;
            });
            Reply::ready()
        }
        Ask::Copy(copy, asked) => {
            let from = actor.model.folder_of(&copy.from);
            Reply::pending(async move {
                if let (Some(chat), Some(from)) = (chat, from) {
                    let turns = copy.turns;
                    chat.send(chat::Copy { from, turns, asked }).await;
                } else {
                    let result = Err(not_open);
                    asked
                        .send(KeptCopied {
                            to: copy.to,
                            result,
                        })
                        .await;
                }
            })
        }
        Ask::PutBack(back, asked) => {
            let running = open.and_then(Open::running).cloned();
            let ready = match running {
                Some(turn) => Err(KeptFilesError::new(KeptFilesErrorKind::TurnRunning {
                    turn,
                })),
                None => chat.ok_or(not_open),
            };
            Reply::pending(async move {
                match ready {
                    Ok(chat) => chat.send(chat::Restore { back, asked }).await,
                    Err(refused) => {
                        let result = Err(refused);
                        let answer = FilesPutBack {
                            conversation,
                            result,
                        };
                        asked.send(answer).await;
                    }
                }
            })
        }
        Ask::Forget(asked) => {
            if let Some(chat) = chat {
                return Reply::pending(async move { chat.send(chat::Forget { asked }).await });
            }
            actor.handle().tracker().spawn(async move {
                let result = remove(folder, None).await;
                let forgotten = KeptForgotten {
                    conversation,
                    result,
                };
                asked.send(forgotten).await;
            });
            Reply::ready()
        }
        Ask::LetGo(asked) => {
            close(actor, conversation.clone(), move |mark| async move {
                let _ = off_thread(move || limit::leave(&folder.path, mark.as_deref())).await;
                tell::the_asker(&asked, KeptLetGone { conversation }).await;
            });
            Reply::ready()
        }
        Ask::SessionDeleted => {
            let broker = actor.broker().clone();
            close(actor, conversation.clone(), move |mark| async move {
                let result = remove(folder, mark).await;
                let removed = KeptFilesRemoved {
                    conversation,
                    result,
                };
                broker.broadcast(removed).await;
            });
            Reply::ready()
        }
    }
}

/// Closes a conversation to other programs, and says in its folder which
/// database it belongs to.
fn mark(actor: &mut Root, conversation: ConversationId, folder: Folder, asked: OutboundEnvelope) {
    actor.model.busy.insert(conversation.clone(), Vec::new());
    let of = Of {
        database: actor.model.database.clone(),
    };
    let root = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let path = folder.path.clone();
        let of_whom = conversation.clone();
        let marked = off_thread(move || {
            let mark = OpenMark::take(&folder.path);
            if mark.is_none() && shelf::open_elsewhere(&folder.path) {
                return Err(KeptFilesError::new(KeptFilesErrorKind::OpenElsewhere {
                    conversation: of_whom,
                }));
            }
            match folder.say_of(&of) {
                Ok(()) => Ok(mark.map(Arc::new)),
                Err(error) => Err(KeptFilesError::folder(&folder.path, error)),
            }
        });
        let result = marked
            .await
            .map_err(|why| KeptFilesError::folder(&path, why))
            .and_then(|marked| marked);
        root.send(Marked {
            conversation,
            result,
            asked,
        })
        .await;
    });
}

/// Starts the actor of a conversation, and says how opening it went.
fn start_chat(actor: &mut Root, marked: Marked) {
    let Marked {
        conversation,
        result,
        asked,
    } = marked;
    let started = result.and_then(|mark| {
        let folder = actor.model.folder_of(&conversation).unwrap_or_default();
        let failed = |why: String| KeptFilesError::folder(&folder.path, why);
        let config = ActorConfig::for_supervised_child(
            conversation.to_string(),
            actor.handle().clone(),
            Some(actor.broker().clone()),
        );
        let (of, at) = (conversation.clone(), folder.clone());
        let chat = actor
            .supervise_deferred::<Chat, _>(
                config.map_err(|error| failed(error.to_string()))?,
                move |chat| chat::configure(chat, &of, &at),
            )
            .map_err(|error| failed(error.to_string()))?;
        Ok((chat, mark))
    });
    let root = actor.handle().clone();
    // It is said to be running through this mailbox.
    actor.handle().tracker().spawn(async move {
        let (open, result) = match started {
            Ok((mut chat, mark)) => {
                let _ = chat.wait_running().await;
                let turns = Vec::new();
                (Some(Open { chat, mark, turns }), Ok(()))
            }
            Err(error) => (None, Err(error)),
        };
        let settled = Settled {
            conversation: conversation.clone(),
            open,
        };
        tell::while_running(&root, settled).await;
        let opened = KeptFilesOpened {
            conversation,
            result,
        };
        asked.send(opened).await;
    });
}

/// Stops the actor of a conversation, once it has done what it was asked,
/// and then does the `rest` with the mark on the folder.
fn close<F>(
    actor: &mut Root,
    conversation: ConversationId,
    rest: impl FnOnce(Option<Arc<OpenMark>>) -> F + Send + 'static,
) where
    F: Future<Output = ()> + Send,
{
    let open = actor.model.open.remove(&conversation);
    actor.model.busy.insert(conversation.clone(), Vec::new());
    let root = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let mark = match open {
            Some(Open { chat, mark, .. }) => {
                if let Err(error) = root.unsupervise(chat.ern()).await {
                    tracing::debug!(%error, "a conversation's actor was not stopped");
                }
                mark
            }
            None => None,
        };
        rest(mark).await;
        let settled = Settled {
            conversation,
            open: None,
        };
        tell::while_running(&root, settled).await;
    });
}

/// Has the oldest turns forgotten when together the copies take too much.
/// One pass at a time, off the mailbox.
fn make_room(actor: &mut Root) {
    let Some(config) = actor.model.config.clone() else {
        return;
    };
    let Some(limit_mb) = config.limit_mb else {
        return;
    };
    if actor.model.sweeping {
        actor.model.again = true;
        return;
    }
    actor.model.sweeping = true;
    let open: Vec<PathBuf> = actor
        .model
        .open
        .keys()
        .filter_map(|conversation| Some(actor.model.folder_of(conversation)?.path))
        .collect();
    let root = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let going = off_thread(move || {
            let limit = limit_mb.saturating_mul(MIB);
            let mut going = limit::too_much(&config.folder, &open, limit);
            going.retain(|path, turns| {
                if open.contains(path) {
                    return true;
                }
                if let Err(error) = limit::drop_closed(path, turns) {
                    tracing::warn!(%error, path = %path.display(), "kept files could not be removed");
                }
                false
            });
            going
        });
        let going = going.await.unwrap_or_default();
        tell::while_running(&root, Swept { going }).await;
    });
}

/// Removes what is kept for sessions that were deleted while nobody was
/// there to hear of it.
fn remove_orphans(actor: &Root) {
    let Some(config) = &actor.model.config else {
        return;
    };
    let (Some(sessions), Some(database)) = (&config.sessions, actor.model.database.clone()) else {
        return;
    };
    let (store, folder) = (sessions.store.clone(), config.folder.clone());
    actor.handle().tracker().spawn(async move {
        // Looked at first: a session made meanwhile is then on the list.
        let Ok(before) = off_thread(move || limit::folders(&folder)).await else {
            return;
        };
        if before.is_empty() {
            return;
        }
        let listed = store.ask_with_timeout(ListSessions, LONGEST_LIST).await;
        // Without a list nothing is known to be gone.
        let Some(Ok(sessions)) = listed.ok().map(|listed| listed.result) else {
            return;
        };
        let there: HashSet<String> = sessions
            .iter()
            .map(|session| session.conversation_id.to_string())
            .collect();
        let _ = off_thread(move || limit::remove_orphans(&before, &database, &there)).await;
    });
}

async fn remove(folder: Folder, mark: Option<Arc<OpenMark>>) -> Result<usize, KeptFilesError> {
    let path = folder.path.clone();
    off_thread(move || limit::remove(&folder.path, mark.as_deref()))
        .await
        .and_then(|removed| removed.map_err(|error| error.to_string()))
        .map_err(|why| KeptFilesError::folder(&path, why))
}

/// Where a database is, however it is written.
fn resolved(database: &Path) -> PathBuf {
    std::fs::canonicalize(database)
        .or_else(|_| std::path::absolute(database))
        .unwrap_or_else(|_| database.to_path_buf())
}

/// Runs `work` on a thread that may block.
async fn off_thread<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    let done = tokio::task::spawn_blocking(work).await;
    done.map_err(|error| error.to_string())
}
