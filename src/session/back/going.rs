//! An open chat goes back.
//!
//! The [`Rules`](crate::session::rules::Rules) say when it may. Then the
//! files go back, and after them the conversation, each in work that answers
//! with a message. How far that is stands in [`Going`], which the actor of a
//! chat hands on when it has to start again: nothing is done twice, and
//! whoever asked is answered.
//!
//! Going back on the conversation ends the session. The store has given the
//! chat's name to a new conversation by then, and the front end opens that
//! name again, with the system prompt, tools and folders only it knows how
//! to put together.

use super::told::{not_known, still_stands, Did, Done};
use super::{points, undoable, Point, Work};
use crate::conversation::Conversation;
use crate::kept_files::{
    CopyKept, FileChange, KeepFilesOf, LetGoOfFiles, ListChanges, Named, PutBack, TurnChanges,
};
use crate::memory::note::wrap_within;
use crate::memory::{
    BranchSession, Branched, ListSessions, ReleaseSession, SaveSessionTurn, SessionBranch,
    SessionInfo, SessionTurn,
};
use crate::messages::Message;
use crate::prompt::BackgroundTurn;
use crate::secrets::Secrets;
use crate::session::chat::{apply, Chat, ChatSession, Doing, Setup};
use crate::session::ledger::Place;
use crate::session::note::{is_question, Kept};
use crate::session::open::{everything, STORE_REPLY};
use crate::session::row::{Question, Row, RowId, What};
use crate::session::rules::Event;
use crate::types::{ConversationId, TurnId};
use acton_reactive::prelude::*;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

/// How long the files get to go back. Whoever keeps them looks at each one,
/// and a slow disk is no reason to call it off: after this long, nobody
/// knows how far it is.
const FILES: Duration = Duration::from_secs(120);

/// How often the store is asked to branch the chat when it does not answer.
/// Asking again is safe.
const TRIES: usize = 2;

/// The most the note in a chat that went back holds, in bytes.
const NOTE: usize = 8_000;

/// To an open chat: which messages can be gone back to?
///
/// It changes nothing. The answer is [`PlacesFound`], and it is about this
/// moment: ask when the person wants to see it, and once more after they
/// went back. A file can change at any time, and one that did since they
/// were shown it stays as it is.
#[acton_message]
pub struct WhereTo;

/// Reply to [`WhereTo`].
#[acton_message]
pub struct PlacesFound {
    /// Where the chat can go.
    pub places: Places,
}

impl Request for WhereTo {
    type Response = PlacesFound;
}

/// Where a chat can be taken back to.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Places {
    /// The person's messages, oldest first.
    pub points: Vec<Point>,
    /// The last going back on files, while it can be undone: see
    /// [`GoBack::undoing`].
    pub undo: Option<TurnId>,
    /// Whether the conversation can go back. It can in a chat that is saved.
    pub conversation: bool,
    /// Why nothing is known of the files, when that failed. The points then
    /// offer the conversation alone, as they do where no files are kept.
    pub files_unknown: Option<Arc<str>>,
}

/// To an open chat: go back to before a message of the person's.
///
/// It is refused while something runs or waits, and [`Stop`] or
/// [`TakeBack`] what does first. While the chat goes back it takes nothing
/// new, which [`View::going_back`] shows. The answer is [`WentBack`]. Ask
/// with [`ask_with_timeout`](ActorHandle::ask_with_timeout) and a few
/// minutes: what is not saved is saved first, and files can be on a slow
/// disk.
///
/// The files go back first. When it is not known whether they did, the
/// conversation stays.
///
/// ```rust,ignore
/// let asked = GoBack::both(point.at.clone(), "main-before-1431")
///     .titled("main, before 14:31");
/// let went = chat.ask_with_timeout(asked, Duration::from_secs(300)).await?;
/// ```
///
/// [`Stop`]: crate::session::chat::Stop
/// [`TakeBack`]: crate::session::chat::TakeBack
/// [`View::going_back`]: crate::session::view::View::going_back
#[acton_message]
pub struct GoBack {
    wanted: Wanted,
}

#[derive(Clone, Debug)]
enum Wanted {
    Before {
        row: RowId,
        /// The files that go back although somebody else changed them.
        files: Option<Vec<Named>>,
        conversation: Option<SetAsideAs>,
    },
    Undo(TurnId),
}

/// What the chat is called from then on that keeps everything.
#[derive(Clone, Debug)]
struct SetAsideAs {
    name: String,
    title: Option<String>,
}

impl SetAsideAs {
    fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            title: None,
        }
    }
}

impl GoBack {
    /// Puts the files back to how they were before the message `row`, with
    /// what commands changed in them. The conversation goes on where it is,
    /// and the model is told which files changed.
    #[must_use]
    pub const fn files(row: RowId) -> Self {
        Self::before(row, Some(Vec::new()), None)
    }

    /// Goes back on the conversation, and leaves the files as they are.
    ///
    /// Nothing of it is deleted. The chat goes on under its name as a new
    /// conversation, with everything that was said before `row`, and the old
    /// one is kept as `set_aside_as`, or that with a number when it is taken.
    /// The model is told which of its changes still stand.
    #[must_use]
    pub fn conversation(row: RowId, set_aside_as: impl Into<String>) -> Self {
        Self::before(row, None, Some(SetAsideAs::new(set_aside_as)))
    }

    /// Does both.
    #[must_use]
    pub fn both(row: RowId, set_aside_as: impl Into<String>) -> Self {
        Self::before(row, Some(Vec::new()), Some(SetAsideAs::new(set_aside_as)))
    }

    /// Undoes the last going back on files: [`Places::undo`] or
    /// [`Done::undo`]. The conversation stays where it is.
    #[must_use]
    pub const fn undoing(turn: TurnId) -> Self {
        Self {
            wanted: Wanted::Undo(turn),
        }
    }

    const fn before(
        row: RowId,
        files: Option<Vec<Named>>,
        conversation: Option<SetAsideAs>,
    ) -> Self {
        Self {
            wanted: Wanted::Before {
                row,
                files,
                conversation,
            },
        }
    }

    /// Puts this file back too, although somebody else changed or removed
    /// it: one of [`Work::asks_for`], as the person was shown it. It stays
    /// when it has changed since. Only for a going back on files.
    #[must_use]
    pub fn naming(mut self, file: &FileChange) -> Self {
        if let Wanted::Before {
            files: Some(files), ..
        } = &mut self.wanted
        {
            files.push(Named {
                path: file.path.clone(),
                seen: file.seen.clone(),
            });
        }
        self
    }

    /// What the old chat is called when it is shown. Only for a going back
    /// on the conversation.
    #[must_use]
    pub fn titled(mut self, title: impl Into<String>) -> Self {
        if let Wanted::Before {
            conversation: Some(aside),
            ..
        } = &mut self.wanted
        {
            aside.title = Some(title.into());
        }
        self
    }
}

impl Wanted {
    const fn wants_files(&self) -> bool {
        matches!(self, Self::Undo(_) | Self::Before { files: Some(_), .. })
    }

    const fn wants_conversation(&self) -> bool {
        matches!(
            self,
            Self::Before {
                conversation: Some(_),
                ..
            }
        )
    }
}

/// Reply to [`GoBack`].
#[acton_message]
pub struct WentBack {
    /// What became of it, or why nothing was changed.
    pub result: Result<GoneBack, NotBack>,
}

impl Request for GoBack {
    type Response = WentBack;
}

impl WentBack {
    /// The conversation the chat goes on as, when it is another one now.
    #[must_use]
    pub fn goes_on(&self) -> Option<&ConversationId> {
        match self.result.as_ref().ok()?.conversation.as_ref()? {
            ConversationBack::GoesOn { conversation, .. } => Some(conversation),
            _ => None,
        }
    }
}

/// What became of a [`GoBack`].
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct GoneBack {
    /// The message that was gone back to. After going back on the
    /// conversation it is the person's to change and send again. `None` when
    /// a going back was undone.
    pub message: Option<Question>,
    /// The files. `None` when they were not asked for.
    pub files: Option<FilesBack>,
    /// The conversation. `None` when it was not asked for.
    pub conversation: Option<ConversationBack>,
    /// After an undoing, which brings only files back: the session that has
    /// the conversation as it was before it went back, when it did.
    pub earlier: Option<String>,
}

impl GoneBack {
    const fn files_done(&self) -> Option<&Done> {
        match &self.files {
            Some(FilesBack::Done(done)) => Some(done),
            _ => None,
        }
    }

    const fn ends_the_session(&self) -> bool {
        matches!(
            self.conversation,
            Some(ConversationBack::GoesOn { .. } | ConversationBack::Unknown { .. })
        )
    }
}

/// What became of the files.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FilesBack {
    /// Which went back and which did not.
    Done(Done),
    /// Nobody knows which files went back. Say so: some may have. The model
    /// is told the same.
    Unknown {
        /// Why.
        why: Arc<str>,
    },
}

/// What became of the conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConversationBack {
    /// It went back, and this session is over. Open the chat again by its
    /// name: it has this ID now.
    GoesOn {
        /// The conversation it goes on as.
        conversation: ConversationId,
        /// The name everything that was said is kept under.
        set_aside: String,
    },
    /// It did not go back. The session goes on as it was.
    Stays {
        /// Why. `None` when it was not tried, because it is not known which
        /// files went back.
        why: Option<Arc<str>>,
    },
    /// The store did not say whether it went back. The session is over all
    /// the same, because the chat's name may be another conversation's now.
    /// Open that name again, and what the chat holds shows it.
    Unknown {
        /// Why.
        why: Arc<str>,
    },
}

/// Why a chat did not go back. Nothing was changed, except after
/// [`LetGo`](Self::LetGo).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotBack {
    /// A turn or a command of the person's runs.
    Busy,
    /// A message waits to be sent.
    Waiting,
    /// It is going back already.
    GoingBack,
    /// The chat is closing.
    Closing,
    /// Something of the chat could not be saved, and would be lost.
    NotSaved {
        /// Why.
        why: Arc<str>,
    },
    /// The chat is not saved at all, so its conversation cannot go back.
    /// Files can.
    NoStore,
    /// The chat has no such message of the person's.
    NoSuchMessage,
    /// Nothing is known of what was changed since the message, or no files
    /// are kept in this chat.
    NothingKept,
    /// There is no such going back, or a turn came after it.
    CannotUndo,
    /// The files could not be put back, and none was.
    Files {
        /// Why.
        why: Arc<str>,
    },
    /// The chat was closed before it was done. What of it was done is not
    /// known.
    LetGo,
}

/// A going back that was asked for.
#[derive(Clone, Debug)]
pub(in crate::session) struct Going {
    asker: OutboundEnvelope,
    wanted: Wanted,
    step: Step,
    /// The ID of the conversation the chat goes on as. It is the same each
    /// time the store is asked.
    goes_on: ConversationId,
    /// What to answer, once that is known.
    went: Option<WentBack>,
}

#[derive(Clone, Debug)]
enum Step {
    /// Nothing was begun.
    Asked,
    /// The files are looked at and put back.
    Files,
    /// The store is asked to branch the chat.
    Conversation(Arc<Looked>),
}

impl Going {
    /// Whom to answer, and with what, when the session is over.
    pub(in crate::session) fn over(self) -> (OutboundEnvelope, WentBack) {
        let result = Err(NotBack::LetGo);
        (self.asker, self.went.unwrap_or(WentBack { result }))
    }
}

/// What was found of the files, and done to them.
#[derive(Clone, Debug, Default)]
struct Looked {
    gone: GoneBack,
    /// What was known of the chat's files before any was put back.
    changes: Vec<TurnChanges>,
    since: Work,
    /// What the model was told, in this conversation.
    told: Option<Arc<str>>,
}

/// The files are back, or stay.
#[acton_message]
struct FilesLooked {
    result: Result<Arc<Looked>, NotBack>,
}

/// The conversation is back, or stays.
#[acton_message]
struct AllDone {
    gone: GoneBack,
    told: Option<Arc<str>>,
}

pub(in crate::session) fn handlers(chat: &mut ManagedActor<Idle, ChatSession>) {
    // It only reads, so the chat goes on meanwhile.
    chat.act_on::<WhereTo>(|actor, ctx| {
        let setup = actor.model.setup();
        let rows = actor.model.rules.view().rows;
        let asker = ctx.reply_envelope();
        Reply::pending(async move {
            let (changes, files_unknown) = match changes_of(&setup).await {
                Ok(changes) => (changes.unwrap_or_default(), None),
                Err(why) => (Vec::new(), Some(why)),
            };
            let places = Places {
                points: points(&rows, &changes),
                undo: undoable(&changes).map(|last| last.turn.clone()),
                conversation: setup.place.is_some(),
                files_unknown,
            };
            asker.send(PlacesFound { places }).await;
        })
    });
    chat.mutate_on::<GoBack>(|actor, ctx| {
        let going = Going {
            asker: ctx.reply_envelope(),
            wanted: ctx.message().wanted.clone(),
            step: Step::Asked,
            goes_on: ConversationId::new(),
            went: None,
        };
        let not = if actor.model.carried.going_back.is_some() {
            Some(NotBack::GoingBack)
        } else {
            cannot(&going.wanted, actor)
        };
        if let Some(why) = not {
            let went = WentBack { result: Err(why) };
            return Reply::pending(async move { going.asker.send(went).await });
        }
        // The rules may say at once that it can begin.
        actor.model.carried.going_back = Some(going);
        apply(actor, |_| Event::GoBackRequested).0.all()
    });
    chat.mutate_on::<FilesLooked>(|actor, ctx| {
        let result = ctx.message().result.clone();
        let Some(going) = &mut actor.model.carried.going_back else {
            return Reply::ready();
        };
        let looked = match result {
            Ok(looked) => looked,
            Err(why) => return over(actor, Err(why), None).all(),
        };
        let stays = looked.gone.conversation.is_some();
        if going.wanted.wants_conversation() && !stays {
            going.step = Step::Conversation(looked);
            go(actor);
            crate::session::chat::publish(&mut actor.model);
            return Reply::ready();
        }
        over(actor, Ok(looked.gone.clone()), looked.told.clone()).all()
    });
    chat.mutate_on::<AllDone>(|actor, ctx| {
        let AllDone { gone, told } = ctx.message().clone();
        over(actor, Ok(gone), told).all()
    });
}

/// What speaks against it before anything is looked at.
fn cannot(wanted: &Wanted, actor: &Chat) -> Option<NotBack> {
    let setup = actor.model.setup();
    if let Wanted::Before { row, .. } = wanted {
        let rows = actor.model.rules.view().rows;
        if message_at(&rows, row).is_none() {
            return Some(NotBack::NoSuchMessage);
        }
    }
    if wanted.wants_conversation() && setup.place.is_none() {
        return Some(NotBack::NoStore);
    }
    (wanted.wants_files() && setup.companions.files.is_none()).then_some(NotBack::NothingKept)
}

/// Says no to the going back that was asked for.
pub(in crate::session) fn refuse(actor: &mut Chat, why: NotBack, doing: &mut Doing) {
    if let Some(going) = actor.model.carried.going_back.take() {
        let went = WentBack { result: Err(why) };
        doing.then(async move { going.asker.send(went).await });
    }
}

/// Goes back, from where an earlier run of the actor left off.
pub(in crate::session) fn go(actor: &mut Chat) {
    let setup = actor.model.setup();
    let me = actor.handle().clone();
    let rows = actor.model.rules.view().rows;
    let Some(going) = &mut actor.model.carried.going_back else {
        return;
    };
    let wanted = going.wanted.clone();
    let work = match &going.step {
        Step::Asked => {
            going.step = Step::Files;
            BackgroundTurn::start(&me, files(setup, rows, wanted))
        }
        // They were being put back when that run stopped. Doing it again
        // would find some of them back, and could not say which.
        Step::Files if wanted.wants_files() => {
            BackgroundTurn::start(&me, lost(setup, wanted, rows))
        }
        Step::Files => BackgroundTurn::start(&me, files(setup, rows, wanted)),
        Step::Conversation(looked) => {
            let (looked, goes_on) = (Arc::clone(looked), going.goes_on.clone());
            BackgroundTurn::start(&me, conversation(setup, rows, wanted, looked, goes_on))
        }
    };
    actor.model.working = Some(work);
}

/// It is over, one way or the other. `told` is what the conversation was
/// given to read.
fn over(actor: &mut Chat, result: Result<GoneBack, NotBack>, told: Option<Arc<str>>) -> Doing {
    let setup = actor.model.setup();
    let noted = told.map(|note| (RowId::new(), note));
    if let (Some((row, _)), Some(_)) = (&noted, &setup.place) {
        let history = setup.conversation.history();
        let ledger = &mut actor.model.carried.ledger;
        ledger.keep_note(row.clone(), &history);
    }
    let goes_on_elsewhere = result.as_ref().is_ok_and(GoneBack::ends_the_session);
    let went = WentBack { result };
    if went.result.is_ok() {
        actor.model.carried.gauge.starts_over();
    }
    let mut asker = None;
    if goes_on_elsewhere {
        // Whoever asked opens the chat again as soon as they hear of it, so
        // they hear last of all.
        if let Some(going) = &mut actor.model.carried.going_back {
            going.went = Some(went.clone());
        }
    } else {
        asker = actor.model.carried.going_back.take();
    }
    let event = |at| Event::WentBack {
        noted,
        goes_on_elsewhere,
        at,
    };
    let (mut doing, _) = apply(actor, event);
    if let Some(going) = asker {
        doing.then(async move { going.asker.send(went).await });
    }
    doing
}

fn message_at<'a>(rows: &'a [Row], row: &RowId) -> Option<&'a Question> {
    rows.iter().find_map(|held| match &held.what {
        What::Question(asked) if held.id == *row => Some(asked),
        _ => None,
    })
}

/// What is known of the files the chat changed. `None` where none are kept.
async fn changes_of(setup: &Setup) -> Result<Option<Vec<TurnChanges>>, Arc<str>> {
    let Some(kept) = &setup.companions.files else {
        return Ok(None);
    };
    let asked = ListChanges::new(setup.conversation.id().clone());
    match kept.ask_with_timeout(asked, FILES).await {
        Ok(listed) => match listed.result {
            Ok(changes) => Ok(Some(changes)),
            Err(error) => Err(error.to_string().into()),
        },
        Err(error) => Err(error.to_string().into()),
    }
}

/// Gives the conversation a note, and waits until its history has it.
async fn tell(conversation: &Conversation, note: Option<String>) -> Option<Arc<str>> {
    let note = note?;
    conversation.note(note.as_str()).await;
    if let Err(error) = conversation.sync().await {
        tracing::warn!(%error, "what went back may be saved with a later turn");
    }
    Some(note.into())
}

/// Puts the files back, if that was asked for.
async fn files(setup: Arc<Setup>, rows: Arc<[Row]>, wanted: Wanted) -> FilesLooked {
    let result = put_back(&setup, &rows, &wanted).await.map(Arc::new);
    FilesLooked { result }
}

async fn put_back(setup: &Setup, rows: &[Row], wanted: &Wanted) -> Result<Looked, NotBack> {
    let listed = changes_of(setup).await;
    let changes = match listed {
        Ok(changes) => changes.unwrap_or_default(),
        Err(why) if wanted.wants_files() => return Err(NotBack::Files { why }),
        // The conversation can go back without.
        Err(why) => {
            tracing::warn!(error = %why, "it is not known which files a chat that goes back changed");
            Vec::new()
        }
    };
    let (message, since, did, also) = match wanted {
        Wanted::Undo(turn) => {
            let last = undoable(&changes).filter(|last| last.turn == *turn);
            let last = last.ok_or(NotBack::CannotUndo)?;
            let since = Work {
                before: Some(last.turn.clone()),
                files: last.files.clone(),
                ..Work::default()
            };
            (None, since, Did::Undid, Vec::new())
        }
        Wanted::Before { row, files, .. } => {
            let point = points(rows, &changes)
                .into_iter()
                .find(|point| point.at == *row)
                .ok_or(NotBack::NoSuchMessage)?;
            let also = files.clone().unwrap_or_default();
            (Some(point.message), point.since, Did::PutBack, also)
        }
    };
    let mut looked = Looked {
        changes,
        since,
        ..Looked::default()
    };
    looked.gone.message = message;
    if !wanted.wants_files() {
        return Ok(looked);
    }
    let (Some(kept), Some(before)) = (&setup.companions.files, looked.since.before.clone()) else {
        return Err(NotBack::NothingKept);
    };
    let mut asked = PutBack::new(setup.conversation.id().clone(), before);
    asked.also = also;
    let done = match kept.ask_with_timeout(asked, FILES).await {
        Ok(answered) => {
            let restored = answered.result.map_err(|error| NotBack::Files {
                why: error.to_string().into(),
            })?;
            Done::of(did, restored, &looked.since.files)
        }
        Err(error) => {
            let why = Arc::from(error.to_string());
            return Ok(nobody_knows(setup, wanted, looked, why).await);
        }
    };
    if !wanted.wants_conversation() {
        let said = looked.gone.message.as_ref();
        let note = done.note(said.map_or("", |said| &*said.text));
        looked.told = tell(&setup.conversation, note).await;
    }
    if matches!(wanted, Wanted::Undo(_)) {
        looked.gone.earlier = earlier(setup).await;
    }
    looked.gone.files = Some(FilesBack::Done(done));
    Ok(looked)
}

/// The session this chat goes on from, with what was said since. `None` when
/// this chat never went back, and when the store doesn't say.
async fn earlier(setup: &Setup) -> Option<String> {
    let place = setup.place.as_ref()?;
    let listed = place.store.ask_with_timeout(ListSessions, STORE_REPLY);
    let sessions = listed.await.ok()?.result.ok()?;
    let is_it = |session: &SessionInfo| {
        let mark = session.set_aside.as_ref();
        mark.is_some_and(|mark| mark.by == place.conversation)
    };
    Some(sessions.into_iter().find(is_it)?.name)
}

/// Says what is left to say when nobody knows which files went back. The
/// conversation stays, and hears of it.
async fn nobody_knows(setup: &Setup, wanted: &Wanted, mut looked: Looked, why: Arc<str>) -> Looked {
    let note = not_known(looked.since.files.iter());
    looked.told = tell(&setup.conversation, Some(note)).await;
    looked.gone.files = Some(FilesBack::Unknown { why });
    if wanted.wants_conversation() {
        looked.gone.conversation = Some(ConversationBack::Stays { why: None });
    }
    looked
}

/// Ends a going back on files that stopped halfway.
async fn lost(setup: Arc<Setup>, wanted: Wanted, rows: Arc<[Row]>) -> FilesLooked {
    let mut looked = Looked::default();
    if let Wanted::Before { row, .. } = &wanted {
        looked.gone.message = message_at(&rows, row).cloned();
    }
    let why = Arc::from("the chat had to start again while files were put back");
    let looked = nobody_knows(&setup, &wanted, looked, why).await;
    FilesLooked {
        result: Ok(Arc::new(looked)),
    }
}

/// Has the chat go on from an earlier message as `goes_on`.
async fn conversation(
    setup: Arc<Setup>,
    rows: Arc<[Row]>,
    wanted: Wanted,
    looked: Arc<Looked>,
    goes_on: ConversationId,
) -> AllDone {
    let mut gone = looked.gone.clone();
    let went = branch(&setup, &rows, &wanted, &looked, goes_on).await;
    let told = match &went {
        // It hears what it would have, had only the files been asked for.
        // So it does when it may have to go on as it is.
        ConversationBack::Stays { .. } | ConversationBack::Unknown { .. } => {
            let said = gone.message.as_ref().map_or("", |said| &*said.text);
            let note = gone.files_done().and_then(|done| done.note(said));
            tell(&setup.conversation, note).await
        }
        ConversationBack::GoesOn { .. } => None,
    };
    gone.conversation = Some(went);
    AllDone { gone, told }
}

async fn branch(
    setup: &Setup,
    rows: &[Row],
    wanted: &Wanted,
    looked: &Looked,
    goes_on: ConversationId,
) -> ConversationBack {
    let stays = |why: String| ConversationBack::Stays {
        why: Some(why.into()),
    };
    let (
        Some(place),
        Wanted::Before {
            row,
            conversation: Some(aside),
            ..
        },
    ) = (&setup.place, wanted)
    else {
        return stays("the chat is not saved".to_string());
    };
    let (said, notes) = match everything(&place.store, &place.conversation).await {
        Ok(everything) => everything,
        Err(error) => return stays(error.to_string()),
    };
    let secrets = place.secrets.now().await;
    let Some(spot) = Spot::of(rows, row, &said, &notes, &secrets) else {
        return stays("the message is not among those that are saved".to_string());
    };
    let words = looked.gone.message.as_ref().map_or("", |said| &*said.text);
    let mut branch = SessionBranch::new(
        &place.session,
        goes_on.clone(),
        spot.keep,
        said.len(),
        &aside.name,
    )
    .with_notes(spot.turns)
    .before_message(
        secrets
            .taken_out_of(words)
            .unwrap_or_else(|| words.to_string()),
    );
    branch.title.clone_from(&aside.title);
    // Before it is known whether it goes back: the store may not say, and
    // the chat that is opened then must not be held to less than this one.
    if let Some(desk) = setup.ai.approvals() {
        desk.goes_on_from(&place.conversation, &goes_on).await;
    }
    let branched = match ask_to_branch(place, branch).await {
        Ok(branched) => branched,
        Err(went) => return went,
    };

    // From here on the chat has gone back, whatever else goes wrong.
    let called = later_answers(rows, row).any(|answer| !answer.tools.is_empty());
    let note = still_stands(&looked.since, looked.gone.files_done(), called);
    if let Some(note) = note {
        leave_a_note(place, &goes_on, spot.keep, &note, &secrets).await;
    }
    let mut turns = turns_before(&looked.changes, rows, row);
    // The files are one and the same for both chats, so the last going back
    // on them can be undone from the one that goes on.
    let now = looked.gone.files_done().and_then(|done| done.undo.clone());
    let undo = now.or_else(|| Some(undoable(&looked.changes)?.turn.clone()));
    turns.extend(undo.filter(|undo| !turns.contains(undo)));
    take_files_along(setup, &goes_on, turns).await;
    let set_aside = branched.set_aside.name;
    let name = set_aside.clone();
    place.store.send(ReleaseSession { name }).await;
    ConversationBack::GoesOn {
        conversation: goes_on,
        set_aside,
    }
}

async fn ask_to_branch(place: &Place, branch: SessionBranch) -> Result<Branched, ConversationBack> {
    let mut why = Arc::from("");
    for _ in 0..TRIES {
        let branch = branch.clone();
        let asked = place
            .store
            .ask_with_timeout(BranchSession { branch }, STORE_REPLY);
        match asked.await {
            Ok(answered) => {
                return answered.result.map_err(|error| ConversationBack::Stays {
                    why: Some(error.to_string().into()),
                })
            }
            Err(error) => why = Arc::from(error.to_string()),
        }
    }
    Err(ConversationBack::Unknown { why })
}

/// Saves a note as the first thing the chat holds after its new end, so that
/// the model reads it with the next question. The place it is for keeps a
/// second copy out, should this be done again.
async fn leave_a_note(
    place: &Place,
    conversation: &ConversationId,
    at: usize,
    note: &str,
    secrets: &Secrets,
) {
    let note = secrets.clean(&Message::user(wrap_within(note, NOTE)));
    let turn = SessionTurn::new(&place.session, conversation.clone(), vec![note], Vec::new());
    let turn = turn.starting_at(at);
    let saved = place
        .store
        .ask_with_timeout(SaveSessionTurn { turn }, STORE_REPLY)
        .await;
    let failed = match saved.map(|saved| saved.result) {
        Ok(Ok(_)) => return,
        Ok(Err(error)) => error.to_string(),
        Err(error) => error.to_string(),
    };
    tracing::warn!(error = %failed, "a chat that went back is not told which changes still stand");
}

/// Gives the chat that goes on what is kept for `turns`, so that it can go
/// back further.
async fn take_files_along(setup: &Setup, to: &ConversationId, turns: Vec<TurnId>) {
    let Some(kept) = setup
        .companions
        .files
        .as_ref()
        .filter(|_| !turns.is_empty())
    else {
        return;
    };
    let from = setup.conversation.id().clone();
    let failed = match kept.ask(KeepFilesOf::new(to.clone())).await {
        Ok(opened) => match opened.result {
            Ok(()) => {
                let copy = CopyKept::new(from, to.clone(), turns);
                match kept.ask_with_timeout(copy, FILES).await {
                    Ok(copied) => copied.result.err().map(|error| error.to_string()),
                    Err(error) => Some(error.to_string()),
                }
            }
            Err(error) => Some(error.to_string()),
        },
        Err(error) => Some(error.to_string()),
    };
    if let Some(error) = failed {
        tracing::warn!(%error, "a chat that went back cannot put files back from before that");
    }
    // Whoever opens the chat keeps its files again.
    let conversation = to.clone();
    kept.send(LetGoOfFiles { conversation }).await;
}

fn later_answers<'a>(
    rows: &'a [Row],
    row: &RowId,
) -> impl Iterator<Item = &'a crate::session::row::Answer> {
    let at = rows.iter().position(|held| held.id == *row);
    rows[at.unwrap_or(rows.len())..]
        .iter()
        .filter_map(|held| match &held.what {
            What::Answer(answer) => Some(&**answer),
            _ => None,
        })
}

/// The turns on the list of changes that came before the message, the goings
/// back among them: without those, what they put back would look like
/// somebody else's change.
fn turns_before(changes: &[TurnChanges], rows: &[Row], row: &RowId) -> Vec<TurnId> {
    let later: HashSet<&TurnId> = later_answers(rows, row)
        .filter_map(|answer| answer.turn.as_ref())
        .collect();
    changes
        .iter()
        .take_while(|change| !later.contains(&change.turn))
        .map(|change| change.turn.clone())
        .collect()
}

/// Where a message stands among those the store holds.
#[derive(Debug, PartialEq, Eq)]
struct Spot {
    /// How many messages come before it.
    keep: usize,
    /// The turns before it that have a note.
    turns: Vec<TurnId>,
}

impl Spot {
    /// The rows can hold less than the store, after the chat was cleared,
    /// and a question that no model could be sent. The notes know the number
    /// of the question a turn was about, so they are asked first. Without
    /// one the questions are counted, and the words have to be the same.
    fn of(
        rows: &[Row],
        row: &RowId,
        said: &[Message],
        notes: &[Kept],
        secrets: &Secrets,
    ) -> Option<Self> {
        let at = rows.iter().position(|held| held.id == *row)?;
        let (before, from) = rows.split_at(at);
        let What::Question(asked) = &from[0].what else {
            return None;
        };
        let tries = from[1..]
            .iter()
            .take_while(|held| !matches!(held.what, What::Question(_)));
        let noted = tries
            .filter_map(|held| match &held.what {
                What::Answer(answer) => answer.turn.as_ref(),
                _ => None,
            })
            .find_map(|turn| notes.iter().find(|kept| kept.turn_id == *turn));
        let number = noted.map_or_else(|| questions_in(before), |kept| kept.question);
        let (keep, message) = said
            .iter()
            .enumerate()
            .filter(|(_, message)| is_question(message))
            .nth(number)?;
        if noted.is_none() {
            let clean = secrets.clean(&Message::user(asked.content()));
            let read = |message: &Message| {
                crate::memory::note::read(message).map(|read| read.words.trim().to_string())
            };
            if read(message) != read(&clean) {
                return None;
            }
        }
        Some(Self {
            keep,
            turns: notes
                .iter()
                .filter(|kept| kept.question < number)
                .map(|kept| kept.turn_id.clone())
                .collect(),
        })
    }
}

/// How many questions these rows hold, with what was said while a turn ran.
fn questions_in(rows: &[Row]) -> usize {
    rows.iter()
        .map(|row| match &row.what {
            What::Question(_) => 1,
            What::Answer(answer) => answer.added.len(),
            _ => 0,
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::note::{Ending, Note};
    use crate::session::row::Answer;

    fn asked(words: &str) -> Row {
        Row::new(What::Question(Question::new(words)))
    }

    fn answered(turn: Option<&TurnId>) -> Row {
        let answer = Answer {
            turn: turn.cloned(),
            ..Answer::complete("Yes.")
        };
        Row::new(What::Answer(Arc::new(answer)))
    }

    fn noted(question: usize, turn: &TurnId) -> Kept {
        Kept::new(question, turn.clone(), Note::ended(Ending::Complete))
    }

    fn said(questions: &[&str]) -> Vec<Message> {
        let both = |words: &&str| [Message::user(*words), Message::assistant("Yes.")];
        questions.iter().flat_map(both).collect()
    }

    fn spot(rows: &[Row], at: usize, said: &[Message], notes: &[Kept]) -> Option<Spot> {
        Spot::of(rows, &rows[at].id, said, notes, &Secrets::default())
    }

    #[test]
    fn a_message_is_found_by_its_turn_after_the_chat_was_cleared() {
        let [one, two, three] = [TurnId::new(), TurnId::new(), TurnId::new()];
        let said = said(&["one", "two", "three"]);
        let notes = [noted(0, &one), noted(1, &two), noted(2, &three)];
        // What was said before is not among the rows.
        let rows = [
            asked("two"),
            answered(Some(&two)),
            asked("three"),
            answered(Some(&three)),
        ];
        let found = spot(&rows, 2, &said, &notes).expect("it is saved");
        assert_eq!((found.keep, found.turns), (4, vec![one, two]));
    }

    #[test]
    fn a_message_without_a_note_is_counted_and_has_to_say_the_same() {
        let said = said(&["one", "two"]);
        let rows = [asked("one"), answered(None), asked("two"), answered(None)];
        assert_eq!(spot(&rows, 2, &said, &[]).map(|spot| spot.keep), Some(2));

        let rows = [asked("one"), answered(None), asked("other"), answered(None)];
        assert_eq!(spot(&rows, 2, &said, &[]), None);
        // An answer is no place to go back to.
        assert_eq!(spot(&rows, 1, &said, &[]), None);
    }

    #[test]
    fn goings_back_before_the_message_come_along() {
        let turns: Vec<TurnId> = (0..3).map(|_| TurnId::new()).collect();
        let list: Vec<TurnChanges> = turns
            .iter()
            .map(|turn| TurnChanges {
                turn: turn.clone(),
                going_back: *turn == turns[1],
                files: Vec::new(),
                with_later: Vec::new(),
                others: 0,
            })
            .collect();
        let rows = [
            asked("one"),
            answered(Some(&turns[0])),
            asked("two"),
            answered(Some(&turns[2])),
        ];
        assert_eq!(turns_before(&list, &rows, &rows[2].id), turns[..2]);
        assert_eq!(turns_before(&list, &rows, &rows[0].id), []);
    }
}
