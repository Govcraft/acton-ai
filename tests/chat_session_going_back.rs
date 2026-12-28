//! An open chat goes back to an earlier message, as an application outside
//! the CLI sees it.

mod mock_llm;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use acton_ai::kept_files::{
    CopyKept, FileNow, KeepFilesOf, KeepTurnFiles, KeptFiles, KeptFilesConfig, LetGoOfFiles,
    ListChanges, PutBack, WhyLeft,
};
use acton_ai::memory::{
    BranchSession, InitMemoryStore, ListSessions, LoadConversation, LoadTurnNotes, MemoryStore,
    PersistenceConfig, ReleaseSession, SaveSessionTurn, SessionInfo,
};
use acton_ai::mention::Attached;
use acton_ai::prelude::*;
use acton_ai::session::back::{
    ConversationBack, Did, Done, FilesBack, GoBack, GoneBack, NotBack, Places, WentBack, WhereTo,
};
use acton_ai::session::chat::{Pause, SessionClosed, Stop, Submit, CLOSE_LIMIT};
use acton_ai::session::open::OpenChat;
use acton_ai::session::row::{Question, What};
use acton_ai::session::sessions::{OpenSession, Session, Sessions};
use acton_ai::session::view::View;
use acton_ai::tools::builtins::WriteFileTool;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use serde_json::json;
use tokio::sync::{mpsc, Notify};
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

/// A runtime with a store, a folder to work in and somebody who keeps its
/// files.
struct App {
    ai: ActonAI,
    store: ActorHandle,
    kept: ActorHandle,
    sessions: ActorHandle,
    server: MockServer,
    work: tempfile::TempDir,
    _dir: tempfile::TempDir,
}

impl App {
    async fn new(script: Vec<Round>) -> Self {
        let server = MockServer::start(script).await;
        let ai = runtime_pointed_at(&server, "chat-goes-back").await;
        let dir = tempfile::tempdir().expect("a folder");
        let store = MemoryStore::spawn(&mut ai.runtime().clone()).await;
        let config = PersistenceConfig::new(dir.path().join("sessions.db").to_string_lossy());
        let ready = store.ask(InitMemoryStore { config }).await;
        ready.expect("it answers").result.expect("it opens");
        let kept = KeptFilesConfig::new(dir.path().join("kept"));
        let kept = KeptFiles::start(ai.runtime(), kept).await;
        let work = tempfile::tempdir().expect("a folder");
        Self {
            sessions: Sessions::start(&ai).await,
            ai,
            store,
            kept,
            server,
            work,
            _dir: dir,
        }
    }

    async fn open(&self) -> Session {
        self.open_through(&self.store, Some(&self.kept)).await
    }

    async fn open_through(&self, store: &ActorHandle, kept: Option<&ActorHandle>) -> Session {
        self.open_all("main", store, kept).await
    }

    async fn open_named(&self, name: &str) -> Session {
        self.open_all(name, &self.store, Some(&self.kept)).await
    }

    /// Opens a chat whose model writes files.
    async fn open_all(
        &self,
        name: &str,
        store: &ActorHandle,
        kept: Option<&ActorHandle>,
    ) -> Session {
        let opened = OpenChat::named(name).or_create().ask(&self.store).await;
        let opened = opened.expect("it opens");
        let tool = WriteFileTool::new().with_root(self.work.path().to_path_buf());
        let conversation = opened
            .conversation(&self.ai)
            .with_tool_executor(WriteFileTool::config().definition, tool)
            .expect("the name is free")
            .build()
            .await;
        let mut open = OpenSession::new(&self.ai, &conversation)
            .saved_as(&opened, store)
            .with_rows(opened.rows(&self.store).await.expect("it is read"));
        if let Some(kept) = kept {
            open = open.keeping_files(kept);
        }
        open.ask(&self.sessions).await.expect("the session starts")
    }

    fn file(&self, name: &str) -> Option<String> {
        std::fs::read_to_string(self.work.path().join(name)).ok()
    }

    async fn chats(&self) -> Vec<SessionInfo> {
        let listed = self.store.ask(ListSessions).await.expect("it answers");
        listed.result.expect("a list")
    }

    fn last_request(&self) -> String {
        let requests = self.server.requests();
        requests.last().map(ToString::to_string).unwrap_or_default()
    }
}

/// The rounds of a turn that writes `content` to `path`.
fn writes(path: &str, content: &str) -> [Round; 2] {
    let arguments = json!({"path": path, "content": content});
    let call = Round::tool_call(&format!("call_{content}"), "write_file", arguments);
    [call, Round::text(&format!("Wrote {content}."))]
}

/// Two turns: one writes `a`, and the other writes it again, and `b`.
fn two_turns() -> Vec<Round> {
    let [first, wrote] = writes("a", "one");
    let [second, _] = writes("a", "two");
    let [third, wrote_both] = writes("b", "three");
    vec![first, wrote, second, third, wrote_both]
}

/// Asks `one` and `two` of a chat that is scripted as [`two_turns`].
async fn say_both(session: &Session) {
    answered(session, "one", 2).await;
    answered(session, "two", 4).await;
}

async fn once(session: &Session, wanted: impl Fn(&View) -> bool + Sync) -> View {
    let mut watch = session.watch();
    let seen = timeout(PATIENCE, watch.wait_for(|view| wanted(view))).await;
    match seen {
        Ok(view) => view.expect("the session is there").clone(),
        Err(_) => panic!("it did not come to that: {:#?}", session.view()),
    }
}

/// Asks `text`, and waits until the chat has this many rows, all saved.
async fn answered(session: &Session, text: &str, rows: usize) -> View {
    let chat = session.running().await.expect("it runs");
    let submitted = chat.ask(Submit::new(Question::new(text))).await;
    assert_eq!(submitted.expect("it answers").refused, None);
    let done = |view: &View| {
        view.turn.is_none() && view.unsaved.rows.is_empty() && view.rows.len() == rows
    };
    once(session, done).await
}

async fn places(session: &Session) -> Places {
    let chat = session.running().await.expect("it runs");
    let found = chat.ask_with_timeout(WhereTo, PATIENCE).await;
    found.expect("it answers").places
}

async fn go(session: &Session, back: GoBack) -> Result<GoneBack, NotBack> {
    let chat = session.running().await.expect("it runs");
    let went = chat.ask_with_timeout(back, PATIENCE).await;
    went.expect("it answers").result
}

fn done(gone: &GoneBack) -> &Done {
    match &gone.files {
        Some(FilesBack::Done(done)) => done,
        other => panic!("the files went back, not {other:?}"),
    }
}

fn goes_on(gone: &GoneBack) -> (ConversationId, &str) {
    match &gone.conversation {
        Some(ConversationBack::GoesOn {
            conversation,
            set_aside,
            ..
        }) => (conversation.clone(), set_aside),
        other => panic!("the conversation went back, not {other:?}"),
    }
}

/// The files that went back, and whether each is there.
fn names(done: &Done) -> Vec<(&str, bool)> {
    let name = |path: &'_ Path| path.file_name().expect("a name").to_owned();
    let mut names: Vec<_> = done
        .files
        .iter()
        .map(|file| (if name(&file.path) == "a" { "a" } else { "b" }, file.there))
        .collect();
    names.sort_unstable();
    names
}

fn questions(view: &View) -> Vec<String> {
    let asked = view.rows.iter().filter_map(|row| match &row.what {
        What::Question(asked) => Some(asked.text.to_string()),
        _ => None,
    });
    asked.collect()
}

fn noted(view: &View) -> Vec<String> {
    let noted = view.rows.iter().filter_map(|row| match &row.what {
        What::Noted(note) => Some(note.to_string()),
        _ => None,
    });
    noted.collect()
}

#[tokio::test]
async fn files_go_back_the_model_hears_of_it_and_it_can_be_undone() {
    let mut script = two_turns();
    script.push(Round::text("I see."));
    let app = App::new(script).await;
    let session = app.open().await;
    say_both(&session).await;
    let found = places(&session).await;
    assert_eq!((found.points.len(), found.undo.clone()), (2, None));
    assert_eq!(found.points[1].since.goes_back().count(), 2);

    let back = GoBack::files(found.points[1].at.clone());
    let gone = go(&session, back).await.expect("they go back");

    assert_eq!(gone.message, Some(Question::new("two")));
    assert_eq!(gone.conversation, None);
    assert_eq!(names(done(&gone)), [("a", true), ("b", false)]);
    assert_eq!(
        (app.file("a").as_deref(), app.file("b")),
        (Some("one"), None)
    );
    let saved = |view: &View| view.unsaved.rows.is_empty() && view.rows.len() == 5;
    let view = once(&session, saved).await;
    let told = noted(&view);
    assert!(told[0].contains("before the message \"two\""), "{told:?}");
    assert!(told[0].contains("No longer on disk"), "{told:?}");

    // The chat goes on, and hears of it also after it was closed.
    session.close(CLOSE_LIMIT).await;
    let session = app.open().await;
    assert_eq!(noted(&session.view()), told);
    let undo = places(&session).await.undo;
    assert_eq!(undo, done(&gone).undo);
    answered(&session, "three", 7).await;
    assert!(app.last_request().contains("The person put files back"));
    // That turn came after it.
    let undo = GoBack::undoing(undo.expect("it could be undone"));
    assert_eq!(go(&session, undo).await, Err(NotBack::CannotUndo));
    session.close(CLOSE_LIMIT).await;
}

#[tokio::test]
async fn a_going_back_is_undone_and_a_file_somebody_changed_stays_until_it_is_named() {
    let app = App::new(two_turns()).await;
    let session = app.open().await;
    say_both(&session).await;
    std::fs::write(app.work.path().join("a"), "mine").expect("it is written");
    let point = places(&session).await.points.remove(1);
    assert_eq!(point.since.asks_for().count(), 1);

    let back = GoBack::files(point.at.clone());
    let gone = go(&session, back).await.expect("one goes back");
    assert_eq!(names(done(&gone)), [("b", false)]);
    assert!(matches!(done(&gone).left[..], [(_, WhyLeft::ChangedSince)]));
    assert_eq!(app.file("a").as_deref(), Some("mine"));

    let undo = done(&gone).undo.clone().expect("a file went back");
    let undone = go(&session, GoBack::undoing(undo)).await;
    let undone = undone.expect("it is undone");
    assert_eq!(
        (undone.message.clone(), done(&undone).did),
        (None, Did::Undid)
    );
    assert_eq!(names(done(&undone)), [("b", true)]);
    assert_eq!(app.file("b").as_deref(), Some("three"));

    let point = places(&session).await.points.remove(1);
    let named = point.since.asks_for().next().expect("it was changed");
    assert_eq!(named.now, FileNow::ChangedSince);
    let back = GoBack::files(point.at.clone()).naming(named);
    let gone = go(&session, back).await.expect("both go back");
    assert_eq!(names(done(&gone)), [("a", true), ("b", false)]);
    assert_eq!(app.file("a").as_deref(), Some("one"));
    session.close(CLOSE_LIMIT).await;
}

/// The files went back to before the first message that wrote both, and then
/// go to a later one. What was promised is what happens, and nothing counts
/// as somebody else's change.
#[tokio::test]
async fn files_that_went_far_back_go_to_a_later_message_as_promised() {
    let [first, _] = writes("a", "one");
    let [second, wrote] = writes("b", "two");
    let [third, wrote_again] = writes("a", "three");
    let app = App::new(vec![first, second, wrote, third, wrote_again]).await;
    let session = app.open().await;
    say_both(&session).await;
    let at = |found: &Places, nth: usize| found.points[nth].at.clone();
    let back = GoBack::files(at(&places(&session).await, 0));
    go(&session, back).await.expect("both go back");
    assert_eq!((app.file("a"), app.file("b")), (None, None));

    let found = places(&session).await;
    let since = &found.points[1].since;
    assert_eq!(since.goes_back().count(), 2, "{since:?}");
    assert_eq!(since.asks_for().count() + since.stays().count(), 0);
    let back = GoBack::files(at(&found, 1));
    let gone = go(&session, back).await.expect("they go");

    assert_eq!(names(done(&gone)), [("a", true), ("b", true)]);
    assert_eq!(done(&gone).left, []);
    assert_eq!(app.file("a").as_deref(), Some("one"));
    assert_eq!(app.file("b").as_deref(), Some("two"));
    let left = &places(&session).await.points[1].since;
    assert_eq!(left.files, []);
    session.close(CLOSE_LIMIT).await;
}

#[tokio::test]
async fn the_conversation_goes_back_alone_and_its_files_can_follow_later() {
    let mut script = two_turns();
    script.push(Round::text("Other."));
    let app = App::new(script).await;
    let session = app.open().await;
    say_both(&session).await;
    let before = session.conversation().clone();
    let mut heard = closings(&app).await;

    let at = places(&session).await.points[1].at.clone();
    let back = GoBack::conversation(at, "main-before").titled("main, before 14:31");
    let gone = go(&session, back).await.expect("it goes back");

    assert_eq!(gone.message, Some(Question::new("two")));
    assert_eq!(gone.files, None);
    let (now, set_aside) = goes_on(&gone);
    assert_eq!(set_aside, "main-before");
    assert!(session.view().closing);
    let closed = timeout(PATIENCE, heard.recv()).await.expect("in time");
    let closed = closed.expect("it closed");
    assert_eq!(
        (closed.conversation, closed.goes_on),
        (before, Some(now.clone()))
    );

    // It can be opened at once, and the old one holds everything.
    let session = app.open().await;
    assert_eq!(session.conversation(), &now);
    let view = session.view();
    assert_eq!(questions(&view), ["one"]);
    let told = noted(&view);
    assert!(told[0].contains("still hold changes from then"), "{told:?}");
    assert_eq!(app.file("a").as_deref(), Some("two"));
    let old = OpenChat::named("main-before").ask(&app.store).await;
    let old = old.expect("nobody has it open");
    assert_eq!(old.session.title.as_deref(), Some("main, before 14:31"));
    assert_eq!(old.rows(&app.store).await.expect("it is read").len(), 4);

    answered(&session, "other", 5).await;
    let request = app.last_request();
    assert!(request.contains("You worked on after it"), "{request}");
    assert!(!request.contains("Wrote three."), "{request}");

    // What was kept for the first turn came along.
    let point = places(&session).await.points.remove(0);
    let named = point
        .since
        .files
        .iter()
        .find(|file| file.path.ends_with("a"));
    let named = named.expect("the first turn wrote it");
    let back = GoBack::files(point.at.clone()).naming(named);
    let gone = go(&session, back).await.expect("it goes back");
    assert_eq!(names(done(&gone)), [("a", false)]);
    assert_eq!(app.file("a"), None);
    session.close(CLOSE_LIMIT).await;
}

#[tokio::test]
async fn a_copied_picture_comes_back_with_the_message_the_chat_goes_back_to() {
    let app = App::new(vec![Round::text("A cat.")]).await;
    let session = app.open().await;
    let picture = Attached::bytes("copied picture", *b"\x89PNG\r\n\x1a\n").read();
    let picture = picture.expect("a picture");
    let asked = Question::new("what is this?").with_images([picture.clone()]);
    let chat = session.running().await.expect("it runs");
    let sent = chat.ask(Submit::new(asked.clone())).await;
    assert_eq!(sent.expect("it answers").refused, None);
    let saved =
        |view: &View| view.turn.is_none() && view.unsaved.rows.is_empty() && view.rows.len() == 2;
    once(&session, saved).await;

    let at = places(&session).await.points[0].at.clone();
    let gone = go(&session, GoBack::conversation(at, "main-before")).await;
    let message = gone.expect("it goes back").message.expect("a message");
    assert_eq!(message, asked);
    assert_eq!(message.attached(), [picture]);
}

/// The chat that goes on can have the files again, and the one that was set
/// aside then offers nothing that was done already.
#[tokio::test]
async fn files_that_went_back_with_the_conversation_can_be_had_again_from_either_chat() {
    for from_the_old_one in [false, true] {
        let app = App::new(two_turns()).await;
        let session = app.open().await;
        say_both(&session).await;
        let at = places(&session).await.points[1].at.clone();
        let back = GoBack::both(at, "main-before");
        let gone = go(&session, back).await.expect("it goes back");
        let undo = done(&gone).undo.clone().expect("files went back");
        goes_on(&gone);

        let new = app.open().await;
        let old = app.open_named("main-before").await;
        for chat in [&new, &old] {
            assert_eq!(places(chat).await.undo.as_ref(), Some(&undo));
        }
        let first = places(&new).await.points.remove(0);
        assert_eq!(first.since.asks_for().count(), 0, "{first:?}");
        let (this, other) = if from_the_old_one {
            (&old, &new)
        } else {
            (&new, &old)
        };
        let undone = go(this, GoBack::undoing(undo.clone())).await;
        let undone = undone.expect("it is undone");
        assert_eq!(names(done(&undone)), [("a", true), ("b", true)]);
        assert_eq!(app.file("a").as_deref(), Some("two"));
        assert_eq!(app.file("b").as_deref(), Some("three"));
        // The conversation stays back, and where the rest of it is, is said.
        let earlier = (!from_the_old_one).then_some("main-before");
        assert_eq!(undone.earlier.as_deref(), earlier);

        assert_eq!(places(other).await.undo, None);
        let twice = go(other, GoBack::undoing(undo)).await;
        assert_eq!(twice, Err(NotBack::CannotUndo));
        new.close(CLOSE_LIMIT).await;
        old.close(CLOSE_LIMIT).await;
    }
}

/// The [`SessionClosed`] of this runtime from now on.
async fn closings(app: &App) -> mpsc::UnboundedReceiver<SessionClosed> {
    #[acton_actor]
    struct Hears;
    let (heard, closings) = mpsc::unbounded_channel();
    let mut hears = app.ai.runtime().clone().new_actor::<Hears>();
    hears.act_on::<SessionClosed>(move |_, ctx| {
        let _ = heard.send(ctx.message().clone());
        Reply::ready()
    });
    hears.handle().subscribe::<SessionClosed>().await;
    hears.start().await;
    closings
}

#[tokio::test]
async fn both_go_back_to_the_first_message_and_the_model_has_nothing_to_hear() {
    let app = App::new(two_turns()).await;
    let session = app.open().await;
    say_both(&session).await;
    let at = places(&session).await.points[0].at.clone();

    let gone = go(&session, GoBack::both(at, "main-before")).await;

    let gone = gone.expect("it goes back");
    assert_eq!(names(done(&gone)), [("a", false), ("b", false)]);
    goes_on(&gone);
    assert_eq!((app.file("a"), app.file("b")), (None, None));
    let session = app.open().await;
    assert!(session.view().rows.is_empty());
    session.close(CLOSE_LIMIT).await;
}

#[tokio::test]
async fn what_cannot_go_back_says_why_and_changes_nothing() {
    let app = App::new(vec![Round::text("First.")]).await;
    let session = app.open_through(&app.store, None).await;
    let view = answered(&session, "one", 2).await;
    let [asked, answer] = &view.rows[..] else {
        panic!("a question and its answer");
    };
    let not_a_message = GoBack::conversation(answer.id.clone(), "x");
    assert_eq!(
        go(&session, not_a_message).await,
        Err(NotBack::NoSuchMessage)
    );
    let files = GoBack::files(asked.id.clone());
    assert_eq!(go(&session, files).await, Err(NotBack::NothingKept));
    let chat = session.running().await.expect("it runs");
    chat.send(Pause).await;
    let waits = chat.ask(Submit::new(Question::new("two"))).await;
    waits.expect("it answers");
    let conversation = GoBack::conversation(asked.id.clone(), "x");
    assert_eq!(go(&session, conversation).await, Err(NotBack::Waiting));
    assert_eq!(app.chats().await.len(), 1);
    session.close(CLOSE_LIMIT).await;

    // A chat that is not saved has no other conversation to go on as.
    let conversation = app.ai.conversation().build().await;
    let open = OpenSession::new(&app.ai, &conversation).ask(&app.sessions);
    let session = open.await.expect("it starts");
    let chat = session.running().await.expect("it runs");
    let submit = Submit::new(Question::new("one"));
    let asked = submit.row().clone();
    chat.ask(submit).await.expect("it answers");
    let conversation = GoBack::conversation(asked, "x");
    assert_eq!(go(&session, conversation).await, Err(NotBack::NoStore));
    session.close(CLOSE_LIMIT).await;
}

/// Passes on what a session asks. It keeps the answer back to the first
/// going back, which is done all the same.
#[acton_actor]
struct Between {
    to: Option<ActorHandle>,
    seen: usize,
    kept_back: Option<OutboundEnvelope>,
    unheard: Arc<Notify>,
}

macro_rules! passes_on {
    ($between:ident: $($message:ty),* $(,)?) => {$(
        $between.act_on::<$message>(|actor, ctx| {
            let to = actor.model.to.clone().expect("somebody behind it");
            let (asked, reply) = (ctx.message().clone(), ctx.reply_envelope());
            Reply::pending(async move {
                let answer = to.ask_with_timeout(asked, PATIENCE).await;
                reply.send(answer.expect("it answers")).await;
            })
        });
    )*};
}

macro_rules! keeps_back {
    ($between:ident: $($message:ty),* $(,)?) => {$(
        $between.mutate_on::<$message>(|actor, ctx| {
            actor.model.seen += 1;
            let first = actor.model.seen == 1;
            let to = actor.model.to.clone().expect("somebody behind it");
            let (asked, reply) = (ctx.message().clone(), ctx.reply_envelope());
            if first {
                actor.model.kept_back = Some(reply.clone());
            }
            let unheard = Arc::clone(&actor.model.unheard);
            Reply::pending(async move {
                let answer = to.ask_with_timeout(asked, PATIENCE).await;
                let answer = answer.expect("it answers");
                if first {
                    unheard.notify_one();
                } else {
                    reply.send(answer).await;
                }
            })
        });
    )*};
}

async fn between(app: &App, to: &ActorHandle) -> (ActorHandle, Arc<Notify>) {
    let unheard = Arc::new(Notify::new());
    let mut between = app.ai.runtime().clone().new_actor::<Between>();
    between.model = Between {
        to: Some(to.clone()),
        seen: 0,
        kept_back: None,
        unheard: Arc::clone(&unheard),
    };
    passes_on!(between: SaveSessionTurn, ReleaseSession, LoadConversation, LoadTurnNotes);
    passes_on!(between: KeepFilesOf, KeepTurnFiles, ListChanges, CopyKept, LetGoOfFiles);
    keeps_back!(between: PutBack, BranchSession);
    (between.start().await, unheard)
}

/// Asks the session to go back, and stops its actor once that is done and
/// nobody has heard of it.
async fn stopped_halfway(session: &Session, back: GoBack, unheard: &Notify) -> GoneBack {
    let chat = session.running().await.expect("it runs");
    let stops = async {
        timeout(PATIENCE, unheard.notified())
            .await
            .expect("in time");
        assert!(session.view().going_back);
        chat.stop().await.expect("it stops");
    };
    let asks = chat.ask_with_timeout(back, PATIENCE);
    let (went, ()) = tokio::join!(asks, stops);
    let WentBack { result } = went.expect("whoever starts again answers");
    result.expect("it was begun")
}

#[tokio::test]
async fn a_session_that_starts_again_does_not_branch_the_chat_twice() {
    let app = App::new(two_turns()).await;
    let (store, unheard) = between(&app, &app.store).await;
    let session = app.open_through(&store, Some(&app.kept)).await;
    say_both(&session).await;
    let at = places(&session).await.points[1].at.clone();

    let back = GoBack::both(at, "main-before");
    let gone = stopped_halfway(&session, back, &unheard).await;

    let (now, _) = goes_on(&gone);
    assert_eq!(names(done(&gone)), [("a", true), ("b", false)]);
    assert_eq!(app.chats().await.len(), 2);
    // What stands between them passes the release on in its own time.
    let free = async {
        while OpenChat::named("main").ask(&app.store).await.is_err() {
            tokio::task::yield_now().await;
        }
        let name = "main".to_string();
        app.store.ask(ReleaseSession { name }).await
    };
    let free = timeout(PATIENCE, free).await.expect("in time");
    free.expect("it answers");
    let session = app.open().await;
    assert_eq!(session.conversation(), &now);
    assert_eq!(questions(&session.view()), ["one"]);
    session.close(CLOSE_LIMIT).await;
}

#[tokio::test]
async fn nobody_claims_to_know_which_files_are_back_after_a_restart() {
    let app = App::new(two_turns()).await;
    let (kept, unheard) = between(&app, &app.kept).await;
    let session = app.open_through(&app.store, Some(&kept)).await;
    say_both(&session).await;
    let at = places(&session).await.points[1].at.clone();

    let back = GoBack::both(at, "main-before");
    let gone = stopped_halfway(&session, back, &unheard).await;

    assert!(matches!(gone.files, Some(FilesBack::Unknown { .. })));
    let stays = ConversationBack::Stays { why: None };
    assert_eq!(gone.conversation, Some(stays));
    assert_eq!(app.chats().await.len(), 1);
    let told = |view: &View| view.unsaved.rows.is_empty() && !noted(view).is_empty();
    let view = once(&session, told).await;
    assert!(noted(&view)[0].contains("not known"), "{:?}", noted(&view));
    assert!(!view.going_back && !view.closing);
    session.close(CLOSE_LIMIT).await;
}

/// Keeps files as `kept` does, and never answers about the second turn.
async fn silent_about_the_second(app: &App) -> ActorHandle {
    #[acton_actor]
    struct Silent {
        to: Option<ActorHandle>,
        seen: usize,
        kept_back: Option<OutboundEnvelope>,
    }
    let mut silent = app.ai.runtime().clone().new_actor::<Silent>();
    silent.model.to = Some(app.kept.clone());
    passes_on!(silent: KeepFilesOf, ListChanges, CopyKept, LetGoOfFiles);
    silent.mutate_on::<KeepTurnFiles>(|actor, ctx| {
        actor.model.seen += 1;
        let (asked, reply) = (ctx.message().clone(), ctx.reply_envelope());
        if actor.model.seen == 2 {
            actor.model.kept_back = Some(reply);
            return Reply::ready();
        }
        let to = actor.model.to.clone().expect("somebody behind it");
        Reply::pending(async move {
            let ready = to.ask(asked).await;
            reply.send(ready.expect("it answers")).await;
        })
    });
    silent.start().await
}

#[tokio::test]
async fn a_question_that_was_stopped_before_it_was_sent_can_be_gone_back_to() {
    for (nth, message, stay) in [(1, "two", vec!["one"]), (0, "one", Vec::new())] {
        let app = App::new(vec![Round::text("First."), Round::text("Again.")]).await;
        let kept = silent_about_the_second(&app).await;
        let session = app.open_through(&app.store, Some(&kept)).await;
        answered(&session, "one", 2).await;
        let chat = session.running().await.expect("it runs");
        let two = Submit::new(Question::new("two"));
        chat.ask(two).await.expect("it answers");
        let row = session.view().turn.expect("it waits for its files").row;
        chat.send(Stop { row }).await;
        let stopped = |view: &View| {
            view.turn.is_none() && view.unsaved.rows.is_empty() && view.rows.len() == 4
        };
        once(&session, stopped).await;
        assert_eq!(app.server.requests().len(), 1);

        let found = places(&session).await.points;
        assert_eq!(found.len(), 2);
        let back = GoBack::conversation(found[nth].at.clone(), "main-before");
        let gone = go(&session, back).await.expect("it goes back");

        assert_eq!(gone.message, Some(Question::new(message)));
        goes_on(&gone);
        let old = OpenChat::named("main-before").ask(&app.store).await;
        let old = old.expect("nobody has it open");
        assert_eq!(old.rows(&app.store).await.expect("it is read").len(), 4);
        let session = app.open().await;
        let view = session.view();
        assert_eq!(questions(&view), stay);
        // The model never heard of what came after, so nothing is left to say.
        assert_eq!(noted(&view), Vec::<String>::new());
        answered(&session, "again", view.rows.len() + 2).await;
        assert!(!app.last_request().contains("two"));
        session.close(CLOSE_LIMIT).await;
    }
}
