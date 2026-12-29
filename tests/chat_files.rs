//! What is kept of a conversation goes when its session is deleted, and
//! nothing else does.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use acton_ai::input::{
    KeepTyped, OpenTyped, ReadUnsent, TypedErrorKind, TypedMessages, TypedRemoved, UnsentErrorKind,
};
use acton_ai::kept_files::{KeptFiles, KeptFilesConfig, KeptFilesRemoved};
use acton_ai::memory::{
    ClaimSession, CreateSession, DeleteSession, InitMemoryStore, MemoryStore, PersistenceConfig,
    PersistenceError, SessionClaim,
};
use acton_ai::prelude::*;
use acton_ai::record::{ChatFiles, RecordsErrorKind, RecordsRemoved, RecordsRemover, TurnRecords};
use acton_ai::secrets::SecretSource;
use tokio::sync::mpsc;

/// A folder with a session database, and what is kept beside it.
struct Place {
    folder: tempfile::TempDir,
    files: ChatFiles,
}

impl Place {
    fn new() -> Self {
        let folder = tempfile::tempdir().expect("a folder");
        let files = ChatFiles::beside(database(folder.path()));
        Self { folder, files }
    }

    /// Something of each kind for `chat`, as the actors write it. The runs
    /// of `turn` are there twice: as they lie now, and as before 0.44.
    fn keep(&self, chat: &ConversationId, turn: &TurnId) {
        let (chat, turn) = (chat.to_string(), &turn.to_string());
        let ChatFiles {
            turns,
            runs,
            kept_files,
            typed,
            ..
        } = &self.files;
        let record = format!("{turn}.json");
        let run = Path::new("again_01").join("records").join("0001.json");
        let kept = kept_files.join(&chat);
        let began = format!("{{\"what\":\"began\",\"turn\":\"{turn}\"}}\n");
        for (file, text) in [
            (turns.join(&chat).join(record), "{}"),
            (runs.join(&chat).join(turn).join(&run), "{}"),
            (runs.join(turn).join(&run), "{}"),
            (kept.join("changes.jsonl"), &began),
            (kept.join("of.json"), "{}"),
            (kept.join("contents").join("0a1b"), "it was this"),
            (typed.join(format!("{chat}.txt")), "typed\n"),
            (typed.join(format!("{chat}.unsent.json")), "{}"),
            // What a program that ended while it wrote those left.
            (typed.join(format!("{chat}.unsent.json.partial")), "{"),
        ] {
            std::fs::create_dir_all(file.parent().expect("a folder")).expect("a folder");
            std::fs::write(file, text).expect("written");
        }
    }

    /// Every file and folder that is kept, with the text of the files. The
    /// lock of a folder that is open is no part of it.
    fn all(&self) -> BTreeMap<PathBuf, Option<String>> {
        let mut found = BTreeMap::new();
        let mut folders: Vec<_> = self.files.all().map(Path::to_path_buf).into();
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
                let path = entry.path();
                let name = path.strip_prefix(self.folder.path()).expect("inside");
                if path.is_dir() {
                    found.insert(name.to_path_buf(), None);
                    folders.push(path);
                } else if !path.ends_with("open.lock") {
                    let text = std::fs::read_to_string(&path).expect("readable");
                    found.insert(name.to_path_buf(), Some(text));
                }
            }
        }
        found
    }

    /// Those that belong to `chat` or to its `turn`.
    fn of(&self, Chat { id, turn }: &Chat) -> Vec<PathBuf> {
        let (chat, turn) = (id.to_string(), &turn.to_string());
        let mut all: Vec<_> = self.all().into_keys().collect();
        all.retain(|path| {
            let path = path.to_string_lossy();
            path.contains(&chat) || path.contains(turn)
        });
        all
    }
}

fn database(folder: &Path) -> PathBuf {
    folder.join("sessions.db")
}

async fn store_in(runtime: &mut ActorRuntime, place: &Place) -> ActorHandle {
    let store = MemoryStore::spawn(runtime).await;
    let config = PersistenceConfig::new(database(place.folder.path()).to_string_lossy());
    let ready = store.ask(InitMemoryStore { config }).await;
    ready.expect("answered").result.expect("the store opens");
    store
}

/// A session with one turn.
struct Chat {
    id: ConversationId,
    turn: TurnId,
}

/// Two sessions, `gone` and `stays`, and something of each kind for both.
async fn two_chats(store: &ActorHandle, place: &Place) -> [Chat; 2] {
    let new = || Chat {
        id: ConversationId::new(),
        turn: TurnId::new(),
    };
    let chats = [new(), new()];
    for (chat, name) in chats.iter().zip(["gone", "stays"]) {
        let mut create = CreateSession::named(name, AgentId::new());
        create.conversation = Some(chat.id.clone());
        let created = store.ask(create).await.expect("answered");
        created.result.expect("created");
        place.keep(&chat.id, &chat.turn);
    }
    chats
}

async fn delete(store: &ActorHandle, name: &str) -> Result<(), PersistenceError> {
    let name = name.to_string();
    let deleted = store.ask(DeleteSession { name }).await.expect("answered");
    deleted.result.map(|_| ())
}

/// Hears what is said of removals.
#[acton_actor]
struct Hears {
    records: Option<mpsc::UnboundedSender<RecordsRemoved>>,
    others: Option<mpsc::UnboundedSender<bool>>,
}

struct Heard {
    records: mpsc::UnboundedReceiver<RecordsRemoved>,
    /// Whether each of the other actors could remove its files.
    others: mpsc::UnboundedReceiver<bool>,
}

async fn hears(runtime: &mut ActorRuntime) -> Heard {
    let (tell, records) = mpsc::unbounded_channel();
    let (tell_others, others) = mpsc::unbounded_channel();
    let mut hears = runtime.new_actor::<Hears>();
    hears.model.records = Some(tell);
    hears.model.others = Some(tell_others);
    hears.act_on_sync::<RecordsRemoved>(|actor, ctx| {
        let tell = actor.model.records.as_ref().expect("set");
        let _ = tell.send(ctx.message().clone());
    });
    hears.act_on_sync::<KeptFilesRemoved>(|actor, ctx| {
        let tell = actor.model.others.as_ref().expect("set");
        let _ = tell.send(ctx.message().result.is_ok());
    });
    hears.act_on_sync::<TypedRemoved>(|actor, ctx| {
        let tell = actor.model.others.as_ref().expect("set");
        let _ = tell.send(ctx.message().result == Ok(true));
    });
    let handle = hears.handle();
    handle.subscribe::<RecordsRemoved>().await;
    handle.subscribe::<KeptFilesRemoved>().await;
    handle.subscribe::<TypedRemoved>().await;
    hears.start().await;
    Heard { records, others }
}

/// The next of them, before the test would hang.
async fn next<T>(of: &mut mpsc::UnboundedReceiver<T>) -> T {
    let heard = tokio::time::timeout(Duration::from_secs(30), of.recv()).await;
    heard.expect("in time").expect("told")
}

/// A program whose sessions are beside its engine has an actor for each
/// kind of file. One that keeps them in a runtime of their own has the
/// remover. Both leave the same.
#[tokio::test(flavor = "multi_thread")]
async fn the_actors_and_the_remover_alone_leave_the_same_behind() {
    let place = Place::new();
    let ai = ActonAI::builder()
        .app_name("chat-files")
        .ollama("none")
        .launch()
        .await
        .expect("it launches");
    let mut runtime = ai.runtime().clone();
    let store = store_in(&mut runtime, &place).await;
    let [gone, stays] = two_chats(&store, &place).await;
    let before = place.of(&stays);
    let mut heard = hears(&mut runtime).await;
    TurnRecords::start(&ai, place.files.records()).await;
    KeptFiles::start(&runtime, KeptFilesConfig::new(&place.files.kept_files)).await;
    let secrets = SecretSource::default();
    TypedMessages::start(&runtime, &place.files.typed, secrets).await;

    delete(&store, "gone").await.expect("deleted");

    let said = next(&mut heard.records).await;
    assert_eq!((said.runs, said.result, said.left), (2, Ok(1), Vec::new()));
    assert!(next(&mut heard.others).await && next(&mut heard.others).await);
    ai.shutdown().await.expect("a clean shutdown");
    let left_by_the_actors = place.of(&gone);
    assert_eq!(place.of(&stays), before);

    let place = Place::new();
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = store_in(&mut runtime, &place).await;
    let [gone, stays] = two_chats(&store, &place).await;
    let before = place.of(&stays).len();
    let mut heard = hears(&mut runtime).await;
    RecordsRemover::start(&runtime, place.files.to_remove()).await;

    delete(&store, "gone").await.expect("deleted");

    let said = next(&mut heard.records).await;
    assert_eq!((said.runs, said.kept_files, said.typed), (2, 1, true));
    assert_eq!((said.result, said.left), (Ok(1), Vec::new()));
    runtime.shutdown_all().await.expect("a clean shutdown");
    assert_eq!(place.of(&gone), left_by_the_actors);
    assert_eq!(left_by_the_actors, Vec::<PathBuf>::new());
    assert_eq!(place.of(&stays).len(), before);
}

/// The store refuses to delete a session that is open in another program,
/// and nothing of it goes.
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_deletion_leaves_every_file() {
    let place = Place::new();
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = store_in(&mut runtime, &place).await;
    two_chats(&store, &place).await;
    RecordsRemover::start(&runtime, place.files.to_remove()).await;
    let secrets = SecretSource::default();
    TypedMessages::start(&runtime, &place.files.typed, secrets).await;
    let before = place.all();
    // Another store on the same database stands for another program.
    let (_other, mut elsewhere) = ActorHost::launch().await.expect("the actors start");
    let theirs = store_in(&mut elsewhere, &place).await;
    let name = "gone".to_string();
    let claimed = theirs.ask(ClaimSession { name }).await.expect("answered");
    assert_eq!(claimed.result, Ok(SessionClaim::Held));

    let refused = delete(&store, "gone").await.expect_err("it is open");

    assert!(refused.is_session_open_elsewhere(), "{refused}");
    // A stop waits for what was asked of the actors before it.
    runtime.shutdown_all().await.expect("a clean shutdown");
    assert_eq!(place.all(), before);
    elsewhere.shutdown_all().await.expect("a clean shutdown");
}

/// Everything that is left is named, also the runs from before 0.44, which
/// nothing can find once the turn's record is gone.
#[tokio::test]
async fn all_that_is_left_is_named() {
    let place = Place::new();
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = store_in(&mut runtime, &place).await;
    let [gone, _] = two_chats(&store, &place).await;
    let mut heard = hears(&mut runtime).await;
    RecordsRemover::start(&runtime, place.files.to_remove()).await;
    // Somebody's own file among the runs keeps the folder there.
    let old_runs = place.files.runs.join(gone.turn.to_string());
    std::fs::write(old_runs.join("notes.txt"), "mine").expect("written");
    let typed = place.files.typed.join(format!("{}.txt", gone.id));
    std::fs::remove_file(&typed).expect("removed");
    std::fs::create_dir(&typed).expect("a folder in its place");
    let unsent = place.files.typed.join(format!("{}.unsent.json", gone.id));
    std::fs::remove_file(&unsent).expect("removed");
    std::fs::create_dir(&unsent).expect("a folder in its place");

    delete(&store, "gone").await.expect("deleted");

    let said = next(&mut heard.records).await;
    // The half-written file did go.
    assert_eq!((said.runs, said.kept_files, said.typed), (1, 1, true));
    let left: Vec<_> = said.left.iter().map(|left| &left.kind).collect();
    assert!(
        matches!(
            left.as_slice(),
            [
                RecordsErrorKind::NotRemoved { folder: one, .. },
                RecordsErrorKind::NotRemoved { folder: two, .. },
                RecordsErrorKind::NotRemoved { folder: three, .. },
            ] if *one == old_runs && *two == typed && *three == unsent
        ),
        "{left:?}"
    );
    assert_eq!(said.result.expect_err("something is left"), said.left[0]);
    // The rest went all the same.
    assert!(!place.files.turns.join(gone.id.to_string()).exists());
    assert!(old_runs.join("notes.txt").exists());
    runtime.shutdown_all().await.expect("a clean shutdown");
}

/// A link in the place of what is kept leads to something else, which is
/// not ours to remove.
#[cfg(unix)]
#[tokio::test]
async fn what_a_link_leads_to_is_left() {
    let place = Place::new();
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = store_in(&mut runtime, &place).await;
    let [gone, _] = two_chats(&store, &place).await;
    let mut heard = hears(&mut runtime).await;
    RecordsRemover::start(&runtime, place.files.to_remove()).await;
    let elsewhere = tempfile::tempdir().expect("a folder");
    let ChatFiles {
        turns,
        runs,
        kept_files,
        typed,
        ..
    } = &place.files;
    let chat = gone.id.to_string();
    // What was there is moved elsewhere, and a link leads to it.
    let links = [
        turns.join(&chat),
        runs.join(&chat),
        kept_files.join(&chat),
        typed.join(format!("{chat}.txt")),
        typed.join(format!("{chat}.unsent.json")),
    ];
    for (at, link) in links.iter().enumerate() {
        let moved = elsewhere.path().join(at.to_string());
        std::fs::rename(link, &moved).expect("moved");
        std::os::unix::fs::symlink(&moved, link).expect("a link");
    }

    delete(&store, "gone").await.expect("deleted");

    let said = next(&mut heard.records).await;
    let left: Vec<_> = said
        .left
        .iter()
        .map(|left| match &left.kind {
            RecordsErrorKind::NotRemoved { folder, .. } => folder.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(left, links);
    runtime.shutdown_all().await.expect("a clean shutdown");
    for (at, link) in links.iter().enumerate() {
        assert!(link.is_symlink(), "{}", link.display());
        assert!(elsewhere.path().join(at.to_string()).exists());
    }
    let turn = gone.turn.to_string();
    let there = |path: &str| elsewhere.path().join(path).exists();
    assert!(there(&format!("0/{turn}.json")));
    assert!(there(&format!("1/{turn}/again_01/records/0001.json")));
    assert!(there("2/changes.jsonl") && there("2/contents/0a1b"));
    let text = std::fs::read_to_string(elsewhere.path().join("3"));
    assert_eq!(text.expect("readable"), "typed\n");
}

/// A message that was on its way when the session was deleted does not
/// bring the file back.
#[tokio::test]
async fn nothing_is_typed_in_a_deleted_conversation() {
    let place = Place::new();
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = store_in(&mut runtime, &place).await;
    let [gone, stays] = two_chats(&store, &place).await;
    let mut heard = hears(&mut runtime).await;
    let secrets = SecretSource::default();
    let typed = TypedMessages::start(&runtime, &place.files.typed, secrets).await;

    delete(&store, "gone").await.expect("deleted");
    assert!(next(&mut heard.others).await);

    let late = typed.ask(KeepTyped::new(gone.id.clone(), "late")).await;
    let refused = late.expect("answered").result.expect_err("it is gone");
    assert_eq!(refused.kind, TypedErrorKind::Deleted);
    let again = typed.ask(OpenTyped::new(gone.id.clone())).await;
    assert!(again.expect("answered").result.is_err());
    let unsent = typed.ask(ReadUnsent::new(gone.id.clone())).await;
    let refused = unsent.expect("answered").result.expect_err("it is gone");
    assert_eq!(refused.kind, UnsentErrorKind::Deleted);
    let typed_folder = place.files.typed.strip_prefix(place.folder.path());
    let typed_folder = typed_folder.expect("inside");
    assert!(!place
        .of(&gone)
        .iter()
        .any(|path| path.starts_with(typed_folder)));
    let kept = typed.ask(KeepTyped::new(stays.id, "more")).await;
    assert_eq!(kept.expect("answered").result, Ok(()));
    runtime.shutdown_all().await.expect("a clean shutdown");
}
