use super::*;
use crate::input::{KeepTyped, TypedMessages, TypedRemoved};
use crate::memory::SessionDeleted;
use crate::secrets::Secrets;

const KEY: &str = "sk-live-0123456789";

/// A keeper in a runtime of its own, as another program would have.
async fn keeper(folder: &Path) -> (ActorRuntime, ActorHandle) {
    let runtime = ActonApp::launch_async().await;
    let secrets = Secrets::new([KEY]).into();
    let keeper = TypedMessages::start(&runtime, folder, secrets).await;
    (runtime, keeper)
}

async fn kept(keeper: &ActorHandle, place: impl Into<UnsentIn>, unsent: Unsent) -> NotWritten {
    let kept = keeper.ask(KeepUnsent::new(place, unsent)).await;
    kept.expect("an answer").result.expect("it is kept")
}

async fn back(keeper: &ActorHandle, place: impl Into<UnsentIn>) -> Option<SavedUnsent> {
    let read = keeper.ask(ReadUnsent::new(place)).await;
    read.expect("an answer").result.expect("readable")
}

async fn text(keeper: &ActorHandle, place: impl Into<UnsentIn>) -> Option<String> {
    back(keeper, place).await.map(|saved| saved.unsent.text)
}

async fn taken(keeper: &ActorHandle) -> NewChat {
    let taken = keeper.ask(TakeNewChat::new()).await.expect("an answer");
    taken.result.expect("a place")
}

fn left(taken: &NewChat) -> Option<&str> {
    taken.found.as_ref().map(|saved| saved.unsent.text.as_str())
}

fn deleted_session(conversation: &ConversationId) -> SessionDeleted {
    SessionDeleted {
        name: "a chat".to_string(),
        conversation: conversation.clone(),
    }
}

/// Every file in `folder` that is not a lock.
fn files(folder: &Path) -> Vec<String> {
    let entries = std::fs::read_dir(folder).expect("a folder");
    let names = entries.map(|entry| entry.expect("an entry").file_name());
    names
        .map(|name| name.into_string().expect("a name"))
        .filter(|name| !name.ends_with(".open") && name != "new.lock")
        .collect()
}

#[tokio::test]
async fn everything_in_the_box_comes_back() {
    let folder = tempfile::tempdir().expect("a folder");
    let conversation = ConversationId::new();
    let mut unsent = Unsent::new("  look at 'a b.png' and @src/lib.rs\n");
    unsent.dropped = vec![
        DroppedPicture::new(Some(10), "'a b.png'"),
        DroppedPicture::new(None, "/tmp/c.png"),
    ];
    unsent.names = vec!["src/lib.rs".to_string()];
    unsent.folder = Some("/home/me/project".into());
    unsent.pictures = vec![
        Image::from_bytes("image/png", b"picture").with_name("shot.png"),
        Image::from_url("https://example.com/a.png"),
    ];
    let (mut runtime, typed) = keeper(folder.path()).await;
    assert_eq!(back(&typed, conversation.clone()).await, None);
    let lost = kept(&typed, conversation.clone(), unsent.clone()).await;
    assert!(lost.is_nothing());
    runtime.shutdown_all().await.expect("it shuts down");

    let (mut runtime, typed) = keeper(folder.path()).await;
    let saved = back(&typed, conversation.clone()).await.expect("words");
    assert_eq!(saved.unsent, unsent);
    assert!(saved.lost.is_nothing());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let file = file_in(folder.path(), &conversation.clone().into());
        let mode = std::fs::metadata(file).expect("there").permissions();
        assert_eq!(mode.mode() & 0o777, 0o600);
    }
    // What was sent since leaves nothing.
    kept(&typed, conversation.clone(), Unsent::new(" \n")).await;
    assert_eq!(back(&typed, conversation).await, None);
    assert!(files(folder.path()).is_empty());
    runtime.shutdown_all().await.expect("it shuts down");
}

#[tokio::test]
async fn the_newest_words_win_and_everyone_is_answered() {
    let folder = tempfile::tempdir().expect("a folder");
    let conversation = ConversationId::new();
    let (mut runtime, typed) = keeper(folder.path()).await;
    let all = (0..40).map(|n| kept(&typed, conversation.clone(), Unsent::new(format!("{n}"))));
    futures::future::join_all(all).await;
    assert_eq!(text(&typed, conversation).await.as_deref(), Some("39"));
    runtime.shutdown_all().await.expect("it shuts down");
}

#[tokio::test]
async fn what_arrives_before_the_actor_stops_is_written() {
    let folder = tempfile::tempdir().expect("a folder");
    let chats: Vec<_> = (0..8).map(|_| ConversationId::new()).collect();
    let (mut runtime, typed) = keeper(folder.path()).await;
    let new = taken(&typed).await.id;
    for round in 0..5 {
        for chat in &chats {
            let words = Unsent::new(format!("{round}"));
            typed.send(KeepUnsent::new(chat.clone(), words)).await;
        }
    }
    typed
        .send(KeepUnsent::new(new, Unsent::new("a new chat")))
        .await;
    typed.stop().await.expect("it stops");
    runtime.shutdown_all().await.expect("it shuts down");

    let (mut runtime, typed) = keeper(folder.path()).await;
    for chat in chats {
        assert_eq!(text(&typed, chat).await.as_deref(), Some("4"));
    }
    assert_eq!(left(&taken(&typed).await), Some("a new chat"));
    runtime.shutdown_all().await.expect("it shuts down");
}

#[tokio::test]
async fn a_known_key_does_not_reach_the_disk() {
    let folder = tempfile::tempdir().expect("a folder");
    let conversation = ConversationId::new();
    let before = format!("key {KEY}, see ");
    let mut unsent = Unsent::new(format!("{before}a.png"));
    unsent.dropped = vec![DroppedPicture::new(
        Some(before.len()),
        format!("/{KEY}/a.png"),
    )];
    unsent.names = vec![KEY.to_string()];
    unsent.folder = Some(format!("/home/{KEY}").into());
    unsent.pictures = vec![Image::from_url(format!("https://example.com/?k={KEY}")).with_name(KEY)];
    let (mut runtime, typed) = keeper(folder.path()).await;

    assert!(kept(&typed, conversation.clone(), unsent).await.keys);

    let file = file_in(folder.path(), &conversation.clone().into());
    let body = std::fs::read_to_string(file).expect("readable");
    assert!(!body.contains(KEY), "{body}");
    let saved = back(&typed, conversation).await.expect("words");
    assert!(saved.lost.keys);
    assert_eq!(saved.unsent.text, "key [redacted], see a.png");
    assert_eq!(saved.unsent.folder, None);
    let at = saved.unsent.dropped[0].at.expect("a place");
    assert_eq!(&saved.unsent.text[at..], "a.png");
    runtime.shutdown_all().await.expect("it shuts down");
}

#[tokio::test]
async fn a_picture_without_room_is_named() {
    let folder = tempfile::tempdir().expect("a folder");
    let conversation = ConversationId::new();
    let picture = |size, name: &str| Image::from_bytes("image/png", &vec![7; size]).with_name(name);
    let mut unsent = Unsent::new("");
    unsent.pictures = vec![
        picture(UNSENT_PICTURE_BYTES - 30, "one"),
        picture(60, "two"),
        picture(3, "three"),
    ];
    let (mut runtime, typed) = keeper(folder.path()).await;
    let lost = kept(&typed, conversation.clone(), unsent).await;
    assert_eq!(lost.pictures, ["two"]);
    let saved = back(&typed, conversation).await.expect("words");
    assert_eq!(saved.lost, lost);
    let names = saved.unsent.pictures.iter().map(|one| one.name.as_deref());
    assert_eq!(names.collect::<Vec<_>>(), [Some("one"), Some("three")]);
    runtime.shutdown_all().await.expect("it shuts down");
}

/// A program can end after it wrote the new file and before that took the
/// old one's place.
#[tokio::test]
async fn a_crash_between_the_two_steps_leaves_the_words_before() {
    let folder = tempfile::tempdir().expect("a folder");
    let (one, two) = (ConversationId::new(), ConversationId::new());
    let (mut runtime, typed) = keeper(folder.path()).await;
    kept(&typed, one.clone(), Unsent::new("before")).await;
    let partial = |of: &ConversationId| {
        let [_, partial] = files_of(folder.path(), of);
        partial
    };
    std::fs::write(partial(&one), "{\"version\":1,\"text\":\"hal").expect("written");
    std::fs::write(partial(&two), "{\"version\":1,\"text\":\"hal").expect("written");

    assert_eq!(text(&typed, one.clone()).await.as_deref(), Some("before"));
    assert_eq!(text(&typed, two.clone()).await, None);
    let listed = typed.ask(ListUnsent::new()).await.expect("an answer");
    assert_eq!(listed.result, Ok(vec![one.clone()]));

    // The next words are written all the same, and nothing half is left.
    kept(&typed, one.clone(), Unsent::new("after")).await;
    kept(&typed, two, Unsent::default()).await;
    assert_eq!(text(&typed, one.clone()).await.as_deref(), Some("after"));
    assert_eq!(files(folder.path()), [format!("{one}{UNSENT}")]);
    runtime.shutdown_all().await.expect("it shuts down");
}

/// A file made by a newer version, with a layout this one can't know.
#[tokio::test]
async fn a_newer_versions_file_is_left_alone() {
    let folder = tempfile::tempdir().expect("a folder");
    let conversation = ConversationId::new();
    let newer = "{\"version\":2,\"words\":[]}";
    let file = file_in(folder.path(), &conversation.clone().into());
    let new_chat = new_chat_file(folder.path(), &NewChatId::new());
    std::fs::write(&file, newer).expect("written");
    std::fs::write(&new_chat, newer).expect("written");
    let (mut runtime, typed) = keeper(folder.path()).await;
    let expected = UnsentErrorKind::Newer { file: file.clone() };

    for unsent in [Unsent::new("mine"), Unsent::default()] {
        let kept = typed.ask(KeepUnsent::new(conversation.clone(), unsent));
        let error = kept.await.expect("an answer").result.expect_err("newer");
        assert_eq!(error.kind, expected);
    }
    let read = typed.ask(ReadUnsent::new(conversation)).await;
    let error = read.expect("an answer").result.expect_err("newer");
    assert_eq!(error.kind, expected);
    assert_eq!(left(&taken(&typed).await), None);
    for file in [file, new_chat] {
        assert_eq!(std::fs::read_to_string(file).expect("there"), newer);
    }
    runtime.shutdown_all().await.expect("it shuts down");
}

/// Two runtimes share nothing but the folder, as two programs do: a lock on
/// a file is held by the opened file, not by the process.
#[tokio::test]
async fn of_two_that_ask_at_the_same_moment_one_gets_the_words() {
    let folder = tempfile::tempdir().expect("a folder");
    for round in 0..20 {
        let (mut first, typed) = keeper(folder.path()).await;
        let id = taken(&typed).await.id;
        let words = format!("round {round}");
        kept(&typed, id.clone(), Unsent::new(&words)).await;

        let (mut second, other) = keeper(folder.path()).await;
        // Not while the window that wrote them is open.
        assert_eq!(left(&taken(&other).await), None);
        first.shutdown_all().await.expect("it shuts down");

        let (mut third, another) = keeper(folder.path()).await;
        let (one, two, three) = tokio::join!(taken(&other), taken(&another), taken(&other));
        let got: Vec<_> = [&one, &two, &three].into_iter().filter_map(left).collect();
        assert_eq!(got, [words.as_str()]);
        assert!(one.id != two.id && two.id != three.id && one.id != three.id);

        // Sent, so nothing is left for the next round.
        for chat in [one, two, three] {
            let theirs = if chat.id == id && left(&chat).is_some() {
                [&other, &another]
            } else {
                continue;
            };
            for keeper in theirs {
                let sent = KeepUnsent::new(id.clone(), Unsent::default());
                let _ = keeper.ask(sent).await.expect("an answer");
            }
        }
        second.shutdown_all().await.expect("it shuts down");
        third.shutdown_all().await.expect("it shuts down");
        assert!(files(folder.path()).is_empty());
    }
    // Nor do the locks pile up.
    let (mut runtime, typed) = keeper(folder.path()).await;
    taken(&typed).await;
    let all = std::fs::read_dir(folder.path()).expect("a folder").count();
    assert_eq!(all, 2, "the folder's lock, and that of the one taken");
    runtime.shutdown_all().await.expect("it shuts down");
}

#[tokio::test]
async fn a_place_given_back_is_for_the_next_one() {
    let folder = tempfile::tempdir().expect("a folder");
    let (mut runtime, typed) = keeper(folder.path()).await;
    let id = taken(&typed).await.id;
    typed
        .send(KeepUnsent::new(id.clone(), Unsent::new("half a thought")))
        .await;
    typed.send(LeaveNewChat::new(id.clone())).await;
    let late = typed.ask(KeepUnsent::new(id.clone(), Unsent::new("late")));
    let error = late.await.expect("an answer").result.expect_err("not ours");
    assert_eq!(error.kind, UnsentErrorKind::NotTaken);

    let next = taken(&typed).await;
    assert_eq!((&next.id, left(&next)), (&id, Some("half a thought")));
    // Still on the disk, for a program that ends before it kept anything.
    assert_eq!(text(&typed, id).await.as_deref(), Some("half a thought"));
    runtime.shutdown_all().await.expect("it shuts down");
}

#[tokio::test]
async fn a_deletion_wins_over_words_that_wait() {
    let folder = tempfile::tempdir().expect("a folder");
    let (gone, stays) = (ConversationId::new(), ConversationId::new());
    let (mut runtime, typed) = keeper(folder.path()).await;
    let mut witness = runtime.new_actor::<Witness>();
    witness.mutate_on_sync::<TypedRemoved>(|actor, ctx| {
        actor.model.removed.push(ctx.message().clone());
    });
    witness.act_on::<Seen>(|actor, ctx| {
        let (seen, asker) = (AllSeen(actor.model.removed.clone()), ctx.reply_envelope());
        Reply::pending(async move { asker.send(seen).await })
    });
    witness.handle().subscribe::<TypedRemoved>().await;
    let witness = witness.start().await;

    kept(&typed, gone.clone(), Unsent::new("on the disk")).await;
    kept(&typed, stays.clone(), Unsent::new("mine")).await;
    let [_, partial] = files_of(folder.path(), &gone);
    std::fs::write(partial, "half").expect("written");
    // The deletion is in the mailbox before the actor can write.
    let waits = typed.ask(KeepUnsent::new(gone.clone(), Unsent::new("waits")));
    let deleted = async {
        tokio::task::yield_now().await;
        typed.send(deleted_session(&gone)).await;
    };
    let (answer, ()) = tokio::join!(waits, deleted);
    // Written just before the deletion, or never: gone either way.
    if let Err(error) = answer.expect("an answer").result {
        assert_eq!(error.kind, UnsentErrorKind::Deleted);
    }
    let late = typed.ask(KeepUnsent::new(gone.clone(), Unsent::new("late")));
    let error = late.await.expect("an answer").result.expect_err("deleted");
    assert_eq!(error.kind, UnsentErrorKind::Deleted);
    let read = typed.ask(ReadUnsent::new(gone.clone())).await;
    read.expect("an answer").result.expect_err("deleted");

    assert_eq!(files(folder.path()), [format!("{stays}{UNSENT}")]);
    // Said to be removed though nothing was ever sent in it.
    let removed = loop {
        let seen = witness.ask(Seen).await.expect("an answer").0;
        if let [removed] = seen.as_slice() {
            break removed.clone();
        }
        tokio::task::yield_now().await;
    };
    assert_eq!((removed.conversation, removed.result), (gone, Ok(true)));
    runtime.shutdown_all().await.expect("it shuts down");
}

/// The same, with the write surely still ahead.
#[cfg(unix)]
#[tokio::test]
async fn deleted_words_never_reach_the_disk() {
    let folder = tempfile::tempdir().expect("a folder");
    let (gone, busy) = (ConversationId::new(), ConversationId::new());
    let (mut runtime, typed) = keeper(folder.path()).await;
    // Writing into a pipe that nobody reads keeps the actor busy.
    let pipe = folder.path().join(format!("{busy}.txt"));
    let mode = nix::sys::stat::Mode::S_IRUSR | nix::sys::stat::Mode::S_IWUSR;
    nix::unistd::mkfifo(&pipe, mode).expect("a pipe");
    typed.send(KeepTyped::new(busy, "typed")).await;
    let waits = typed.ask(KeepUnsent::new(gone.clone(), Unsent::new("waits")));
    let (answer, reader) = tokio::join!(waits, async {
        typed.send(deleted_session(&gone)).await;
        let reader = pipe.clone();
        tokio::task::spawn_blocking(move || std::fs::read(reader)).await
    });
    reader.expect("a reader").expect("the pipe is read");
    let error = answer.expect("an answer").result.expect_err("deleted");
    assert_eq!(error.kind, UnsentErrorKind::Deleted);
    // By now the write had its turn, and found nothing to do.
    let read = typed.ask(ReadUnsent::new(gone)).await;
    read.expect("an answer").result.expect_err("deleted");
    std::fs::remove_file(pipe).expect("removed");
    assert_eq!(files(folder.path()), Vec::<String>::new());
    runtime.shutdown_all().await.expect("it shuts down");
}

#[acton_actor]
struct Witness {
    removed: Vec<TypedRemoved>,
}

#[acton_message]
struct Seen;

#[acton_message]
struct AllSeen(Vec<TypedRemoved>);

impl Request for Seen {
    type Response = AllSeen;
}
