//! The messages a person typed in a conversation, kept so that they come
//! back when it is opened again.

use std::collections::HashSet;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use acton_reactive::prelude::*;

use super::unsent;
use crate::memory::SessionDeleted;
use crate::owner_only;
use crate::secrets::{SecretSource, Secrets};
use crate::tell;
use crate::types::ConversationId;

/// How many typed messages come back when a conversation is opened. The
/// file keeps the older ones too.
pub const TYPED_BROUGHT_BACK: usize = 1000;

/// How a line break inside a message is written, because the file has one
/// message on each line.
const LINE_BREAK: &str = "<\\n>";

// -- What is asked ---------------------------------------------------------

/// Asks for what was typed in a conversation, and makes its file ready for
/// more. Answered with [`TypedOpened`].
///
/// A conversation with no messages of its own yet begins with the first of
/// these that has any: what was typed in the conversation it
/// [went on from](Self::went_on_from), the file it is
/// [starting with](Self::starting_with), and what was
/// [sent before](Self::sent_before).
#[acton_message]
#[non_exhaustive]
pub struct OpenTyped {
    /// The conversation.
    pub conversation: ConversationId,
    /// A file to begin with a copy of when the conversation has none yet.
    /// It is only read. One that is not there is nothing to begin with.
    pub starting_with: Option<PathBuf>,
    /// The conversation this one went on from.
    pub went_on_from: Option<ConversationId>,
    /// What the person is known to have sent in it, the oldest first.
    pub sent_before: Vec<String>,
}

impl OpenTyped {
    /// What was typed in `conversation`.
    #[must_use]
    pub const fn new(conversation: ConversationId) -> Self {
        Self {
            conversation,
            starting_with: None,
            went_on_from: None,
            sent_before: Vec::new(),
        }
    }

    /// Begins with a copy of what was typed in `conversation`, when this one
    /// goes on from there under a new ID, as after going back.
    #[must_use]
    pub fn went_on_from(mut self, conversation: ConversationId) -> Self {
        self.went_on_from = Some(conversation);
        self
    }

    /// Begins with `messages`, the oldest first, such as those that
    /// [`sent_in`](super::sent_in) finds in a saved chat. For a chat from
    /// before what is typed was kept.
    #[must_use]
    pub fn sent_before(mut self, messages: impl IntoIterator<Item = String>) -> Self {
        self.sent_before = messages.into_iter().collect();
        self
    }

    /// Begins with a copy of `file` when the conversation has no messages
    /// of its own yet: for a program that kept them elsewhere before. It
    /// has one message on each line, with a line break inside a message
    /// written as `<\n>`.
    #[must_use]
    pub fn starting_with(mut self, file: impl Into<PathBuf>) -> Self {
        self.starting_with = Some(file.into());
        self
    }
}

/// The person typed this and sent it. Tell it to keep the message; ask it
/// to know what became of that, in a [`TypedKept`].
///
/// Say it for everything that the Up key should bring back, a command for
/// the front end as much as a message for the model.
#[acton_message]
#[non_exhaustive]
pub struct KeepTyped {
    /// The conversation it was typed in.
    pub conversation: ConversationId,
    /// What was typed.
    pub text: String,
}

impl KeepTyped {
    /// Keeps `text`, which was typed in `conversation`.
    #[must_use]
    pub fn new(conversation: ConversationId, text: impl Into<String>) -> Self {
        Self {
            conversation,
            text: text.into(),
        }
    }
}

/// Asks for what was typed in several conversations, to search in it.
/// Nothing is made or changed. Answered with [`TypedRead`].
#[acton_message]
#[non_exhaustive]
pub struct ReadTyped {
    /// The conversations.
    pub conversations: Vec<ConversationId>,
}

impl ReadTyped {
    /// What was typed in each of `conversations`.
    #[must_use]
    pub const fn new(conversations: Vec<ConversationId>) -> Self {
        Self { conversations }
    }
}

impl Request for ReadTyped {
    type Response = TypedRead;
}

impl Request for OpenTyped {
    type Response = TypedOpened;
}

impl Request for KeepTyped {
    type Response = TypedKept;
}

// -- What is answered ------------------------------------------------------

/// Answers an [`OpenTyped`].
#[acton_message]
#[non_exhaustive]
pub struct TypedOpened {
    /// The conversation.
    pub conversation: ConversationId,
    /// What was typed in it, the oldest first: the last
    /// [`TYPED_BROUGHT_BACK`]. Or why its file cannot be used, and then
    /// what is typed now would not be kept.
    pub result: Result<Vec<String>, TypedError>,
}

/// Answers a [`ReadTyped`].
#[acton_message]
#[non_exhaustive]
pub struct TypedRead {
    /// The conversations in the order they were asked for, each with the
    /// last [`TYPED_BROUGHT_BACK`] messages, the oldest first. One that has
    /// none, or whose file cannot be read, is left out.
    pub typed: Vec<(ConversationId, Vec<String>)>,
}

/// Answers a [`KeepTyped`].
#[acton_message]
#[non_exhaustive]
pub struct TypedKept {
    /// The conversation.
    pub conversation: ConversationId,
    /// Whether the message is in its file now.
    pub result: Result<(), TypedError>,
}

/// The session of a conversation was deleted, and this became of what was
/// typed in it. Broadcast. Tell the person when it could not be removed:
/// the file still holds what they wrote.
#[acton_message]
#[non_exhaustive]
pub struct TypedRemoved {
    /// The conversation.
    pub conversation: ConversationId,
    /// Whether there was a file, of what was sent or of what was not, or
    /// why one is left, the first of them.
    pub result: Result<bool, TypedError>,
}

/// Why typed messages cannot be read, kept or removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedError {
    /// What went wrong.
    pub kind: TypedErrorKind,
}

/// What can go wrong with typed messages.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TypedErrorKind {
    /// The conversation's file could not be made or read.
    NotOpened {
        /// The file.
        file: PathBuf,
        /// Why.
        why: String,
    },
    /// A message could not be added.
    NotKept {
        /// The file.
        file: PathBuf,
        /// Why.
        why: String,
    },
    /// The conversation's session was deleted, so nothing more is kept of
    /// it.
    Deleted,
    /// The file of a deleted session is left.
    NotRemoved {
        /// The file.
        file: PathBuf,
        /// Why.
        why: String,
    },
}

impl std::fmt::Display for TypedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            TypedErrorKind::NotOpened { file, why } => {
                write!(
                    f,
                    "the typed messages in '{}' cannot be used: {why}",
                    file.display()
                )
            }
            TypedErrorKind::NotKept { file, why } => {
                write!(
                    f,
                    "the message was not added to '{}': {why}",
                    file.display()
                )
            }
            TypedErrorKind::Deleted => {
                f.write_str("the conversation's session was deleted, so nothing more is kept of it")
            }
            TypedErrorKind::NotRemoved { file, why } => {
                write!(f, "'{}' could not be removed: {why}", file.display())
            }
        }
    }
}

impl std::error::Error for TypedError {}

impl From<TypedErrorKind> for TypedError {
    fn from(kind: TypedErrorKind) -> Self {
        Self { kind }
    }
}

// -- The actor -------------------------------------------------------------

/// Keeps what the person types, each conversation in a file of its own.
///
/// One actor for one folder, and the only one that writes in it, so the
/// messages are in the order they were sent. What it was sent before it is
/// stopped is still written. The files are the owner's alone, and known
/// keys and sign-in tokens are taken out on the way to the disk. A front
/// end that wants to bring back a message just as it was typed keeps it
/// for as long as it runs: see [`Recall`](super::Recall).
///
/// It also keeps what was written and not sent yet, in files beside those:
/// [`KeepUnsent`](super::KeepUnsent) replaces it,
/// [`ReadUnsent`](super::ReadUnsent) brings it back,
/// [`ListUnsent`](super::ListUnsent) says which conversations have some, and
/// [`TakeNewChat`](super::TakeNewChat) is for a chat in which nothing was
/// said yet.
///
/// When a [`MemoryStore`](crate::memory::MemoryStore) of its runtime
/// deletes a session, the files of that conversation go too, and
/// [`TypedRemoved`] is broadcast. Nothing else removes one. Sessions kept
/// in another runtime need a
/// [`RecordsRemover`](crate::record::RecordsRemover) there.
///
/// ```rust,no_run
/// use acton_ai::input::{KeepTyped, OpenTyped, TypedMessages};
/// use acton_ai::prelude::*;
///
/// # async fn example(ai: ActonAI, conversation: ConversationId) -> Result<(), Box<dyn std::error::Error>> {
/// let typed = TypedMessages::start(ai.runtime(), "/home/me/app/typed", ai.secret_source()).await;
///
/// let opened = typed.ask(OpenTyped::new(conversation.clone())).await?;
/// let up_key = opened.result?;
///
/// typed.send(KeepTyped::new(conversation, "Why does the build fail?")).await;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct TypedMessages;

impl TypedMessages {
    /// Starts keeping typed messages in `folder`, without what `secrets`
    /// knows at the moment each is written. The folder is made when it is
    /// needed.
    ///
    /// It stops with the runtime.
    pub async fn start(
        runtime: &ActorRuntime,
        folder: impl Into<PathBuf>,
        secrets: SecretSource,
    ) -> ActorHandle {
        let mut keeper = runtime.clone().new_actor::<Keeper>();
        keeper.model.folder = folder.into();
        keeper.model.secrets = secrets;
        unsent::configure(&mut keeper);
        // Each change waits for the one before it, so a file has the
        // messages in the order they were sent.
        keeper.mutate_on::<OpenTyped>(|actor, ctx| {
            let OpenTyped {
                conversation,
                starting_with,
                went_on_from,
                sent_before,
            } = ctx.message().clone();
            let file = actor.model.usable(&conversation);
            let went_on_from = went_on_from.map(|from| file_of(&actor.model.folder, &from));
            let start = Start {
                files: went_on_from.into_iter().chain(starting_with).collect(),
                sent: sent_before,
            };
            let secrets = actor.model.secrets.clone();
            let reply = ctx.reply_envelope();
            Reply::pending(async move {
                let result = match file {
                    Ok(file) => {
                        let secrets = secrets.now().await;
                        let at = file.clone();
                        off_thread(move || open(&at, &start, &secrets))
                            .await
                            .map_err(|why| TypedErrorKind::NotOpened { file, why }.into())
                    }
                    Err(error) => Err(error),
                };
                reply
                    .send(TypedOpened {
                        conversation,
                        result,
                    })
                    .await;
            })
        });
        keeper.mutate_on::<KeepTyped>(|actor, ctx| {
            let KeepTyped { conversation, text } = ctx.message().clone();
            let keeper = actor.handle().clone();
            let file = actor.model.usable(&conversation);
            let secrets = actor.model.secrets.clone();
            let reply = ctx.reply_envelope();
            Reply::pending(async move {
                let result = match file {
                    Ok(file) => {
                        let text = secrets.now().await.taken_out_of(&text).unwrap_or(text);
                        let at = file.clone();
                        off_thread(move || add(&at, &text))
                            .await
                            .map_err(|why| TypedErrorKind::NotKept { file, why }.into())
                    }
                    Err(error) => Err(error),
                };
                if let Err(error) = &result {
                    tracing::debug!(%error, "a typed message was not kept");
                }
                let kept = TypedKept {
                    conversation,
                    result,
                };
                tell::the_asker_meanwhile(&keeper, reply, kept);
            })
        });
        // It changes nothing, so what is typed meanwhile need not wait.
        keeper.act_on::<ReadTyped>(|actor, ctx| {
            let folder = actor.model.folder.clone();
            let mut wanted = ctx.message().conversations.clone();
            wanted.retain(|conversation| !actor.model.deleted.contains(conversation));
            let reply = ctx.reply_envelope();
            Reply::pending(async move {
                let read = off_thread(move || {
                    let read = wanted.into_iter().filter_map(|conversation| {
                        let text = std::fs::read_to_string(file_of(&folder, &conversation));
                        let messages = messages_in(&text.ok()?);
                        (!messages.is_empty()).then_some((conversation, messages))
                    });
                    Ok(read.collect())
                });
                let typed = read.await.unwrap_or_default();
                reply.send(TypedRead { typed }).await;
            })
        });
        // After what was typed before it, which is written by then.
        keeper.mutate_on::<SessionDeleted>(|actor, ctx| {
            let conversation = ctx.message().conversation.clone();
            let folder = actor.model.folder.clone();
            actor.model.deleted.insert(conversation.clone());
            // Nothing of it reaches the disk any more.
            unsent::never_written(actor, &conversation);
            let broker = actor.broker().clone();
            Reply::pending(async move {
                let (any, left) = remove(&folder, &conversation).await;
                let result = match left.into_iter().next() {
                    Some((file, why)) => Err(TypedErrorKind::NotRemoved { file, why }.into()),
                    None => Ok(any),
                };
                broker
                    .broadcast(TypedRemoved {
                        conversation,
                        result,
                    })
                    .await;
            })
        });
        // Before it starts, so that no deletion is missed.
        keeper.handle().subscribe::<SessionDeleted>().await;
        keeper.start().await
    }
}

/// The actor's state. The first two are set before it starts.
#[acton_actor]
pub(super) struct Keeper {
    pub(super) folder: PathBuf,
    pub(super) secrets: SecretSource,
    /// The conversations whose session was deleted. A message on its way
    /// meanwhile must not bring the file back.
    pub(super) deleted: HashSet<ConversationId>,
    /// What was not sent yet.
    pub(super) unsent: unsent::Held,
}

impl Keeper {
    /// The file of `conversation`, unless its session was deleted.
    fn usable(&self, conversation: &ConversationId) -> Result<PathBuf, TypedError> {
        if self.deleted.contains(conversation) {
            Err(TypedErrorKind::Deleted.into())
        } else {
            Ok(file_of(&self.folder, conversation))
        }
    }
}

/// The file of `conversation` in `folder`.
pub(crate) fn file_of(folder: &Path, conversation: &ConversationId) -> PathBuf {
    folder.join(format!("{conversation}.txt"))
}

/// Removes the files that the deleted `conversation` has in `folder`: what
/// was typed in it, and what was not sent. Whether there was one, and each
/// that is left, with the reason.
pub(crate) async fn remove(
    folder: &Path,
    conversation: &ConversationId,
) -> (bool, Vec<(PathBuf, String)>) {
    let (mut any, mut left) = (false, Vec::new());
    let [unsent, partial] = unsent::files_of(folder, conversation);
    for file in [file_of(folder, conversation), unsent, partial] {
        let at = file.clone();
        match off_thread(move || remove_file(&at)).await {
            Ok(there) => any |= there,
            Err(why) => left.push((file, why)),
        }
    }
    (any, left)
}

/// Removes `file`. Whether it was there. Whatever else has its name is
/// left: what a link leads to is not this program's to remove.
pub(super) fn remove_file(file: &Path) -> io::Result<bool> {
    match std::fs::symlink_metadata(file) {
        Ok(about) if about.is_file() => std::fs::remove_file(file).map(|()| true),
        Ok(_) => Err(io::Error::other("it is not a plain file")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

/// Runs `work` on a thread that may block.
pub(super) async fn off_thread<T: Send + 'static>(
    work: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> Result<T, String> {
    runtime::task::spawn_blocking(work)
        .await
        .map_err(io::Error::other)
        .and_then(|done| done)
        .map_err(|error| error.to_string())
}

/// Makes `file` ready to be added to, and gives what is in it.
fn open(file: &Path, start: &Start, secrets: &Secrets) -> io::Result<Vec<String>> {
    if let Some(folder) = file.parent() {
        owner_only::create_dir_all(folder)?;
    }
    owner_only::file(file)?;
    // One that is no text holds nothing that could be brought back, and is
    // not written over either.
    let Some(text) = text_of(file)? else {
        return Ok(Vec::new());
    };
    let there = messages_in(&text);
    if !there.is_empty() {
        return Ok(there);
    }
    let Some(begins_with) = start.text()? else {
        return Ok(there);
    };
    let text = secrets.taken_out_of(&begins_with).unwrap_or(begins_with);
    write_to(file, &text)?;
    Ok(messages_in(&text))
}

/// What a conversation with no messages can begin with.
struct Start {
    /// Files of messages, the first choice first.
    files: Vec<PathBuf>,
    /// Messages, when none of the files has any.
    sent: Vec<String>,
}

impl Start {
    /// The text of the first that has a message in it.
    fn text(&self) -> io::Result<Option<String>> {
        for file in &self.files {
            let text = match text_of(file) {
                Err(error) if error.kind() == io::ErrorKind::NotFound => None,
                text => text?,
            };
            if let Some(mut text) = text.filter(|text| !messages_in(text).is_empty()) {
                if !text.ends_with('\n') {
                    text.push('\n');
                }
                return Ok(Some(text));
            }
        }
        let lines: String = self.sent.iter().filter_map(|sent| line_of(sent)).collect();
        Ok(Some(lines).filter(|lines| !lines.is_empty()))
    }
}

/// The text of `file`, or `None` when it is no text.
fn text_of(file: &Path) -> io::Result<Option<String>> {
    match std::fs::read_to_string(file) {
        Ok(text) => Ok(Some(text)),
        Err(error) if error.kind() == io::ErrorKind::InvalidData => Ok(None),
        Err(error) => Err(error),
    }
}

/// A message as it stands in a file. A blank one is nothing to keep.
fn line_of(message: &str) -> Option<String> {
    let message = message.trim();
    (!message.is_empty()).then(|| format!("{}\n", message.replace('\n', LINE_BREAK)))
}

fn write_to(file: &Path, text: &str) -> io::Result<()> {
    owner_only::options()
        .create(true)
        .append(true)
        .open(file)?
        .write_all(text.as_bytes())
}

/// The messages in the text of a file, the oldest first.
fn messages_in(text: &str) -> Vec<String> {
    let mut messages: Vec<String> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.replace(LINE_BREAK, "\n"))
        .collect();
    let older = messages.len().saturating_sub(TYPED_BROUGHT_BACK);
    messages.drain(..older);
    messages
}

/// Adds one message to `file`.
fn add(file: &Path, message: &str) -> io::Result<()> {
    let Some(line) = line_of(message) else {
        return Ok(());
    };
    if let Some(folder) = file.parent() {
        owner_only::create_dir_all(folder)?;
    }
    // What the person typed, so the owner's alone.
    owner_only::keep(file)?;
    write_to(file, &line)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    const KEY: &str = "sk-live-0123456789";

    async fn keeper(folder: &Path) -> (ActorRuntime, ActorHandle) {
        let runtime = ActonApp::launch_async().await;
        let secrets = Secrets::new([KEY]).into();
        let keeper = TypedMessages::start(&runtime, folder.join("typed"), secrets).await;
        (runtime, keeper)
    }

    async fn opened(keeper: &ActorHandle, ask: OpenTyped) -> Vec<String> {
        let opened = keeper.ask(ask).await.expect("an answer");
        opened.result.expect("a file")
    }

    #[tokio::test]
    async fn what_was_typed_comes_back_in_its_own_conversation() {
        let folder = tempfile::tempdir().expect("a folder");
        let (one, two) = (ConversationId::new(), ConversationId::new());
        let (mut runtime, typed) = keeper(folder.path()).await;
        assert!(opened(&typed, OpenTyped::new(one.clone())).await.is_empty());
        for text in ["first", "two\nlines", "  "] {
            typed.send(KeepTyped::new(one.clone(), text)).await;
        }
        // Without being opened first.
        typed.send(KeepTyped::new(two.clone(), "other")).await;
        // At once, as when a program ends.
        typed.stop().await.expect("it stops");
        runtime.shutdown_all().await.expect("it shuts down");

        let (mut runtime, typed) = keeper(folder.path()).await;
        assert_eq!(
            opened(&typed, OpenTyped::new(one)).await,
            ["first", "two\nlines"]
        );
        assert_eq!(opened(&typed, OpenTyped::new(two)).await, ["other"]);
        runtime.shutdown_all().await.expect("it shuts down");
    }

    #[tokio::test]
    async fn a_known_key_does_not_reach_the_disk() {
        let folder = tempfile::tempdir().expect("a folder");
        let before = folder.path().join("before.txt");
        std::fs::write(&before, format!("my key is {KEY}\n")).expect("written");
        let conversation = ConversationId::new();
        let (mut runtime, typed) = keeper(folder.path()).await;

        opened(
            &typed,
            OpenTyped::new(conversation.clone()).starting_with(&before),
        )
        .await;
        let kept = typed
            .ask(KeepTyped::new(
                conversation.clone(),
                format!("again: {KEY}"),
            ))
            .await
            .expect("an answer");

        assert_eq!(kept.result, Ok(()));
        let file = file_of(&folder.path().join("typed"), &conversation);
        assert_eq!(
            std::fs::read_to_string(&file).expect("readable"),
            "my key is [redacted]\nagain: [redacted]\n"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&file).expect("there").permissions();
            assert_eq!(mode.mode() & 0o777, 0o600);
        }
        runtime.shutdown_all().await.expect("it shuts down");
    }

    #[tokio::test]
    async fn an_earlier_file_is_copied_once_and_left_as_it_is() {
        let folder = tempfile::tempdir().expect("a folder");
        let before = folder.path().join("before.txt");
        std::fs::write(&before, "typed before\n").expect("written");
        let conversation = ConversationId::new();
        let (mut runtime, typed) = keeper(folder.path()).await;
        let open = || OpenTyped::new(conversation.clone()).starting_with(&before);

        assert_eq!(opened(&typed, open()).await, ["typed before"]);
        typed
            .send(KeepTyped::new(conversation.clone(), "since"))
            .await;

        assert_eq!(opened(&typed, open()).await, ["typed before", "since"]);
        let left = std::fs::read_to_string(&before).expect("still there");
        assert_eq!(left, "typed before\n");
        runtime.shutdown_all().await.expect("it shuts down");
    }

    #[tokio::test]
    async fn a_file_that_cannot_be_used_is_named() {
        let folder = tempfile::tempdir().expect("a folder");
        let conversation = ConversationId::new();
        let in_the_way = file_of(&folder.path().join("typed"), &conversation);
        std::fs::create_dir_all(&in_the_way).expect("a folder of that name");
        let (mut runtime, typed) = keeper(folder.path()).await;

        let opened = typed.ask(OpenTyped::new(conversation.clone())).await;
        let kept = typed.ask(KeepTyped::new(conversation, "text")).await;

        let opened = opened.expect("an answer").result.expect_err("a folder");
        let kept = kept.expect("an answer").result.expect_err("a folder");
        for said in [opened.to_string(), kept.to_string()] {
            assert!(said.contains(&in_the_way.display().to_string()), "{said}");
        }
        runtime.shutdown_all().await.expect("it shuts down");
    }

    #[test]
    fn the_newest_messages_come_back() {
        let text: String = (0..=TYPED_BROUGHT_BACK).map(|n| format!("{n}\n")).collect();
        let back = messages_in(&text);
        assert_eq!(back.len(), TYPED_BROUGHT_BACK);
        assert_eq!(back.first().map(String::as_str), Some("1"));
    }

    #[tokio::test]
    async fn an_empty_conversation_begins_with_the_first_that_has_messages() {
        let folder = tempfile::tempdir().expect("a folder");
        let (mut runtime, typed) = keeper(folder.path()).await;
        let sent = || ["!make".to_string(), " ".to_string(), format!("with\n{KEY}")];
        let from = ConversationId::new();
        let earlier = folder.path().join("earlier.txt");
        let open = |id: &ConversationId| {
            let open = OpenTyped::new(id.clone()).went_on_from(from.clone());
            open.starting_with(&earlier).sent_before(sent())
        };

        // Neither has a file, so what was sent is all there is.
        let first = ConversationId::new();
        let begins = ["!make", "with\n[redacted]"];
        assert_eq!(opened(&typed, open(&first)).await, begins);
        // It is written once, however often the conversation is opened.
        assert_eq!(opened(&typed, open(&first)).await, begins);

        // A file with nothing in it counts for as little as none.
        std::fs::write(&earlier, "from an earlier version").expect("written");
        let second = ConversationId::new();
        std::fs::write(file_of(&folder.path().join("typed"), &second), "\n").expect("written");
        assert_eq!(
            opened(&typed, open(&second)).await,
            ["from an earlier version"]
        );
        let keep = KeepTyped::new(second.clone(), "next");
        typed.ask(keep).await.expect("kept");
        assert_eq!(
            opened(&typed, open(&second)).await,
            ["from an earlier version", "next"]
        );

        typed
            .ask(KeepTyped::new(from.clone(), "before"))
            .await
            .expect("kept");
        assert_eq!(
            opened(&typed, open(&ConversationId::new())).await,
            ["before"]
        );
        runtime.shutdown_all().await.expect("it shuts down");
    }

    #[tokio::test]
    async fn several_conversations_are_read_and_none_is_made() {
        let folder = tempfile::tempdir().expect("a folder");
        let (one, two, none) = (
            ConversationId::new(),
            ConversationId::new(),
            ConversationId::new(),
        );
        let (mut runtime, typed) = keeper(folder.path()).await;
        for (conversation, text) in [(&one, "first"), (&two, "other"), (&one, "second")] {
            let keep = KeepTyped::new(conversation.clone(), text);
            typed.ask(keep).await.expect("kept");
        }
        let ask = ReadTyped::new(vec![two.clone(), none.clone(), one.clone()]);
        let read = typed.ask(ask).await.expect("an answer").typed;
        let texts = |all: &[&str]| all.iter().map(ToString::to_string).collect::<Vec<_>>();
        assert_eq!(
            read,
            [(two, texts(&["other"])), (one, texts(&["first", "second"]))]
        );
        assert!(!file_of(&folder.path().join("typed"), &none).exists());
        runtime.shutdown_all().await.expect("it shuts down");
    }
}
