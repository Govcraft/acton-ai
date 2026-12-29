//! What a person wrote and has not sent, kept until they come back.
//!
//! An application says what its input box holds whenever that changes, with
//! [`KeepUnsent`], and asks for it with [`ReadUnsent`] when the conversation
//! is opened again. A chat in which nothing was said yet has no conversation:
//! [`TakeNewChat`] gives it an id for its words, and the words that a window
//! which has ended left behind.

mod claims;
mod file;

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use acton_reactive::prelude::*;

use self::claims::Claim;
use self::file::Trouble;
use super::typed::{off_thread, Keeper};
use crate::messages::Image;
use crate::secrets::SecretSource;
use crate::tell;
use crate::types::{ConversationId, NewChatId};

/// How much of the pictures beside one text is kept, in bytes of picture
/// data: 32 MiB. One that has no room any more is left out and
/// [named](NotWritten::pictures); smaller ones after it can still fit.
pub const UNSENT_PICTURE_BYTES: usize = 32 * 1024 * 1024;

/// What a file of unsent words ends in.
const UNSENT: &str = ".unsent.json";
/// What the files of a new chat begin with.
const NEW_CHAT: &str = "new.";

/// What stands in an input box and was not sent.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Unsent {
    /// The text as it stands in the box.
    pub text: String,
    /// The pictures beside the text, with their data and names.
    pub pictures: Vec<Image>,
    /// The pictures dropped into the text, which the text names by a path.
    pub dropped: Vec<DroppedPicture>,
    /// The names behind an `@` that the person picked, as they stand in the
    /// text.
    pub names: Vec<String>,
    /// The folder it was written in, which the names are relative to. One
    /// that is not Unicode is not kept.
    pub folder: Option<PathBuf>,
}

impl Unsent {
    /// `text` with nothing beside it. The other fields are public.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    /// These `pictures` go with the text.
    #[must_use]
    pub fn with_pictures(mut self, pictures: impl IntoIterator<Item = Image>) -> Self {
        self.pictures.extend(pictures);
        self
    }

    /// Whether there is nothing to come back for: a blank text and no
    /// picture beside it.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty() && self.pictures.is_empty()
    }
}

/// A picture that was dropped into the text.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DroppedPicture {
    /// Where in the text it stands, in bytes, if that is known.
    pub at: Option<usize>,
    /// What was pasted for it, as it came: a path, in whatever quotes.
    pub pasted: String,
}

impl DroppedPicture {
    /// `pasted`, which stands in the text at `at`.
    #[must_use]
    pub fn new(at: Option<usize>, pasted: impl Into<String>) -> Self {
        Self {
            at,
            pasted: pasted.into(),
        }
    }
}

/// What did not go to the disk with the words.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct NotWritten {
    /// Whether a known key or sign-in token was taken out. `[redacted]`
    /// stands in its place, and a folder with one in its name is left out.
    pub keys: bool,
    /// The names of the pictures left out because of
    /// [`UNSENT_PICTURE_BYTES`].
    pub pictures: Vec<String>,
}

impl NotWritten {
    /// Whether a key was taken out, and the names of the pictures left out.
    #[must_use]
    pub const fn new(keys: bool, pictures: Vec<String>) -> Self {
        Self { keys, pictures }
    }

    /// Whether everything is there.
    #[must_use]
    pub fn is_nothing(&self) -> bool {
        !self.keys && self.pictures.is_empty()
    }
}

/// Unsent words as they come back from the disk.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SavedUnsent {
    /// The words, and what was beside them.
    pub unsent: Unsent,
    /// What is missing from them.
    pub lost: NotWritten,
}

impl SavedUnsent {
    /// `unsent`, without what was `lost`: for a front end that keeps such
    /// words itself, and for its tests.
    #[must_use]
    pub const fn new(unsent: Unsent, lost: NotWritten) -> Self {
        Self { unsent, lost }
    }
}

/// Where words were written.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnsentIn {
    /// In a conversation.
    Conversation(ConversationId),
    /// In a chat in which nothing was said yet: see [`TakeNewChat`].
    NewChat(NewChatId),
}

impl From<ConversationId> for UnsentIn {
    fn from(conversation: ConversationId) -> Self {
        Self::Conversation(conversation)
    }
}

impl From<NewChatId> for UnsentIn {
    fn from(id: NewChatId) -> Self {
        Self::NewChat(id)
    }
}

// -- Messages --------------------------------------------------------------

/// Keeps `unsent` in the place of what was kept there. An
/// [empty](Unsent::is_empty) one removes it, so send that once the words
/// were sent to the model. Answered with [`UnsentKept`].
///
/// It can be sent at every keystroke while the box holds only text: when
/// several wait, only the newest is written. Each one writes the pictures
/// again, so with some in the box send it when the person pauses, and once
/// more when the window closes. What arrives before the actor stops is still
/// written.
#[acton_message]
#[non_exhaustive]
pub struct KeepUnsent {
    /// Where it was written.
    pub place: UnsentIn,
    /// Everything the box holds.
    pub unsent: Unsent,
}

impl KeepUnsent {
    /// Keeps `unsent` for `place`.
    #[must_use]
    pub fn new(place: impl Into<UnsentIn>, unsent: Unsent) -> Self {
        Self {
            place: place.into(),
            unsent,
        }
    }
}

/// The answer to [`KeepUnsent`], once those words or newer ones for the same
/// place are on the disk.
#[acton_message]
#[non_exhaustive]
pub struct UnsentKept {
    /// Where it was written.
    pub place: UnsentIn,
    /// What of the newest words was left out, or why none were kept. The
    /// ones kept before are still there then.
    pub result: Result<NotWritten, UnsentError>,
}

/// Asks for the words kept for one place. Answered with [`UnsentRead`].
#[acton_message]
#[non_exhaustive]
pub struct ReadUnsent {
    /// Where they were written.
    pub place: UnsentIn,
}

impl ReadUnsent {
    /// Asks for what was written in `place`.
    #[must_use]
    pub fn new(place: impl Into<UnsentIn>) -> Self {
        Self {
            place: place.into(),
        }
    }
}

/// The answer to [`ReadUnsent`].
#[acton_message]
#[non_exhaustive]
pub struct UnsentRead {
    /// Where they were written.
    pub place: UnsentIn,
    /// The words, `None` when there are none, or why they can't be read.
    pub result: Result<Option<SavedUnsent>, UnsentError>,
}

/// Asks which conversations have unsent words. Answered with
/// [`UnsentListed`].
#[acton_message]
#[derive(Default)]
#[non_exhaustive]
pub struct ListUnsent;

impl ListUnsent {
    /// Asks for all of them.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

/// The answer to [`ListUnsent`].
#[acton_message]
#[non_exhaustive]
pub struct UnsentListed {
    /// The conversations, the one written in last first, or why the folder
    /// can't be read.
    pub result: Result<Vec<ConversationId>, UnsentError>,
}

/// Asks for a place for a chat in which nothing was said yet. Answered with
/// [`NewChatTaken`].
///
/// The answer has an id that is the asker's alone, and the newest words that
/// a window which has ended left in such a chat, if there are any. Of several
/// windows, also of several programs, one gets them; the words of a window
/// that is still open go to nobody. They stay on the disk under that id until
/// something else is kept there.
///
/// Give the id back with [`LeaveNewChat`]. It is given back too when the
/// actor stops, and when the program ends in any other way.
#[acton_message]
#[derive(Default)]
#[non_exhaustive]
pub struct TakeNewChat;

impl TakeNewChat {
    /// Asks for one place.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

/// The place of one new chat.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct NewChat {
    /// What to keep its words under: see [`UnsentIn::NewChat`].
    pub id: NewChatId,
    /// The words that were left there.
    pub found: Option<SavedUnsent>,
}

/// The answer to [`TakeNewChat`].
#[acton_message]
#[non_exhaustive]
pub struct NewChatTaken {
    /// The place, or why there is none.
    pub result: Result<NewChat, UnsentError>,
}

impl Request for KeepUnsent {
    type Response = UnsentKept;
}

impl Request for ReadUnsent {
    type Response = UnsentRead;
}

impl Request for ListUnsent {
    type Response = UnsentListed;
}

impl Request for TakeNewChat {
    type Response = NewChatTaken;
}

/// Gives back the place of a new chat, for a window that closes or whose
/// chat has a conversation now. Words that are still kept there are for the
/// next one who asks. No answer.
#[acton_message]
#[non_exhaustive]
pub struct LeaveNewChat {
    /// The place, from [`NewChatTaken`].
    pub id: NewChatId,
}

impl LeaveNewChat {
    /// Gives back `id`.
    #[must_use]
    pub const fn new(id: NewChatId) -> Self {
        Self { id }
    }
}

/// Unsent words that were not kept or can't be read.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct UnsentError {
    /// What went wrong.
    pub kind: UnsentErrorKind,
}

/// What went wrong with unsent words.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnsentErrorKind {
    /// The words could not be written, or the old ones not removed.
    #[non_exhaustive]
    NotKept {
        /// The file.
        file: PathBuf,
        /// The reason.
        why: String,
    },
    /// The words are there and can't be read.
    #[non_exhaustive]
    NotRead {
        /// The file.
        file: PathBuf,
        /// The reason.
        why: String,
    },
    /// A newer version of the program wrote the file. It stays as it is.
    #[non_exhaustive]
    Newer {
        /// The file.
        file: PathBuf,
    },
    /// The folder could not be looked through, or no place taken in it.
    #[non_exhaustive]
    Folder {
        /// The folder.
        folder: PathBuf,
        /// The reason.
        why: String,
    },
    /// The conversation's session was deleted, so nothing is kept of it.
    Deleted,
    /// The new chat is not one that was taken here, or it was given back.
    NotTaken,
}

impl std::fmt::Display for UnsentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            UnsentErrorKind::NotKept { file, why } => write!(
                f,
                "what was not sent yet could not be kept in '{}': {why}",
                file.display()
            ),
            UnsentErrorKind::NotRead { file, why } => write!(
                f,
                "what was not sent could not be read from '{}': {why}",
                file.display()
            ),
            UnsentErrorKind::Newer { file } => write!(
                f,
                "'{}' was written by a newer version, so it is left as it is",
                file.display()
            ),
            UnsentErrorKind::Folder { folder, why } => write!(
                f,
                "what was not sent cannot be looked up in '{}': {why}",
                folder.display()
            ),
            UnsentErrorKind::Deleted => {
                f.write_str("the conversation's session was deleted, so nothing more is kept of it")
            }
            UnsentErrorKind::NotTaken => {
                f.write_str("this place for a new chat was not taken, or it was given back")
            }
        }
    }
}

impl std::error::Error for UnsentError {}

impl From<UnsentErrorKind> for UnsentError {
    fn from(kind: UnsentErrorKind) -> Self {
        Self { kind }
    }
}

// -- Files -----------------------------------------------------------------

/// The files that `conversation` can have in `folder`: its words, and what a
/// program that ended while it wrote them left.
pub(super) fn files_of(folder: &Path, conversation: &ConversationId) -> [PathBuf; 2] {
    let words = folder.join(format!("{conversation}{UNSENT}"));
    let partial = file::partial_of(&words);
    [words, partial]
}

fn new_chat_file(folder: &Path, id: &NewChatId) -> PathBuf {
    folder.join(format!("{NEW_CHAT}{id}{UNSENT}"))
}

fn file_in(folder: &Path, place: &UnsentIn) -> PathBuf {
    match place {
        UnsentIn::Conversation(conversation) => {
            let [words, _] = files_of(folder, conversation);
            words
        }
        UnsentIn::NewChat(id) => new_chat_file(folder, id),
    }
}

/// The conversations with words in `folder`, the newest words first.
fn listed(folder: &Path) -> std::io::Result<Vec<ConversationId>> {
    let entries = match std::fs::read_dir(folder) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        entries => entries?,
    };
    let mut found: Vec<_> = entries
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let name = entry.file_name().into_string().ok()?;
            let conversation = ConversationId::parse(name.strip_suffix(UNSENT)?).ok()?;
            let about = entry.metadata().ok().filter(std::fs::Metadata::is_file)?;
            Some((about.modified().ok()?, conversation))
        })
        .collect();
    found.sort_by_key(|(written, _)| std::cmp::Reverse(*written));
    Ok(found
        .into_iter()
        .map(|(_, conversation)| conversation)
        .collect())
}

// -- The actor's part ------------------------------------------------------

/// What the actor knows about unsent words.
#[derive(Debug, Default)]
pub(super) struct Held {
    /// The newest words of each place that are not on the disk yet.
    waiting: HashMap<UnsentIn, Waiting>,
    /// The new chats that were taken here.
    taken: HashMap<NewChatId, Claim>,
}

/// Words on their way to the disk, and everyone who wants to know when they
/// are there.
#[derive(Debug, Clone)]
struct Waiting {
    unsent: Unsent,
    askers: Vec<OutboundEnvelope>,
}

/// Time to write what waits for `place`. The actor sends it to itself, so
/// that everything already in its mailbox is seen first.
#[acton_message]
struct WriteUnsent {
    place: UnsentIn,
}

/// A place was taken for `asker`.
#[acton_message]
struct Claimed {
    id: NewChatId,
    claim: Claim,
    found: Option<SavedUnsent>,
    asker: OutboundEnvelope,
}

/// Writes words to the disk, with what it takes to do so.
struct Writer {
    folder: PathBuf,
    secrets: SecretSource,
    jobs: Vec<(UnsentIn, Waiting)>,
}

impl Writer {
    /// Writes each, and hands every asker its answer.
    async fn write(self) -> Vec<(OutboundEnvelope, UnsentKept)> {
        let mut answers = Vec::new();
        if self.jobs.is_empty() {
            return answers;
        }
        let secrets = std::sync::Arc::new(self.secrets.now().await);
        for (place, Waiting { unsent, askers }) in self.jobs {
            let at = file_in(&self.folder, &place);
            let (file, secrets) = (at.clone(), std::sync::Arc::clone(&secrets));
            let written = off_thread(move || Ok(file::keep(&file, &unsent, &secrets))).await;
            let result: Result<NotWritten, UnsentError> = match written {
                Ok(Ok(lost)) => Ok(lost),
                Ok(Err(Trouble::Newer)) => Err(UnsentErrorKind::Newer { file: at }.into()),
                Ok(Err(Trouble::Io(error))) => Err(UnsentErrorKind::NotKept {
                    file: at,
                    why: error.to_string(),
                }
                .into()),
                Err(why) => Err(UnsentErrorKind::NotKept { file: at, why }.into()),
            };
            if let Err(error) = &result {
                tracing::debug!(%error, "unsent words were not kept");
            }
            let kept = UnsentKept { place, result };
            answers.extend(askers.into_iter().map(|asker| (asker, kept.clone())));
        }
        answers
    }

    /// [`write`](Self::write), for a handler of `keeper`.
    async fn write_and_answer(self, keeper: ActorHandle) {
        for (asker, kept) in self.write().await {
            tell::the_asker_meanwhile(&keeper, asker, kept);
        }
    }
}

impl Keeper {
    fn writer(&self, jobs: Vec<(UnsentIn, Waiting)>) -> Writer {
        Writer {
            folder: self.folder.clone(),
            secrets: self.secrets.clone(),
            jobs,
        }
    }

    /// What waits for `place`, which is then the writer's to write.
    fn writer_for(&mut self, place: &UnsentIn) -> Writer {
        let jobs = self.unsent.waiting.remove_entry(place);
        self.writer(jobs.into_iter().collect())
    }

    /// Whether words may be kept for `place`.
    fn may_keep(&self, place: &UnsentIn) -> Result<(), UnsentError> {
        match place {
            UnsentIn::Conversation(id) if self.deleted.contains(id) => {
                Err(UnsentErrorKind::Deleted.into())
            }
            UnsentIn::NewChat(id) if !self.unsent.taken.contains_key(id) => {
                Err(UnsentErrorKind::NotTaken.into())
            }
            _ => Ok(()),
        }
    }
}

/// Drops the words that wait for the deleted `conversation`, and says so to
/// whoever sent them.
pub(super) fn never_written(
    actor: &mut ManagedActor<Started, Keeper>,
    conversation: &ConversationId,
) {
    let place = UnsentIn::from(conversation.clone());
    let Some(waiting) = actor.model.unsent.waiting.remove(&place) else {
        return;
    };
    for asker in waiting.askers {
        let kept = UnsentKept {
            place: place.clone(),
            result: Err(UnsentErrorKind::Deleted.into()),
        };
        tell::the_asker_meanwhile(actor.handle(), asker, kept);
    }
}

/// Adds the handlers for unsent words.
pub(super) fn configure(keeper: &mut ManagedActor<Idle, Keeper>) {
    keeper.mutate_on_sync::<KeepUnsent>(|actor, ctx| {
        let KeepUnsent { place, unsent } = ctx.message().clone();
        let asker = ctx.reply_envelope();
        if let Err(error) = actor.model.may_keep(&place) {
            let kept = UnsentKept {
                place,
                result: Err(error),
            };
            tell::the_asker_meanwhile(actor.handle(), asker, kept);
            return;
        }
        match actor.model.unsent.waiting.entry(place) {
            Entry::Occupied(mut waiting) => {
                let waiting = waiting.get_mut();
                waiting.unsent = unsent;
                waiting.askers.push(asker);
            }
            Entry::Vacant(none) => {
                let place = none.key().clone();
                none.insert(Waiting {
                    unsent,
                    askers: vec![asker],
                });
                let keeper = actor.handle().clone();
                actor.handle().tracker().spawn(async move {
                    tell::while_running(&keeper, WriteUnsent { place }).await;
                });
            }
        }
    });
    keeper.mutate_on::<WriteUnsent>(|actor, ctx| {
        let writer = actor.model.writer_for(&ctx.message().place);
        let keeper = actor.handle().clone();
        Reply::pending(writer.write_and_answer(keeper))
    });
    keeper.mutate_on::<ReadUnsent>(|actor, ctx| {
        let place = ctx.message().place.clone();
        let allowed = actor.model.may_keep(&place);
        let at = file_in(&actor.model.folder, &place);
        let writer = actor.model.writer_for(&place);
        let keeper = actor.handle().clone();
        let asker = ctx.reply_envelope();
        Reply::pending(async move {
            writer.write_and_answer(keeper.clone()).await;
            let result = match allowed {
                Ok(()) => read(at).await,
                Err(error) => Err(error),
            };
            tell::the_asker_meanwhile(&keeper, asker, UnsentRead { place, result });
        })
    });
    keeper.mutate_on::<ListUnsent>(|actor, ctx| {
        let jobs = actor.model.unsent.waiting.drain().collect();
        let writer = actor.model.writer(jobs);
        let folder = actor.model.folder.clone();
        let keeper = actor.handle().clone();
        let asker = ctx.reply_envelope();
        Reply::pending(async move {
            writer.write_and_answer(keeper.clone()).await;
            let at = folder.clone();
            let result = off_thread(move || listed(&at))
                .await
                .map_err(|why| UnsentErrorKind::Folder { folder, why }.into());
            tell::the_asker_meanwhile(&keeper, asker, UnsentListed { result });
        })
    });
    // It changes nothing here until the place is had, and it can have to
    // wait for another program.
    keeper.act_on::<TakeNewChat>(|actor, ctx| {
        let folder = actor.model.folder.clone();
        let keeper = actor.handle().clone();
        let asker = ctx.reply_envelope();
        Reply::pending(async move {
            let at = folder.clone();
            match off_thread(move || claims::take(&at)).await {
                Ok((id, claim, found)) => {
                    // Lost with the message when the actor has stopped, and
                    // the place is free again then.
                    let claimed = Claimed {
                        id,
                        claim,
                        found,
                        asker,
                    };
                    let to = keeper.clone();
                    keeper
                        .tracker()
                        .spawn(async move { tell::while_running(&to, claimed).await });
                }
                Err(why) => {
                    let result = Err(UnsentErrorKind::Folder { folder, why }.into());
                    tell::the_asker_meanwhile(&keeper, asker, NewChatTaken { result });
                }
            }
        })
    });
    keeper.mutate_on_sync::<Claimed>(|actor, ctx| {
        let Claimed {
            id,
            claim,
            found,
            asker,
        } = ctx.message().clone();
        actor.model.unsent.taken.insert(id.clone(), claim);
        let result = Ok(NewChat { id, found });
        tell::the_asker_meanwhile(actor.handle(), asker, NewChatTaken { result });
    });
    keeper.mutate_on::<LeaveNewChat>(|actor, ctx| {
        let id = ctx.message().id.clone();
        let claim = actor.model.unsent.taken.remove(&id);
        let writer = actor.model.writer_for(&id.into());
        let keeper = actor.handle().clone();
        Reply::pending(async move {
            writer.write_and_answer(keeper).await;
            // Only now can another have the words.
            drop(claim);
        })
    });
    // After the mailbox is empty. What came last could not send the actor
    // to its disk any more.
    keeper.after_stop(|actor| {
        let waiting = &actor.model.unsent.waiting;
        let jobs = waiting
            .iter()
            .map(|(at, words)| (at.clone(), words.clone()));
        let writer = actor.model.writer(jobs.collect());
        async move {
            for (asker, kept) in writer.write().await {
                tell::the_asker(&asker, kept).await;
            }
        }
    });
}

async fn read(at: PathBuf) -> Result<Option<SavedUnsent>, UnsentError> {
    let file = at.clone();
    let why = match off_thread(move || Ok(file::read(&file))).await {
        Ok(Ok(found)) => return Ok(found),
        Ok(Err(Trouble::Newer)) => return Err(UnsentErrorKind::Newer { file: at }.into()),
        Ok(Err(Trouble::Io(error))) => error.to_string(),
        Err(why) => why,
    };
    Err(UnsentErrorKind::NotRead { file: at, why }.into())
}

#[cfg(test)]
mod tests;
