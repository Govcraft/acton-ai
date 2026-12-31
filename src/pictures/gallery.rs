//! The actor that owns the pictures of one chat: which its answers name,
//! what came of reading them, and which are kept.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use acton_reactive::prelude::*;
use runtime::sync::{watch, CancellationToken};

use super::{names, place, NotShown, Picture, MOST_POINTS};
use crate::config::tool::Asker;
use crate::mention::{mention_of, MessagePrepared, PrepareMessage, WhyLeftOut};
use crate::session::row::{Answer as Answered, RowId, What};
use crate::session::view::View;

/// How long a picture gets to be read.
const READ_WAIT: Duration = Duration::from_secs(10);

/// How many pictures are kept. The oldest go first.
const KEPT: usize = 32;

/// How many bytes the files of those may have together. The newest picture
/// is kept however large it is.
const KEPT_BYTES: usize = 100 * 1024 * 1024;

/// How many points they may have together, which is what takes the room once
/// they are drawn: 512 MB of it.
const KEPT_POINTS: u64 = 2 * MOST_POINTS;

/// How much newer than its answer a file may be and still be what the answer
/// showed. The clock of the disk need not be the computer's.
const SAME_TIME: Duration = Duration::from_secs(2);

/// A picture an answer names, for a front end.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Hung {
    /// What the answer calls it, as it stands in the text.
    pub name: Arc<str>,
    /// Where it is, for the person to read: the path in the folder, or the
    /// name where that leads nowhere.
    pub path: Arc<str>,
    /// How it stands.
    pub standing: Standing,
    /// Whether the file has changed since the answer, so that this need not
    /// be what the answer speaks of.
    pub changed: bool,
}

/// How a picture stands.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Standing {
    /// It is not read yet, or the answer that names it is still arriving
    /// and there is no such file so far.
    Awaited,
    /// It can be drawn.
    Shown(Picture),
    /// It can't, and why.
    Not(NotShown),
}

/// The pictures of a chat, by the answer that names them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pictures(Arc<HashMap<RowId, Arc<[Hung]>>>);

impl Pictures {
    /// The pictures of the answer in the row `id`, in the order it names
    /// them.
    #[must_use]
    pub fn of(&self, id: &RowId) -> Option<&Arc<[Hung]>> {
        self.0.get(id)
    }

    /// The answers whose pictures stand differently than they did `before`.
    pub fn since<'a>(&'a self, before: &'a Self) -> impl Iterator<Item = &'a RowId> {
        let new = self.0.iter();
        let new = new.filter(|(id, hung)| before.of(id) != Some(*hung));
        let gone = before.0.keys().filter(|id| self.of(id).is_none());
        new.map(|(id, _)| id).chain(gone)
    }
}

/// A front end's end for reading them.
#[derive(Clone, Debug)]
pub struct Feed(watch::Receiver<Pictures>);

impl Feed {
    /// The pictures as they stand now.
    #[must_use]
    pub fn latest(&mut self) -> Pictures {
        self.0.borrow_and_update().clone()
    }

    /// Waits until something has changed since they were last read. Returns
    /// `false` once nothing ever will again.
    pub async fn changed(&mut self) -> bool {
        self.0.changed().await.is_ok()
    }
}

/// An answer that names pictures.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Answer {
    id: RowId,
    names: Names,
    /// Whether it is all there.
    over: bool,
    /// When it was, where that is known.
    ended: Option<SystemTime>,
}

/// The answers of a chat that name pictures, in order.
#[acton_message]
struct Look {
    answers: Vec<Answer>,
}

/// Which picture it is: one name of one answer.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Key {
    answer: RowId,
    name: Arc<str>,
}

/// A file to be read.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Errand {
    key: Key,
    /// Its path in the folder.
    path: PathBuf,
    /// Whether its answer was all there when this was asked for.
    over: bool,
}

/// What came of reading a file.
#[acton_message]
struct WasRead {
    errand: Errand,
    result: Result<Read, NotShown>,
}

/// A picture, and when its file was last changed.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Read {
    picture: Picture,
    modified: Option<SystemTime>,
}

/// How far the reading of a picture has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Progress {
    /// It was not read.
    New,
    /// It was read while its answer was arriving.
    Once,
    /// Nothing is left to read.
    Done,
}

/// One picture on the wall.
#[derive(Clone, Debug)]
struct Place {
    key: Key,
    /// Its path in the folder. `None` where no file can be meant.
    path: Option<PathBuf>,
    over: bool,
    ended: Option<SystemTime>,
    progress: Progress,
    standing: Standing,
    changed: bool,
}

impl Place {
    fn new(answer: &Answer, name: &Arc<str>, folder: Option<&Path>) -> Self {
        let place = match folder {
            Some(folder) => place(folder, name),
            None => match place(Path::new(""), name) {
                Err(NotShown::Address) => Err(NotShown::Address),
                _ => Err(NotShown::NoFolder),
            },
        };
        let (path, progress, standing) = match place {
            Ok(path) => (Some(path), Progress::New, Standing::Awaited),
            Err(why) => (None, Progress::Done, Standing::Not(why)),
        };
        Self {
            key: Key {
                answer: answer.id.clone(),
                name: Arc::clone(name),
            },
            path,
            over: answer.over,
            ended: answer.ended,
            progress,
            standing,
            changed: false,
        }
    }

    /// What there is to read for it now.
    fn errand(&self) -> Option<Errand> {
        let due = match self.progress {
            Progress::New => true,
            Progress::Once => self.over,
            Progress::Done => false,
        };
        self.path.clone().filter(|_| due).map(|path| Errand {
            key: self.key.clone(),
            path,
            over: self.over,
        })
    }

    /// Takes in what came of reading it.
    fn take(&mut self, over: bool, result: Result<Read, NotShown>) {
        self.progress = if over { Progress::Done } else { Progress::Once };
        match (result, &self.standing) {
            (Ok(read), before) => {
                let same = matches!(
                    before,
                    Standing::Shown(known) if known.bytes() == read.picture.bytes()
                );
                if !same {
                    self.standing = Standing::Shown(read.picture);
                }
                self.changed = over && is_newer(read.modified, self.ended);
            }
            // The answer has shown it. It stays, though the file is gone.
            (Err(_), Standing::Shown(_)) => {}
            // The answer may say what it will make before it makes it.
            (Err(_), _) if !over => {}
            (Err(why), _) => self.standing = Standing::Not(why),
        }
    }

    fn put_away(&mut self) {
        self.progress = Progress::Done;
        self.standing = Standing::Not(NotShown::PutAway);
        self.changed = false;
    }

    /// How many bytes and points it holds. `None` for one that is not shown
    /// and won't be.
    fn holds(&self) -> Option<(usize, u64)> {
        match &self.standing {
            Standing::Awaited => Some((0, 0)),
            Standing::Shown(picture) => Some((picture.bytes().len(), picture.points())),
            Standing::Not(_) => None,
        }
    }

    fn hung(&self) -> Hung {
        let path = self.path.as_ref().map(|path| path.to_string_lossy());
        Hung {
            name: Arc::clone(&self.key.name),
            path: path.map_or_else(|| Arc::clone(&self.key.name), Arc::from),
            standing: self.standing.clone(),
            changed: self.changed,
        }
    }
}

/// Whether a file changed at `modified` is newer than an answer that
/// `ended`. Nothing is said where either is not known.
fn is_newer(modified: Option<SystemTime>, ended: Option<SystemTime>) -> bool {
    modified
        .zip(ended)
        .and_then(|(modified, ended)| modified.duration_since(ended).ok())
        .is_some_and(|by| by > SAME_TIME)
}

/// The pictures of a chat, in the order of its answers.
#[derive(Debug, Default)]
struct Wall {
    places: Vec<Place>,
    /// Whether a file is being read.
    reads: bool,
}

impl Wall {
    /// Takes in which pictures the answers name now.
    fn turn_to(&mut self, answers: &[Answer], folder: Option<&Path>) {
        let mut before = std::mem::take(&mut self.places);
        for answer in answers {
            for name in &*answer.names {
                let known = before
                    .iter()
                    .position(|one| one.key.answer == answer.id && one.key.name == *name);
                let place = match known {
                    Some(at) => Place {
                        over: answer.over,
                        ended: answer.ended,
                        ..before.swap_remove(at)
                    },
                    None => Place::new(answer, name, folder),
                };
                self.places.push(place);
            }
        }
        self.keep_to_the_limits();
    }

    /// Lets the oldest pictures go when there are too many.
    fn keep_to_the_limits(&mut self) {
        let (mut kept, mut bytes, mut points) = (0, 0, 0);
        for place in self.places.iter_mut().rev() {
            let Some(holds) = place.holds() else {
                continue;
            };
            kept += 1;
            bytes += holds.0;
            points += holds.1;
            let is_much = bytes > KEPT_BYTES || points > KEPT_POINTS;
            if kept > KEPT || (kept > 1 && is_much) {
                place.put_away();
            }
        }
    }

    /// The next file to be read, the newest answer's first. `None` while
    /// one is read.
    fn next(&mut self) -> Option<Errand> {
        if self.reads {
            return None;
        }
        let next = self.places.iter().rev().find_map(Place::errand);
        self.reads = next.is_some();
        next
    }

    /// Takes in what came of `errand`.
    fn was_read(&mut self, errand: &Errand, result: Result<Read, NotShown>) {
        self.reads = false;
        // The chat may have gone back to before the answer, and the picture
        // may have been put away meanwhile.
        let place = self
            .places
            .iter_mut()
            .find(|one| one.key == errand.key && one.progress != Progress::Done);
        if let Some(place) = place {
            place.take(errand.over, result);
        }
        self.keep_to_the_limits();
    }

    fn published(&self) -> Pictures {
        let mut by: HashMap<RowId, Vec<Hung>> = HashMap::new();
        for place in &self.places {
            by.entry(place.key.answer.clone())
                .or_default()
                .push(place.hung());
        }
        let by = by.into_iter().map(|(id, hung)| (id, Arc::from(hung)));
        Pictures(Arc::new(by.collect()))
    }
}

/// When `answer` was all there. `None` where that is not on record.
fn ended(answer: &Answered) -> Option<SystemTime> {
    answer.turn.as_ref()?.began()?.checked_add(answer.elapsed?)
}

/// Finds the answers that name pictures, and remembers what it has read, so
/// that a chat that grows by a word is not read anew.
#[derive(Default)]
struct Reader {
    known: HashMap<RowId, Known>,
}

/// An answer's text as it was read.
struct Known {
    text: Arc<str>,
    names: Names,
}

/// The names an answer has for its pictures.
type Names = Arc<[Arc<str>]>;

impl Reader {
    fn names(&mut self, id: &RowId, text: &Arc<str>) -> Names {
        match self.known.get(id) {
            Some(known) if known.text == *text => Arc::clone(&known.names),
            _ => {
                let names: Names = names(text).into();
                let known = Known {
                    text: Arc::clone(text),
                    names: Arc::clone(&names),
                };
                self.known.insert(id.clone(), known);
                names
            }
        }
    }

    fn look(&mut self, chat: &View) -> Vec<Answer> {
        let settled = chat.rows.iter().filter_map(|row| match &row.what {
            What::Answer(answer) => Some((&row.id, &answer.text, true, ended(answer))),
            _ => None,
        });
        let live = chat.turn.iter();
        let live = live.map(|turn| (&turn.row, &turn.text, false, None));
        let mut answers = Vec::new();
        for (id, text, over, ended) in settled.chain(live) {
            let names = self.names(id, text);
            if !names.is_empty() {
                let id = id.clone();
                answers.push(Answer {
                    id,
                    names,
                    over,
                    ended,
                });
            }
        }
        answers
    }

    /// Forgets the answers that are not in `chat` any more.
    fn forget_the_rest(&mut self, chat: &View) {
        let there = chat.rows.len() + usize::from(chat.turn.is_some());
        if self.known.len() > there {
            self.known.retain(|id, _| {
                chat.turn.as_ref().is_some_and(|turn| turn.row == *id)
                    || chat.rows.iter().any(|row| row.id == *id)
            });
        }
    }
}

/// Which chat a [`ChatPictures`] looks at, and where its pictures are.
#[derive(Clone, Debug)]
pub struct PicturesConfig {
    chat: watch::Receiver<View>,
    from: Option<From>,
    feed: watch::Sender<Pictures>,
}

/// Where the pictures are, and what reads them.
#[derive(Clone, Debug)]
struct From {
    folder: Arc<Path>,
    files: Asker,
}

impl PicturesConfig {
    /// The pictures of the chat that publishes `chat`, which
    /// [`Session::watch`](crate::session::sessions::Session::watch) gives.
    /// Without a [folder](Self::in_folder) none can be shown, and the feed
    /// says so of each.
    ///
    /// A session's views end with the session, and a chat that goes back or
    /// is opened again gets another. For pictures that stay ready across
    /// that, give the receiver of a `watch` channel of your own, and send it
    /// each view of whichever session the chat has. No more is needed.
    #[must_use]
    pub fn of(chat: watch::Receiver<View>) -> Self {
        Self {
            chat,
            from: None,
            feed: watch::Sender::new(Pictures::default()),
        }
    }

    /// The model's tools work in `folder`, and `files` is the
    /// [`ProjectFiles`](crate::mention::ProjectFiles) of that folder. Give
    /// a [`SupervisedChild`] for one that a supervisor starts again.
    #[must_use]
    pub fn in_folder(mut self, folder: impl AsRef<Path>, files: impl Into<Asker>) -> Self {
        self.from = Some(From {
            folder: Arc::from(folder.as_ref()),
            files: files.into(),
        });
        self
    }

    /// Where to read the pictures of an actor that is started with this. It
    /// stays the same when a supervisor starts that actor again.
    #[must_use]
    pub fn feed(&self) -> Feed {
        Feed(self.feed.subscribe())
    }
}

/// The actor that has a chat's pictures ready. See the
/// [module documentation](crate::pictures).
#[acton_actor(no_default)]
pub struct ChatPictures {
    wall: Wall,
    /// `None` where the model has no folder.
    from: Option<From>,
    feed: watch::Sender<Pictures>,
    /// Says to this incarnation's tasks that it is stopping.
    stopping: CancellationToken,
}

impl Default for ChatPictures {
    fn default() -> Self {
        Self {
            wall: Wall::default(),
            from: None,
            feed: watch::Sender::new(Pictures::default()),
            stopping: CancellationToken::new(),
        }
    }
}

/// Publishes how the pictures stand, and sends for the next file.
fn go_on(actor: &mut ManagedActor<Started, ChatPictures>) {
    let next = actor.model.wall.next();
    let now = actor.model.wall.published();
    actor.model.feed.send_if_modified(|shown| {
        let is_new = *shown != now;
        *shown = now;
        is_new
    });
    let Some((errand, from)) = next.zip(actor.model.from.clone()) else {
        return;
    };
    let stopping = actor.model.stopping.clone();
    let me = actor.handle().clone();
    let reading = async move {
        let reading = read(&from, &errand.path);
        let result = tokio::select! {
            () = stopping.cancelled() => return,
            result = reading => result,
        };
        me.send(WasRead { errand, result }).await;
    };
    drop(actor.handle().tracker().spawn(reading));
}

/// Reads the picture at `path` in `folder`, if the model's tools may.
async fn read(from: &From, path: &Path) -> Result<Read, NotShown> {
    let file = from.folder.join(path);
    // Only a name that is no text can't be written as a mention.
    let named = mention_of(&from.folder, &file).ok_or(NotShown::Missing)?;
    let message = PrepareMessage::new(named);
    let read = from.files.ask(message, READ_WAIT).await;
    let MessagePrepared {
        content, left_out, ..
    } = read.map_err(|error| {
        tracing::warn!(%error, "a picture of an answer could not be read");
        unreadable(error.to_string())
    })?;
    // There is none, and no reason either, where no picture file has that
    // path.
    let image = content.images().next().cloned().ok_or_else(|| {
        let why = left_out.into_iter().next().map(|one| one.why);
        why.map_or(NotShown::Missing, NotShown::Refused)
    })?;
    let ready = runtime::task::spawn_blocking(move || {
        let modified = std::fs::metadata(file).and_then(|file| file.modified());
        Picture::of(&image).map(|picture| Read {
            picture,
            modified: modified.ok(),
        })
    });
    let broke_off = |_| Err(unreadable("the reading of it broke off".to_string()));
    ready.await.unwrap_or_else(broke_off)
}

const fn unreadable(reason: String) -> NotShown {
    NotShown::Refused(WhyLeftOut::Unreadable { reason })
}

impl ChatPictures {
    /// Starts the actor. Take the [feed](PicturesConfig::feed) first. It
    /// goes on until it is stopped, or the chat has closed and nobody holds
    /// its session any more.
    pub async fn start(runtime: &mut ActorRuntime, config: PicturesConfig) -> ActorHandle {
        let mut builder = runtime.new_actor::<Self>();
        Self::configure(&mut builder, &config);
        builder.start().await
    }

    /// Sets up an actor that somebody else starts, such as a supervisor. One
    /// that had to be started again reads the pictures again.
    pub fn configure(pictures: &mut ManagedActor<Idle, Self>, config: &PicturesConfig) {
        pictures.model.from.clone_from(&config.from);
        pictures.model.feed = config.feed.clone();
        let chat = config.chat.clone();

        pictures
            .mutate_on_sync::<Look>(|actor, ctx| {
                let Self { wall, from, .. } = &mut actor.model;
                let folder = from.as_ref().map(|from| &*from.folder);
                wall.turn_to(&ctx.message().answers, folder);
                go_on(actor);
            })
            .mutate_on_sync::<WasRead>(|actor, ctx| {
                let WasRead { errand, result } = ctx.message().clone();
                actor.model.wall.was_read(&errand, result);
                go_on(actor);
            });
        pictures.before_stop(|actor| {
            actor.model.stopping.cancel();
            Reply::ready()
        });
        pictures.after_start(move |actor| {
            let looking = follow(
                chat.clone(),
                actor.handle().clone(),
                actor.model.stopping.clone(),
            );
            drop(actor.handle().tracker().spawn(looking));
            Reply::ready()
        });
    }
}

/// Looks at the chat whenever it is published, and tells the actor when its
/// answers name other pictures than at the last look.
async fn follow(
    mut chat: watch::Receiver<View>,
    gallery: ActorHandle,
    stopping: CancellationToken,
) {
    let mut reader = Reader::default();
    let mut told = Vec::new();
    loop {
        // A copy, which is cheap, so that nobody waits to publish the next.
        let view = chat.borrow_and_update().clone();
        let answers = reader.look(&view);
        reader.forget_the_rest(&view);
        if answers != told {
            told.clone_from(&answers);
            gallery.send(Look { answers }).await;
        }
        let more = tokio::select! {
            () = stopping.cancelled() => false,
            changed = chat.changed() => changed.is_ok(),
        };
        if !more {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::EventTime;
    use crate::mention::{Attached, ProjectFiles, ProjectFilesConfig};
    use crate::pictures::picture::testing::png;
    use crate::session::row::{Question, Row};
    use crate::session::view::{RunningTurn, Step};
    use crate::types::TurnId;

    /// Long enough for any machine, short enough to fail a hung test.
    const PATIENCE: Duration = Duration::from_secs(20);

    fn answer(id: &RowId, names: &[&str], over: bool) -> Answer {
        Answer {
            id: id.clone(),
            names: names.iter().map(|name| Arc::from(*name)).collect(),
            over,
            ended: over.then(SystemTime::now),
        }
    }

    fn read_as(width: u32, modified: Option<SystemTime>) -> Result<Read, NotShown> {
        let image = Attached::bytes("one", png(width, 1));
        let picture = Picture::of(&image.read().expect("it is a picture"))?;
        Ok(Read { picture, modified })
    }

    fn standings(wall: &Wall, id: &RowId) -> Vec<Standing> {
        let all = wall.published();
        let hung = all.of(id).into_iter().flat_map(|hung| hung.iter());
        hung.map(|one| one.standing.clone()).collect()
    }

    fn width(standing: &Standing) -> Option<u8> {
        match standing {
            Standing::Shown(picture) => Some(picture.bytes()[19]),
            _ => None,
        }
    }

    const HERE: &str = "/project";

    #[test]
    fn a_picture_is_read_as_it_is_named_and_once_more_when_the_answer_is_over() {
        let (id, mut wall) = (RowId::new(), Wall::default());
        let folder = Some(Path::new(HERE));
        wall.turn_to(&[answer(&id, &["a.png"], false)], folder);
        let errand = wall.next().expect("it is to be read");
        assert_eq!(wall.next(), None, "one is read at a time");
        wall.was_read(&errand, read_as(1, None));
        assert_eq!(wall.next(), None, "it was read just now");

        wall.turn_to(&[answer(&id, &["a.png"], true)], folder);
        let shown = standings(&wall, &id);
        assert_eq!(width(&shown[0]), Some(1), "it stays meanwhile");
        let errand = wall.next().expect("it may be another by now");
        wall.was_read(&errand, read_as(1, None));
        assert_eq!(standings(&wall, &id), shown, "the same bytes are the same");
        assert_eq!(wall.next(), None, "it is never read again");
    }

    #[test]
    fn a_read_that_began_before_the_end_is_followed_by_another() {
        let (id, mut wall) = (RowId::new(), Wall::default());
        let folder = Some(Path::new(HERE));
        wall.turn_to(&[answer(&id, &["a.png"], false)], folder);
        let errand = wall.next().expect("it is to be read");
        wall.turn_to(&[answer(&id, &["a.png"], true)], folder);
        wall.was_read(&errand, read_as(1, None));
        let errand = wall.next().expect("once more");
        wall.was_read(&errand, read_as(2, None));
        assert_eq!(width(&standings(&wall, &id)[0]), Some(2));
    }

    #[test]
    fn a_file_that_is_not_there_yet_is_awaited_until_the_answer_is_over() {
        let (id, mut wall) = (RowId::new(), Wall::default());
        let folder = Some(Path::new(HERE));
        wall.turn_to(&[answer(&id, &["a.png"], false)], folder);
        let errand = wall.next().expect("it is to be read");
        wall.was_read(&errand, Err(NotShown::Missing));
        assert_eq!(standings(&wall, &id), [Standing::Awaited]);

        wall.turn_to(&[answer(&id, &["a.png"], true)], folder);
        let errand = wall.next().expect("once more");
        wall.was_read(&errand, Err(NotShown::Missing));
        let missing = Standing::Not(NotShown::Missing);
        assert_eq!(standings(&wall, &id), [missing]);
    }

    #[test]
    fn a_picture_that_was_shown_stays_when_its_file_goes_away() {
        let (id, mut wall) = (RowId::new(), Wall::default());
        let folder = Some(Path::new(HERE));
        wall.turn_to(&[answer(&id, &["a.png"], false)], folder);
        let errand = wall.next().expect("it is to be read");
        wall.was_read(&errand, read_as(1, None));
        wall.turn_to(&[answer(&id, &["a.png"], true)], folder);
        let errand = wall.next().expect("once more");
        wall.was_read(&errand, Err(NotShown::Missing));
        assert_eq!(width(&standings(&wall, &id)[0]), Some(1));
    }

    #[test]
    fn what_can_be_no_file_is_never_read() {
        let (id, mut wall) = (RowId::new(), Wall::default());
        let names = ["https://example.com/a.png", "../a.png"];
        wall.turn_to(&[answer(&id, &names, false)], Some(Path::new(HERE)));
        assert_eq!(wall.next(), None);
        let outside = NotShown::Refused(WhyLeftOut::OutOfReach);
        assert_eq!(
            standings(&wall, &id),
            [Standing::Not(NotShown::Address), Standing::Not(outside)]
        );
        // The person reads what the answer calls it.
        let all = wall.published();
        assert_eq!(&*all.of(&id).expect("they are there")[0].path, names[0]);
    }

    #[test]
    fn a_chat_without_a_folder_has_no_pictures_and_says_so() {
        let (id, mut wall) = (RowId::new(), Wall::default());
        let names = ["https://example.com/a.png", "a.png", "/a.png"];
        wall.turn_to(&[answer(&id, &names, true)], None);
        assert_eq!(wall.next(), None);
        assert_eq!(
            standings(&wall, &id),
            [NotShown::Address, NotShown::NoFolder, NotShown::NoFolder].map(Standing::Not)
        );
    }

    #[test]
    fn pictures_that_take_much_room_push_out_older_ones() {
        let ids = [(); 3].map(|()| RowId::new());
        let answers = ids.clone().map(|id| answer(&id, &["a.png"], true));
        let mut wall = Wall::default();
        wall.turn_to(&answers, Some(Path::new(HERE)));
        while let Some(errand) = wall.next() {
            wall.was_read(
                &errand,
                read_as(u32::try_from(MOST_POINTS).expect("it fits"), None),
            );
        }
        let away = Standing::Not(NotShown::PutAway);
        assert_eq!(standings(&wall, &ids[0]), [away]);
        for id in &ids[1..] {
            assert!(matches!(standings(&wall, id)[..], [Standing::Shown(_)]));
        }
    }

    #[test]
    fn a_file_that_is_newer_than_its_answer_is_said_to_have_changed() {
        let then = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        let after = |seconds| Some(then + Duration::from_secs(seconds));
        assert!(is_newer(after(3), Some(then)));
        assert!(!is_newer(after(1), Some(then)), "clocks differ a little");
        assert!(!is_newer(Some(then), after(60)));
        assert!(!is_newer(after(60), None));
        assert!(!is_newer(None, Some(then)));

        let (id, mut wall) = (RowId::new(), Wall::default());
        let ended = Some(then);
        let answer = Answer {
            ended,
            ..answer(&id, &["a.png"], true)
        };
        wall.turn_to(&[answer], Some(Path::new(HERE)));
        let errand = wall.next().expect("it is to be read");
        wall.was_read(&errand, read_as(1, after(60)));
        assert!(wall.published().of(&id).expect("it is there")[0].changed);
    }

    #[test]
    fn the_newest_pictures_are_read_first_and_the_oldest_put_away() {
        let ids: Vec<_> = (0..KEPT + 2).map(|_| RowId::new()).collect();
        let answers: Vec<_> = ids.iter().map(|id| answer(id, &["a.png"], true)).collect();
        let mut wall = Wall::default();
        wall.turn_to(&answers, Some(Path::new(HERE)));
        let away = [Standing::Not(NotShown::PutAway)];
        assert_eq!(standings(&wall, &ids[0]), away);
        assert_eq!(standings(&wall, &ids[1]), away);
        assert_eq!(standings(&wall, &ids[2]), [Standing::Awaited]);
        let first = wall.next().expect("there is one to read");
        assert_eq!(Some(&first.key.answer), ids.last());
    }

    #[test]
    fn pictures_of_answers_that_are_gone_are_let_go() {
        let (one, two, mut wall) = (RowId::new(), RowId::new(), Wall::default());
        let folder = Some(Path::new(HERE));
        let first = answer(&one, &["a.png"], true);
        wall.turn_to(&[first.clone(), answer(&two, &["b.png"], true)], folder);
        let before = wall.published();
        let errand = wall.next().expect("it is to be read");
        // The chat went back to before the second answer.
        wall.turn_to(&[first], folder);
        wall.was_read(&errand, read_as(1, None));
        let now = wall.published();
        assert_eq!(now.of(&two), None);
        assert_eq!(now.since(&before).collect::<Vec<_>>(), [&two]);
        assert!(wall.next().is_some(), "the first one is still to be read");
    }

    /// An answer that is all there.
    fn finished(id: &RowId, text: &str) -> Row {
        let answer = Answered {
            turn: Some(TurnId::new()),
            elapsed: Some(Duration::ZERO),
            ..Answered::complete(text)
        };
        Row::named(id.clone(), What::Answer(Arc::new(answer)))
    }

    fn with_rows(rows: impl Into<Arc<[Row]>>) -> View {
        View {
            rows: rows.into(),
            ..View::default()
        }
    }

    fn arriving(id: &RowId, text: &str) -> View {
        View {
            turn: Some(RunningTurn {
                row: id.clone(),
                turn: TurnId::new(),
                text: Arc::from(text),
                round_at: 0,
                tools: Arc::default(),
                for_agents: Arc::default(),
                added: Arc::default(),
                agents_waiting_for_room: 0,
                step: Step::Answering,
                since: EventTime::parse_rfc3339("2026-12-28T10:00:00Z").expect("a time"),
            }),
            ..View::default()
        }
    }

    #[test]
    fn a_text_is_read_again_only_when_it_has_changed() {
        let (one, two) = (RowId::new(), RowId::new());
        let mut chat = with_rows([
            Row::new(What::Question(Question::new("![mine](mine.png)"))),
            finished(&one, "![a](a.png)"),
            finished(&two, "no picture"),
        ]);
        let mut reader = Reader::default();
        let answers = reader.look(&chat);
        assert_eq!(answers.len(), 1, "a question shows none");
        assert_eq!(answers[0].id, one);
        assert!(answers[0].ended.is_some());
        assert!(Arc::ptr_eq(&reader.look(&chat)[0].names, &answers[0].names));

        chat.rows = Arc::default();
        reader.forget_the_rest(&chat);
        assert!(reader.known.is_empty());
    }

    /// A folder with files in it, and a runtime that reads them.
    struct Project {
        folder: tempfile::TempDir,
        runtime: ActorRuntime,
    }

    impl Project {
        async fn with(files: &[(&str, &[u8])]) -> Self {
            let folder = tempfile::tempdir().expect("there is room for a folder");
            for (path, bytes) in files {
                let path = folder.path().join(path);
                let above = path.parent().expect("it is in the folder");
                std::fs::create_dir_all(above).expect("the folder is made");
                std::fs::write(path, bytes).expect("it is written");
            }
            let runtime = ActonApp::launch_async().await;
            Self { folder, runtime }
        }

        async fn pictures(&mut self, chat: watch::Receiver<View>) -> Feed {
            let files = ProjectFilesConfig::new(self.folder.path());
            let files = ProjectFiles::start(&mut self.runtime, files).await;
            let config = PicturesConfig::of(chat).in_folder(self.folder.path(), files);
            let feed = config.feed();
            ChatPictures::start(&mut self.runtime, config).await;
            feed
        }

        async fn close(mut self) {
            self.runtime.shutdown_all().await.expect("it stops");
        }
    }

    /// Waits until the pictures of `id` look the way `seen` says.
    async fn until(feed: &mut Feed, id: &RowId, seen: impl Fn(&[Hung]) -> bool) -> Arc<[Hung]> {
        tokio::time::timeout(PATIENCE, async {
            loop {
                if let Some(hung) = feed.latest().of(id).filter(|hung| seen(hung)) {
                    return Arc::clone(hung);
                }
                assert!(feed.changed().await, "the pictures went away");
            }
        })
        .await
        .expect("the pictures are read in time")
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_pictures_of_a_chat_are_read_from_its_folder() {
        let mut project = Project::with(&[
            ("out/my plot.png", &png(3, 2)[..]),
            ("notes.png", b"only words"),
            ("notes.txt", b"only words"),
        ])
        .await;
        let id = RowId::new();
        let text = "![a](out/my%20plot.png) ![b](notes.png) ![c](notes.txt) ![d](later.png)";
        let (chat, view) = watch::channel(arriving(&id, text));
        let mut feed = project.pictures(view).await;
        let is_read = |hung: &[Hung]| matches!(hung[0].standing, Standing::Shown(_));
        let hung = until(&mut feed, &id, is_read).await;
        assert_eq!(hung.len(), 4);
        let path = Path::new("out").join("my plot.png");
        assert_eq!(Path::new(&*hung[0].path), path);

        // A tool makes the last one before the answer is over.
        std::fs::write(project.folder.path().join("later.png"), png(5, 5)).expect("it is written");
        chat.send_replace(with_rows([finished(&id, text)]));
        let all_are_read = |hung: &[Hung]| {
            let is_open = |one: &Hung| one.standing == Standing::Awaited;
            !hung.iter().any(is_open)
        };
        let hung = until(&mut feed, &id, all_are_read).await;
        assert!(matches!(&hung[0].standing, Standing::Shown(one) if one.bytes() == png(3, 2)));
        let no_picture = NotShown::Refused(WhyLeftOut::NotAPicture);
        assert_eq!(hung[1].standing, Standing::Not(no_picture));
        assert_eq!(hung[2].standing, Standing::Not(NotShown::Missing));
        assert!(matches!(&hung[3].standing, Standing::Shown(one) if one.bytes() == png(5, 5)));
        assert!(hung.iter().all(|one| !one.changed));
        project.close().await;
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_link_that_leads_out_of_the_folder_is_not_followed() {
        let elsewhere = tempfile::tempdir().expect("there is room for a folder");
        let secret = elsewhere.path().join("secret.png");
        std::fs::write(&secret, png(1, 1)).expect("it is written");
        let mut project = Project::with(&[]).await;
        let link = project.folder.path().join("mine.png");
        std::os::unix::fs::symlink(&secret, link).expect("it is linked");
        let id = RowId::new();
        let (_chat, view) = watch::channel(with_rows([finished(&id, "![a](mine.png)")]));
        let mut feed = project.pictures(view).await;
        let is_read = |hung: &[Hung]| hung[0].standing != Standing::Awaited;
        let hung = until(&mut feed, &id, is_read).await;
        let outside = NotShown::Refused(WhyLeftOut::OutOfReach);
        assert_eq!(hung[0].standing, Standing::Not(outside));
        project.close().await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_chat_that_works_in_no_folder_says_so_of_each_picture() {
        let mut project = Project::with(&[]).await;
        let id = RowId::new();
        let (_chat, view) = watch::channel(with_rows([finished(&id, "![a](a.png)")]));
        let config = PicturesConfig::of(view);
        let mut feed = config.feed();
        ChatPictures::start(&mut project.runtime, config).await;
        let hung = until(&mut feed, &id, |_| true).await;
        assert_eq!(hung[0].standing, Standing::Not(NotShown::NoFolder));
        project.close().await;
    }
}
