//! What a chat knows of the files that it could replace.
//!
//! `write_file` puts a new file in place of an old one. A model that never
//! read the old one, or read it before somebody else changed it, would lose
//! what it doesn't know of. [`KnownFiles`] is an actor beside one
//! conversation that hears what the file tools read and wrote, and with it
//! `write_file` refuses to replace
//!
//! - a file that the chat has not read,
//! - one of which it read only a part,
//! - one that changed since it was read or written here.
//!
//! The refusal says what to do. A file that is new or empty is written
//! without a question, and `edit_file` needs none of this: it names the text
//! that it replaces. When that text isn't in a file that the chat has read,
//! the model hears so before a person is asked about the edit.
//!
//! What a file held is not kept, only a hash of it. A conversation that is
//! opened again begins with nothing known.
//!
//! The record of a turn has a [`KnownFile`] for each file of which the chat
//! knew something when the turn began. Who makes the turn again, as `/again`
//! and evaluations do, starts the run with these, so that it faces what the
//! turn faced. That is about the files as the run finds them, and not about
//! what they held then: the turn itself may have changed them since.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use acton_reactive::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::tell;
use crate::types::TaskId;

/// How long a call waits for the actor, which does nothing that takes time.
const LONGEST_WAIT: Duration = Duration::from_secs(5);

/// The longest line that `read_file` shows whole, in bytes.
pub(crate) const LONGEST_LINE: usize = 2000;

/// Where a file tool finds what is known, beside what the model sent. Its
/// result says what it saw when it is there.
const KNOWS_ARG: &str = "_known";

/// Where a tool's result says what the tool [saw](Seen).
const SEEN_KEY: &str = "_seen";

/// What names a file's content.
pub(crate) fn hash_of(content: &[u8]) -> String {
    blake3::hash(content).to_hex().to_string()
}

/// The [hash](hash_of) of the file at `path`, when there is one. It is read in
/// pieces, since it can be a very long log.
fn hash_at(path: &Path) -> Option<String> {
    let is_file = std::fs::metadata(path).is_ok_and(|about| about.is_file());
    let file = is_file.then(|| std::fs::File::open(path))?.ok()?;
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(file).ok()?;
    Some(hasher.finalize().to_hex().to_string())
}

/// What tells without reading it that a file is as it was.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Stamp {
    len: u64,
    written: SystemTime,
    /// On Unix its number, and when anything about it changed last, which no
    /// program can set.
    inode: (u64, i64, i64),
}

impl Stamp {
    fn of(path: &Path) -> Option<Self> {
        let about = std::fs::metadata(path).ok()?;
        #[cfg(unix)]
        let inode = {
            use std::os::unix::fs::MetadataExt as _;
            (about.ino(), about.ctime(), about.ctime_nsec())
        };
        #[cfg(not(unix))]
        let inode = (0, 0, 0);
        Some(Self {
            len: about.len(),
            written: about.modified().ok()?,
            inode,
        })
    }

    /// Whether another change would show. One in the same moment as the last
    /// has the same time on some disks.
    fn is_old_enough(&self) -> bool {
        self.written
            .elapsed()
            .is_ok_and(|since| since >= Duration::from_secs(3))
    }
}

/// The hashes of files as they were when they were last hashed.
type Hashed = HashMap<PathBuf, (Stamp, String)>;

/// The same as [`hash_at`], from `hashed` where the file is as it was then,
/// and kept there.
fn hash_kept_in(hashed: &mut Hashed, path: &Path) -> Option<String> {
    let Some(stamp) = Stamp::of(path) else {
        hashed.remove(path);
        return None;
    };
    if let Some((_, hash)) = hashed.get(path).filter(|(was, _)| *was == stamp) {
        return Some(hash.clone());
    }
    hashed.remove(path);
    let hash = hash_at(path)?;
    let is_settled = stamp.is_old_enough() && Stamp::of(path).as_ref() == Some(&stamp);
    if is_settled {
        hashed.insert(path.to_path_buf(), (stamp, hash.clone()));
    }
    Some(hash)
}

/// What a chat knows of one file. It goes to `write_file` beside what the
/// model sent, and to the sandbox with that.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Knows {
    /// Nothing.
    #[default]
    Nothing,
    /// Some of its lines.
    Part {
        /// How many of them.
        lines: u64,
        /// How many there are.
        of: u64,
    },
    /// All of it, when it was this.
    Whole {
        /// The [hash](hash_of) of its content.
        hash: String,
    },
}

impl Knows {
    /// Why the file called `name` is not replaced that holds `content` now.
    /// `None` when it may be.
    pub(crate) fn refuses(&self, name: &str, content: &[u8]) -> Option<String> {
        if content.is_empty() {
            return None;
        }
        if matches!(self, Self::Whole { hash } if *hash == hash_of(content)) {
            return None;
        }
        // read_file can't show it, so asking for that would lead nowhere.
        let Ok(text) = std::str::from_utf8(content) else {
            return Some(format!(
                "{name} is there already and holds something other than text, so nothing was \
                 written. Write to a file with another name instead."
            ));
        };
        let too_long = text.lines().filter(|line| line.len() > LONGEST_LINE);
        Some(match self {
            Self::Whole { .. } => format!(
                "{name} has changed since you last read it, so nothing was written. Read it again \
                 with read_file, and then write it with what is new in it."
            ),
            Self::Part { lines, of } if lines + too_long.count() as u64 >= *of => format!(
                "{name} is there already, and some of its lines are too long for read_file to \
                 show whole, so nothing was written. Change a part of it with edit_file instead."
            ),
            Self::Part { lines, of } => format!(
                "{name} is there already, and you have read only {lines} of its {of} lines, so \
                 nothing was written. Read the rest with read_file first, or change only a part \
                 with edit_file."
            ),
            Self::Nothing => format!(
                "{name} is there already and you have not read it with read_file, so nothing was \
                 written. Read it first, and then write it or change a part with edit_file."
            ),
        })
    }

    /// `args` with this beside them, for one of the file tools. What the
    /// model wrote there itself goes.
    pub(crate) fn beside(&self, mut args: Value) -> Value {
        if let Value::Object(args) = &mut args {
            args.insert(KNOWS_ARG.to_string(), json!(self));
        }
        args
    }
}

/// What a file tool saw of a file. It comes back beside the tool's result,
/// and the model doesn't see it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Seen {
    pub(crate) path: PathBuf,
    /// The [hash](hash_of) of what it holds now.
    pub(crate) hash: String,
    pub(crate) how: How,
}

impl Seen {
    /// Puts this into `result`, for whoever ran the tool to take out.
    pub(crate) fn put_into(self, result: &mut Value) {
        if let Value::Object(result) = result {
            result.insert(SEEN_KEY.to_string(), json!(self));
        }
    }

    /// Takes what a tool saw out of its result.
    pub(crate) fn take_from(result: &mut Value) -> Option<Self> {
        let seen = result.as_object_mut()?.remove(SEEN_KEY)?;
        serde_json::from_value(seen).ok()
    }
}

/// How a tool came to see it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum How {
    /// These lines were read, counted from 1, the last one too.
    Read {
        first: u64,
        last: u64,
        of: u64,
        /// Lines too long to be shown whole.
        cut: Vec<u64>,
    },
    /// It was written whole.
    Written,
    /// A part was replaced, in what had this hash before.
    Edited { was: String },
}

/// A file of which the model knew something when its turn began. What the file
/// held is not in here.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct KnownFile {
    /// Where it is, from the folder the tools work in. Whole for a file
    /// outside of that.
    pub path: PathBuf,
    /// The BLAKE3 hash of what it held when the model last read or wrote it.
    pub hash: String,
    /// Whether it held something else by the time the turn began. The model
    /// has to read such a file again before it replaces it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub changed: bool,
    /// The lines that the model had read. `None` for all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read: Option<LinesRead>,
}

/// The lines of a file that a model read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LinesRead {
    /// How many lines the file had.
    pub of: u64,
    /// The first and the last one of each part, counted from 1.
    pub parts: Vec<(u64, u64)>,
}

/// What is known of a file.
#[derive(Debug)]
struct Known {
    hash: String,
    of: u64,
    /// The lines that were read, as ranges apart from each other and in
    /// order. `None` for all.
    lines: Option<Vec<(u64, u64)>>,
}

impl Known {
    fn says(&self) -> Knows {
        let whole = || Knows::Whole {
            hash: self.hash.clone(),
        };
        let Some(ranges) = &self.lines else {
            return whole();
        };
        let lines = ranges.iter().map(|(first, last)| last + 1 - first).sum();
        if lines >= self.of {
            return whole();
        }
        Knows::Part { lines, of: self.of }
    }
}

/// `ranges` with the lines from `first` to `last` too.
fn with(mut ranges: Vec<(u64, u64)>, first: u64, last: u64) -> Vec<(u64, u64)> {
    ranges.push((first, last));
    ranges.sort_unstable();
    let mut apart: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (first, last) in ranges {
        match apart.last_mut() {
            Some(before) if first <= before.1 + 1 => before.1 = before.1.max(last),
            _ => apart.push((first, last)),
        }
    }
    apart
}

/// Who read a file: a conversation from its start or from when it was
/// cleared, or an agent it handed a task to. What one of them read, the
/// others have not.
type Reader = TaskId;

/// To the actor: a tool saw a file.
#[acton_message]
struct FileSeen {
    by: Reader,
    seen: Seen,
}

/// Reply to [`FileSeen`].
#[acton_message]
struct FileNoted;

impl Request for FileSeen {
    type Response = FileNoted;
}

/// To the actor: what is known of this file?
#[acton_message]
struct AskWhatIsKnown {
    by: Reader,
    path: PathBuf,
}

/// Reply to [`AskWhatIsKnown`].
#[acton_message]
struct WhatIsKnown(Knows);

impl Request for AskWhatIsKnown {
    type Response = WhatIsKnown;
}

/// To the actor: what is known of every file?
#[acton_message]
struct AskForAll {
    by: Reader,
}

/// Reply to [`AskForAll`], with whole paths.
#[acton_message]
struct AllKnown {
    files: Vec<KnownFile>,
    hashed: Arc<Hashed>,
}

/// To the actor: these files were hashed since.
#[acton_message]
struct HashedSince(Arc<Hashed>);

impl Request for AskForAll {
    type Response = AllKnown;
}

/// To the actor: this was known before. The paths are whole.
#[acton_message]
struct KnownBefore {
    by: Reader,
    files: Vec<KnownFile>,
}

impl Request for KnownBefore {
    type Response = FileNoted;
}

#[acton_actor]
struct Keeper {
    files: HashMap<(Reader, PathBuf), Known>,
    /// So that not every turn reads every file again.
    hashed: Arc<Hashed>,
}

impl Keeper {
    /// In the order of their paths.
    fn all(&self, by: &Reader) -> Vec<KnownFile> {
        let theirs = self.files.iter().filter(|((reader, _), _)| reader == by);
        let mut all: Vec<KnownFile> = theirs
            .map(|((_, path), known)| KnownFile {
                path: path.clone(),
                hash: known.hash.clone(),
                changed: false,
                read: match known.says() {
                    Knows::Part { .. } => known.lines.clone().map(|parts| LinesRead {
                        of: known.of,
                        parts,
                    }),
                    _ => None,
                },
            })
            .collect();
        all.sort_by(|a, b| a.path.cmp(&b.path));
        all
    }

    fn knew(&mut self, by: &Reader, files: Vec<KnownFile>) {
        for KnownFile {
            path, hash, read, ..
        } in files
        {
            let (of, lines) = match read {
                Some(LinesRead { of, parts }) => {
                    let parts = parts.into_iter().filter(|(first, last)| first <= last);
                    let apart = parts.fold(Vec::new(), |all, (first, last)| with(all, first, last));
                    (of, Some(apart))
                }
                None => (0, None),
            };
            let known = Known { hash, of, lines };
            self.files.insert((by.clone(), path), known);
        }
    }

    fn sees(&mut self, by: Reader, seen: Seen) {
        let Seen { path, hash, how } = seen;
        let file = (by, path);
        let before = self.files.remove(&file);
        let known = match how {
            How::Written => Known {
                hash,
                of: 0,
                lines: None,
            },
            // All of it is known after an edit if it was before.
            How::Edited { was } => match before {
                Some(before)
                    if before.hash == was && matches!(before.says(), Knows::Whole { .. }) =>
                {
                    Known {
                        hash,
                        of: 0,
                        lines: None,
                    }
                }
                _ => return,
            },
            How::Read {
                first,
                last,
                of,
                cut,
            } => {
                let before = before.filter(|before| before.hash == hash);
                let mut lines = match before {
                    Some(whole) if whole.lines.is_none() => {
                        self.files.insert(file, whole);
                        return;
                    }
                    Some(part) => part.lines.unwrap_or_default(),
                    None => Vec::new(),
                };
                let mut from = first;
                for cut in cut.into_iter().chain([last + 1]) {
                    if cut > from {
                        lines = with(lines, from, cut - 1);
                    }
                    from = cut + 1;
                }
                Known {
                    hash,
                    of,
                    lines: Some(lines),
                }
            }
        };
        self.files.insert(file, known);
    }
}

/// What one conversation knows of the files it could replace.
///
/// The actor stops when the last copy of this is dropped, and with its
/// runtime.
#[derive(Clone, Debug)]
pub(crate) struct KnownFiles {
    keeper: Arc<Held>,
    reader: Reader,
}

/// The actor, for as long as somebody has a use for it.
#[derive(Debug)]
struct Held(ActorHandle);

impl Drop for Held {
    fn drop(&mut self) {
        tell::soon_while_running(&self.0, SystemSignal::Terminate);
    }
}

impl KnownFiles {
    /// Starts an actor that knows of no file yet.
    pub(crate) async fn start(runtime: &ActorRuntime) -> Self {
        let mut runtime = runtime.clone();
        let mut keeper = runtime.new_actor::<Keeper>();
        keeper
            .mutate_on::<FileSeen>(|actor, ctx| {
                let FileSeen { by, seen } = ctx.message().clone();
                actor.model.sees(by, seen);
                let asker = ctx.reply_envelope();
                Reply::pending(async move { tell::the_asker(&asker, FileNoted).await })
            })
            .mutate_on::<KnownBefore>(|actor, ctx| {
                let KnownBefore { by, files } = ctx.message().clone();
                actor.model.knew(&by, files);
                let asker = ctx.reply_envelope();
                Reply::pending(async move { tell::the_asker(&asker, FileNoted).await })
            })
            .mutate_on_sync::<HashedSince>(|actor, ctx| {
                actor.model.hashed = Arc::clone(&ctx.message().0);
            })
            .act_on::<AskForAll>(|actor, ctx| {
                let all = AllKnown {
                    files: actor.model.all(&ctx.message().by),
                    hashed: Arc::clone(&actor.model.hashed),
                };
                let asker = ctx.reply_envelope();
                Reply::pending(async move { tell::the_asker(&asker, all).await })
            })
            .act_on::<AskWhatIsKnown>(|actor, ctx| {
                let AskWhatIsKnown { by, path } = ctx.message().clone();
                let known = actor.model.files.get(&(by, path));
                let says = known.map(Known::says).unwrap_or_default();
                let asker = ctx.reply_envelope();
                Reply::pending(async move { tell::the_asker(&asker, WhatIsKnown(says)).await })
            });
        Self {
            keeper: Arc::new(Held(keeper.start().await)),
            reader: TaskId::new(),
        }
    }

    /// Starts an actor that knows what `files` say, whose paths are from
    /// `root`.
    async fn start_with(runtime: &ActorRuntime, files: &[KnownFile], root: Option<&Path>) -> Self {
        let this = Self::start(runtime).await;
        let root = root.map(acton_sandbox::resolved);
        let mut files = files.to_vec();
        let looking = tokio::task::spawn_blocking(move || {
            for file in &mut files {
                if let Some(root) = &root {
                    // A whole path stays as it is.
                    file.path = root.join(&file.path);
                }
                if let Some(now) = hash_at(&file.path).filter(|_| !file.changed) {
                    file.hash = now;
                }
            }
            files
        });
        let before = KnownBefore {
            by: this.reader.clone(),
            files: looking.await.unwrap_or_default(),
        };
        if let Err(error) = this.keeper.0.ask_with_timeout(before, LONGEST_WAIT).await {
            tracing::warn!(%error, "what was known of the files is not taken over");
        }
        this
    }

    /// Every file of which something is known, with its path from `root`.
    pub(crate) async fn all(&self, root: Option<&Path>) -> Option<Vec<KnownFile>> {
        let by = self.reader.clone();
        let asked = self
            .keeper
            .0
            .ask_with_timeout(AskForAll { by }, LONGEST_WAIT);
        let AllKnown { mut files, hashed } = asked.await.ok()?;
        let mut since = Hashed::clone(&hashed);
        let root = root.map(acton_sandbox::resolved);
        let looking = tokio::task::spawn_blocking(move || {
            for file in &mut files {
                let now = hash_kept_in(&mut since, &file.path);
                file.changed = now.is_some_and(|now| now != file.hash);
                let inside = root.as_ref().map(|root| file.path.strip_prefix(root));
                if let Some(Ok(inside)) = inside {
                    file.path = inside.to_path_buf();
                }
            }
            (files, since)
        });
        let (files, since) = looking.await.ok()?;
        if since != *hashed {
            self.keeper.0.send(HashedSince(Arc::new(since))).await;
        }
        Some(files)
    }

    /// The same for somebody else, who begins with nothing known: an agent
    /// that is handed a task, or the model once it has lost what it read.
    pub(crate) fn for_another(&self) -> Self {
        Self {
            keeper: Arc::clone(&self.keeper),
            reader: TaskId::new(),
        }
    }

    /// What is known of the file at `path`, which has every link resolved.
    /// An actor that is gone knows nothing.
    pub(crate) async fn of(&self, path: &Path) -> Knows {
        let asked = AskWhatIsKnown {
            by: self.reader.clone(),
            path: path.to_path_buf(),
        };
        match self.keeper.0.ask_with_timeout(asked, LONGEST_WAIT).await {
            Ok(WhatIsKnown(knows)) => knows,
            Err(error) => {
                tracing::warn!(%error, "it is not known which files were read");
                Knows::Nothing
            }
        }
    }

    /// A tool saw a file. Once this returns, the next call knows of it.
    pub(crate) async fn sees(&self, seen: Seen) {
        let by = self.reader.clone();
        let noted = FileSeen { by, seen };
        if let Err(error) = self.keeper.0.ask_with_timeout(noted, LONGEST_WAIT).await {
            tracing::warn!(%error, "a file that was read is not noted");
        }
    }
}

/// Whether a turn's `write_file` has to have read what it replaces.
#[derive(Clone, Debug, Default)]
pub(crate) enum ReadsFirst {
    /// It replaces any file.
    #[default]
    No,
    /// It knows what this turn read.
    InThisTurn,
    /// The same, and this was known when it began.
    After(Vec<KnownFile>),
    /// It knows what the conversation read.
    Knowing(KnownFiles),
}

impl ReadsFirst {
    /// For a turn that is made again. `known` is what its record says, and
    /// `None` where nobody noted it: then nothing is held against the model.
    pub(crate) fn as_before(known: Option<Vec<KnownFile>>) -> Self {
        known.map_or(Self::No, Self::After)
    }

    /// What the turn knows, with an actor of its own where it needs one.
    /// The turn's tools work in `root`.
    pub(crate) async fn known(
        self,
        runtime: &ActorRuntime,
        root: Option<&Path>,
    ) -> Option<KnownFiles> {
        match self {
            Self::No => None,
            Self::InThisTurn => Some(KnownFiles::start(runtime).await),
            Self::After(files) => Some(KnownFiles::start_with(runtime, &files, root).await),
            Self::Knowing(known) => Some(known),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_that_is_as_it_was_is_not_read_again() {
        let dir = tempfile::tempdir().expect("a folder");
        let path = dir.path().join("log.txt");
        std::fs::write(&path, "one").expect("written");
        let mut hashed = Hashed::new();
        let one = Some(hash_of(b"one"));
        assert_eq!(hash_kept_in(&mut hashed, &path), one);
        // Another change in this moment could have the same time.
        assert!(hashed.is_empty());

        let long_ago = SystemTime::now() - Duration::from_secs(60);
        let set = |path: &Path| {
            let file = std::fs::File::options().write(true).open(path);
            let file = file.expect("open");
            file.set_modified(long_ago).expect("set");
        };
        set(&path);
        assert_eq!(hash_kept_in(&mut hashed, &path), one);
        let kept = hashed.get_mut(&path).expect("it is kept");
        kept.1 = "as it was".to_string();
        let same = hash_kept_in(&mut hashed, &path);
        assert_eq!(same.as_deref(), Some("as it was"));

        // The same length and time, and not the same file.
        #[cfg(unix)]
        {
            std::fs::write(&path, "two").expect("written");
            set(&path);
            assert_eq!(hash_kept_in(&mut hashed, &path), Some(hash_of(b"two")));
        }
        std::fs::remove_file(&path).expect("removed");
        assert_eq!(hash_kept_in(&mut hashed, &path), None);
        assert!(hashed.is_empty());
    }

    fn read(hash: &str, lines: (u64, u64), of: u64, cut: &[u64]) -> Seen {
        let (first, last) = lines;
        let cut = cut.to_vec();
        seen(
            hash,
            How::Read {
                first,
                last,
                of,
                cut,
            },
        )
    }

    fn seen(hash: &str, how: How) -> Seen {
        Seen {
            path: "/a.txt".into(),
            hash: hash.to_string(),
            how,
        }
    }

    fn after(all: impl IntoIterator<Item = Seen>) -> Knows {
        let mut keeper = Keeper::default();
        let reader = TaskId::new();
        for one in all {
            keeper.sees(reader.clone(), one);
        }
        let known = keeper.files.get(&(reader, PathBuf::from("/a.txt")));
        known.map(Known::says).unwrap_or_default()
    }

    fn whole(hash: &str) -> Knows {
        let hash = hash.to_string();
        Knows::Whole { hash }
    }

    #[test]
    fn a_file_that_was_read_in_parts_is_known_once_all_of_it_was() {
        let (first, middle, last) = ((1, 4), (3, 7), (8, 10));
        let of = |lines| read("h", lines, 10, &[]);
        assert_eq!(after([]), Knows::Nothing);
        assert_eq!(
            after([of(last), of(first)]),
            Knows::Part { lines: 7, of: 10 }
        );
        assert_eq!(after([of(last), of(first), of(middle)]), whole("h"));
        // Parts of two files that were there one after the other are not one.
        let other = read("other", last, 10, &[]);
        let part = Knows::Part { lines: 3, of: 10 };
        assert_eq!(after([of(first), of(middle), other]), part);
        // Nor is a line that was not shown to its end.
        let cut = read("h", (1, 10), 10, &[1, 5]);
        assert_eq!(after([cut]), Knows::Part { lines: 8, of: 10 });
        // A part read once more takes nothing away.
        assert_eq!(after([read("h", (1, 10), 10, &[]), of(first)]), whole("h"));
    }

    #[test]
    fn what_was_written_is_known_and_what_was_edited_if_it_was_before() {
        let written = || seen("a", How::Written);
        let edited = |was: &str| {
            let was = was.to_string();
            seen("b", How::Edited { was })
        };
        assert_eq!(after([written()]), whole("a"));
        assert_eq!(after([written(), edited("a")]), whole("b"));
        assert_eq!(after([written(), edited("other")]), Knows::Nothing);
        assert_eq!(after([edited("a")]), Knows::Nothing);
        let part = read("a", (1, 2), 9, &[]);
        assert_eq!(after([part, edited("a")]), Knows::Nothing);
    }

    #[test]
    fn a_refusal_says_what_to_do() {
        let now = b"new";
        assert_eq!(Knows::Nothing.refuses("a.txt", b""), None);
        assert_eq!(whole(&hash_of(now)).refuses("a.txt", now), None);
        for (knows, says) in [
            (Knows::Nothing, "you have not read it with read_file"),
            (Knows::Part { lines: 2, of: 9 }, "only 2 of its 9 lines"),
            (whole("other"), "has changed since"),
        ] {
            let why = knows.refuses("a.txt", now).expect("it refuses");
            for part in [says, "a.txt", "read_file", "nothing was written"] {
                assert!(why.contains(part), "{part}: {why}");
            }
        }
    }

    #[test]
    fn a_file_that_cannot_be_read_whole_is_not_to_be_read_first() {
        let binary = Knows::Nothing.refuses("a.png", &[0xff, 0xfe]);
        assert!(binary.expect("it refuses").contains("another name"));
        let long = "x".repeat(LONGEST_LINE + 1);
        let text = format!("short\n{long}\n");
        let part = Knows::Part { lines: 1, of: 2 };
        let why = part.refuses("a.js", text.as_bytes()).expect("it refuses");
        assert!(
            why.contains("too long") && why.contains("edit_file"),
            "{why}"
        );
        // A line that was not asked for can still be read.
        let part = Knows::Part { lines: 1, of: 3 };
        let why = part.refuses("a.js", format!("short\n{text}").as_bytes());
        assert!(why.expect("it refuses").contains("Read the rest"));
    }

    #[tokio::test]
    async fn the_actor_answers_with_what_it_heard() {
        let mut runtime = ActonApp::launch_async().await;
        let known = KnownFiles::start(&runtime).await;
        let path = Path::new("/a.txt");
        assert_eq!(known.of(path).await, Knows::Nothing);
        known.sees(seen("a", How::Written)).await;
        assert_eq!(known.of(path).await, whole("a"));
        // An agent has to read for itself.
        let agent = known.for_another();
        assert_eq!(agent.of(path).await, Knows::Nothing);
        agent.sees(seen("b", How::Written)).await;
        assert_eq!(known.of(path).await, whole("a"));
        // The actor is there for as long as one of them is.
        let keeper = known.keeper.0.clone();
        drop(known);
        assert_eq!(agent.of(path).await, whole("b"));
        drop(agent);
        let gone = async {
            let asked = || AskWhatIsKnown {
                by: TaskId::new(),
                path: path.to_path_buf(),
            };
            while keeper.ask_with_timeout(asked(), LONGEST_WAIT).await.is_ok() {
                tokio::task::yield_now().await;
            }
        };
        let stopped = tokio::time::timeout(LONGEST_WAIT, gone).await;
        stopped.expect("nobody needs it any more");
        runtime.shutdown_all().await.expect("it stops");
    }
}
