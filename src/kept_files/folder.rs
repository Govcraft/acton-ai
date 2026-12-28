//! One conversation's kept files on disk: the contents, and the list of
//! what each turn changed.
//!
//! ```text
//! kept/<conversation>/open.lock      held while the conversation is open
//!                     of.json        which database its session is in
//!                     changes.jsonl  the list, a line for each thing
//!                     contents/<digest>
//! ```
//!
//! Everything here blocks, and is called from a thread that may.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};

use super::{Digest, NotKept};
use crate::owner_only;
use crate::types::TurnId;

const CHANGES: &str = "changes.jsonl";
const CONTENTS: &str = "contents";
const OF: &str = "of.json";

/// Which database the conversation's session is in.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Of {
    /// With links resolved. `None` when nobody said.
    #[serde(default)]
    pub(super) database: Option<PathBuf>,
}

/// A file as it was found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "is", rename_all = "snake_case")]
pub(super) enum Found {
    /// Nothing is there.
    Absent,
    /// A file with this content.
    File {
        digest: Digest,
        /// Its permission bits, where the system has them.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mode: Option<u32>,
    },
    /// Something whose content was not taken.
    NotKept { why: NotKept },
}

impl Found {
    /// Whether both are known to be the same: both absent, or the same
    /// content.
    pub(super) fn same_as(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Absent, Self::Absent) => true,
            (Self::File { digest: one, .. }, Self::File { digest: other, .. }) => one == other,
            _ => false,
        }
    }

    pub(super) const fn digest(&self) -> Option<&Digest> {
        match self {
            Self::File { digest, .. } => Some(digest),
            Self::Absent | Self::NotKept { .. } => None,
        }
    }
}

/// Who left a file as it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum LeftBy {
    /// A tool that names the file it writes.
    Model,
    /// A command that ran after such a tool.
    Command,
}

/// A line of the list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "what", rename_all = "snake_case")]
pub(super) enum Line {
    /// Changes of this turn are kept from here on.
    Began {
        turn: TurnId,
        /// It is no turn: a person went back, and files were put back.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        going_back: bool,
        /// The turn that the files went back to before.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        before: Option<TurnId>,
    },
    /// A tool is about to change `path`, which was like this.
    Changing {
        turn: TurnId,
        path: PathBuf,
        was: Found,
        /// Who had left it like this, when a going back changes it and the
        /// list knew. Another chat's list can lack the turn that did.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        left_by: Option<LeftBy>,
    },
    /// The tool is done, and `path` is like this.
    Changed {
        turn: TurnId,
        path: PathBuf,
        now: Found,
    },
    /// A command ran, or another tool that may have changed files.
    Ran { turn: TurnId },
    /// `path` was as the model left it when a command began, and was like
    /// this when it ended.
    Touched {
        turn: TurnId,
        path: PathBuf,
        now: Found,
    },
}

impl Line {
    pub(super) const fn turn(&self) -> &TurnId {
        match self {
            Self::Began { turn, .. }
            | Self::Changing { turn, .. }
            | Self::Changed { turn, .. }
            | Self::Ran { turn }
            | Self::Touched { turn, .. } => turn,
        }
    }

    /// The content this line needs, which is that of a file before it was
    /// changed. What a tool wrote is only recognized, never put back.
    fn content(&self) -> Option<&Digest> {
        match self {
            Self::Changing { was, .. } => was.digest(),
            _ => None,
        }
    }
}

/// A conversation's folder.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Folder {
    pub(super) path: PathBuf,
    /// The largest file whose content is kept, in bytes.
    pub(super) file_limit: u64,
}

impl Folder {
    pub(super) fn new(path: PathBuf, file_limit: u64) -> Self {
        Self { path, file_limit }
    }

    // -- What is there -----------------------------------------------------

    /// The list. Empty when there is none. A line that can't be read, such
    /// as the last one of a program that was killed, is passed over.
    pub(super) fn lines(&self) -> io::Result<Vec<Line>> {
        let file = match File::open(self.path.join(CHANGES)) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut lines = Vec::new();
        for line in BufReader::new(file).split(b'\n') {
            lines.extend(serde_json::from_slice(&line?));
        }
        Ok(lines)
    }

    /// The contents that are there, with their size.
    pub(super) fn contents(&self) -> HashMap<Digest, std::fs::Metadata> {
        let Ok(entries) = std::fs::read_dir(self.path.join(CONTENTS)) else {
            return HashMap::new();
        };
        entries
            .flatten()
            .filter_map(|entry| {
                let digest = Digest::from_name(entry.file_name().to_str()?)?;
                let about = entry.metadata().ok()?;
                about.is_file().then_some((digest, about))
            })
            .collect()
    }

    pub(super) fn content_file(&self, digest: &Digest) -> PathBuf {
        self.path.join(CONTENTS).join(digest.as_str())
    }

    /// Which database the conversation belongs to, when it says.
    pub(super) fn of(&self) -> Option<Of> {
        serde_json::from_slice(&std::fs::read(self.path.join(OF)).ok()?).ok()
    }

    /// When something was last kept here. `None` when that can't be told.
    pub(super) fn last_kept(&self) -> Option<SystemTime> {
        [CHANGES, OF]
            .iter()
            .filter_map(|name| std::fs::metadata(self.path.join(name)).ok())
            .filter_map(|about| about.modified().ok())
            .max()
    }

    pub(super) fn say_of(&self, of: &Of) -> io::Result<()> {
        if self.of().as_ref() == Some(of) {
            return Ok(());
        }
        self.write_whole(&self.path.join(OF), &serde_json::to_vec(of)?)
    }

    // -- Keeping -----------------------------------------------------------

    /// Adds lines to the end of the list, all of them or none that counts.
    pub(super) fn add(&self, lines: &[Line]) -> io::Result<()> {
        if lines.is_empty() {
            return Ok(());
        }
        owner_only::create_dir_all(&self.path)?;
        let mut list = owner_only::options()
            .create(true)
            .append(true)
            .read(true)
            .open(self.path.join(CHANGES))?;
        let mut text = Vec::new();
        // After a line that was cut off, a new one starts on its own.
        if !ends_a_line(&mut list)? {
            text.push(b'\n');
        }
        for line in lines {
            serde_json::to_writer(&mut text, line)?;
            text.push(b'\n');
        }
        list.write_all(&text)
    }

    /// Takes `turn` off the list, from its first line on. It is the last
    /// one. This needs no room on the disk.
    pub(super) fn unlist(&self, turn: &TurnId) -> io::Result<()> {
        let list = self.path.join(CHANGES);
        let mut at = 0;
        for line in BufReader::new(File::open(&list)?).split(b'\n') {
            let line = line?;
            let of = serde_json::from_slice::<Line>(&line).ok();
            if of.is_some_and(|line| line.turn() == turn) {
                return File::options().write(true).open(&list)?.set_len(at);
            }
            at += line.len() as u64 + 1;
        }
        Ok(())
    }

    /// Looks at `path` and keeps the content of a file that is there.
    /// `in_time` is asked once the content is in hand: when it says no, the
    /// file may have changed meanwhile and nothing is kept.
    pub(super) fn keep(&self, path: &Path, in_time: impl FnOnce() -> bool) -> Found {
        let read = read(path, self.file_limit);
        if !in_time() {
            return Found::NotKept {
                why: NotKept::TooSlow,
            };
        }
        match read {
            Err(found) => found,
            Ok((bytes, mode)) => {
                let digest = Digest::of(&bytes);
                match self.keep_content(&digest, &bytes) {
                    Ok(()) => Found::File { digest, mode },
                    Err(error) => Found::NotKept {
                        why: NotKept::from_write(&error),
                    },
                }
            }
        }
    }

    /// Looks at `path` without keeping anything.
    pub(super) fn look(&self, path: &Path) -> Found {
        match read(path, self.file_limit) {
            Err(found) => found,
            Ok((bytes, mode)) => Found::File {
                digest: Digest::of(&bytes),
                mode,
            },
        }
    }

    fn keep_content(&self, digest: &Digest, bytes: &[u8]) -> io::Result<()> {
        let to = self.content_file(digest);
        if to.is_file() {
            return Ok(());
        }
        owner_only::create_dir_all(&self.path.join(CONTENTS))?;
        self.write_whole(&to, bytes)
    }

    /// Writes a file that is there whole or not at all.
    fn write_whole(&self, to: &Path, bytes: &[u8]) -> io::Result<()> {
        owner_only::create_dir_all(&self.path)?;
        let new = to.with_extension(format!("{}.new", std::process::id()));
        let written = owner_only::options()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&new)
            .and_then(|mut file| file.write_all(bytes))
            .and_then(|()| std::fs::rename(&new, to));
        if written.is_err() {
            let _ = std::fs::remove_file(&new);
        }
        written
    }

    /// Takes the lines and contents of `turns` from another conversation.
    /// Turns that are here already are passed over, so asking twice is safe.
    /// Returns how many turns came along.
    pub(super) fn copy_from(&self, from: &Self, turns: &[TurnId]) -> io::Result<usize> {
        let mut here = turns_of(&self.lines()?);
        here.retain(|turn| turns.contains(turn));
        let lines: Vec<Line> = from
            .lines()?
            .into_iter()
            .filter(|line| turns.contains(line.turn()) && !here.contains(line.turn()))
            .collect();
        // Contents first: a list never names one that is not there.
        for digest in lines.iter().filter_map(Line::content) {
            let (there, to) = (from.content_file(digest), self.content_file(digest));
            if to.is_file() || !there.is_file() {
                continue;
            }
            owner_only::create_dir_all(&self.path.join(CONTENTS))?;
            // A content is never written to again, so both can have it.
            if std::fs::hard_link(&there, &to).is_err() {
                self.write_whole(&to, &std::fs::read(&there)?)?;
            }
        }
        self.add(&lines)?;
        Ok(turns_of(&lines).len())
    }

    // -- Removing ----------------------------------------------------------

    /// Takes `turns` off the list, and removes the contents that no turn
    /// that is left needs.
    pub(super) fn drop_turns(&self, turns: &HashSet<TurnId>) -> io::Result<()> {
        let mut lines = self.lines()?;
        lines.retain(|line| !turns.contains(line.turn()));
        let mut text = Vec::new();
        for line in &lines {
            serde_json::to_writer(&mut text, line)?;
            text.push(b'\n');
        }
        let list = self.path.join(CHANGES);
        if lines.is_empty() {
            gone(std::fs::remove_file(&list))?;
        } else {
            self.write_whole(&list, &text)?;
        }
        let needed: BTreeSet<&Digest> = lines.iter().filter_map(Line::content).collect();
        for digest in self.contents().keys() {
            if !needed.contains(digest) {
                gone(std::fs::remove_file(self.content_file(digest)))?;
            }
        }
        Ok(())
    }

    /// Removes the list and every content. The lock file stays. Returns
    /// how many turns had changes kept.
    pub(super) fn clear(&self) -> io::Result<usize> {
        let turns = turns_of(&self.lines().unwrap_or_default()).len();
        gone(std::fs::remove_file(self.path.join(CHANGES)))?;
        gone(std::fs::remove_dir_all(self.path.join(CONTENTS)))?;
        gone(std::fs::remove_file(self.path.join(OF)))?;
        Ok(turns)
    }

    /// Whether nothing is kept here.
    pub(super) fn is_empty(&self) -> bool {
        !self.path.join(CHANGES).exists()
    }
}

/// The turns whose changes are all on the list, the first one first. A turn
/// that was [taken off](Folder::unlist) and changed more files afterwards
/// has lines, and no beginning.
pub(super) fn turns_of(lines: &[Line]) -> Vec<TurnId> {
    let mut turns: Vec<TurnId> = Vec::new();
    for line in lines {
        if let Line::Began { turn, .. } = line {
            if !turns.contains(turn) {
                turns.push(turn.clone());
            }
        }
    }
    turns
}

/// The contents each turn on a list needs.
pub(super) fn needs(lines: &[Line]) -> HashMap<TurnId, BTreeSet<Digest>> {
    let mut needs: HashMap<TurnId, BTreeSet<Digest>> = HashMap::new();
    for line in lines {
        let of_turn = needs.entry(line.turn().clone()).or_default();
        of_turn.extend(line.content().cloned());
    }
    needs
}

/// What is already gone is as good as removed.
fn gone(removed: io::Result<()>) -> io::Result<()> {
    match removed {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

fn ends_a_line(list: &mut File) -> io::Result<bool> {
    use std::io::{Seek as _, SeekFrom};
    if list.metadata()?.len() == 0 {
        return Ok(true);
    }
    list.seek(SeekFrom::End(-1))?;
    let mut last = [0];
    list.read_exact(&mut last)?;
    Ok(last == *b"\n")
}

/// The bytes and permission bits of the file at `path`, or what is there
/// instead. A link is not followed: the caller resolved the path.
fn read(path: &Path, limit: u64) -> Result<(Vec<u8>, Option<u32>), Found> {
    let not = |why| Found::NotKept { why };
    let about = match std::fs::symlink_metadata(path) {
        Ok(about) => about,
        Err(error) if is_absent(&error) => return Err(Found::Absent),
        Err(_) => return Err(not(NotKept::Unreadable)),
    };
    // Opening something else, such as a pipe, could wait forever.
    if !about.is_file() {
        return Err(not(NotKept::NotAFile));
    }
    if about.len() > limit {
        return Err(not(NotKept::TooLarge));
    }
    let mut bytes = Vec::new();
    File::open(path)
        // It may have grown since.
        .and_then(|file| file.take(limit + 1).read_to_end(&mut bytes))
        .map_err(|_| not(NotKept::Unreadable))?;
    if bytes.len() as u64 > limit {
        return Err(not(NotKept::TooLarge));
    }
    Ok((bytes, mode(&about)))
}

/// Nothing is at a path, also when a folder on the way is missing or is a
/// file.
fn is_absent(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
    )
}

#[cfg(unix)]
fn mode(about: &std::fs::Metadata) -> Option<u32> {
    use std::os::unix::fs::PermissionsExt as _;
    Some(about.permissions().mode() & 0o7777)
}

#[cfg(not(unix))]
fn mode(_about: &std::fs::Metadata) -> Option<u32> {
    None
}
