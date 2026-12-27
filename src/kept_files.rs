//! Keeps the files a conversation's tools change as they were, so that a
//! person can go back.
//!
//! [`KeptFiles`] is an actor beside a program's conversations. Before
//! `write_file` or `edit_file` changes a file, a copy of it is made. The
//! list of a conversation's turns says for each file whether it is still as
//! the model left it.
//!
//! ```rust,no_run
//! use acton_ai::conversation::TurnOptions;
//! use acton_ai::kept_files::{KeepFilesOf, KeepTurnFiles, KeptFiles, KeptFilesConfig, ListChanges};
//! use acton_ai::prelude::*;
//!
//! # async fn example(ai: ActonAI, conv: Conversation) -> anyhow::Result<()> {
//! let config = KeptFilesConfig::new("/home/me/app/kept").with_limit_mb(200);
//! let kept = KeptFiles::start(ai.runtime(), config).await;
//!
//! let conversation = conv.id().clone();
//! kept.ask(KeepFilesOf::new(conversation.clone())).await?.result?;
//!
//! // Before each turn.
//! let turn = TurnId::new();
//! let mut options = TurnOptions::new().turn_id(turn.clone());
//! let files = kept.ask(KeepTurnFiles::new(conversation.clone(), turn)).await?;
//! if let Ok(files) = &files.result {
//!     options = options.keep_files(files);
//! }
//! conv.send_with("Split the parser into two files.", options).await?;
//!
//! let changes = kept.ask(ListChanges::new(conversation)).await?.result?;
//! for file in changes.last().iter().flat_map(|turn| &turn.files) {
//!     println!("{} {:?}", file.path.display(), file.now);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # What is not kept
//!
//! Nobody knows beforehand which files a shell command changes, so their
//! contents are not kept. [`TurnChanges::others`] counts such calls. When a
//! command changes a file that the model had written before, going back can
//! still restore it, and the list says [`FileNow::CommandToo`].
//!
//! A turn that is not on the list is one nobody kept, or one that the limit
//! has removed. That is not the same as a turn that changed nothing: say so.
//!
//! # What is in the copies
//!
//! Whatever was in the files, keys included. They are not cleaned, or they
//! could not be put back. On Linux and macOS only their owner can read them.
//! Close the folder to the model's file tools with
//! [`ActonAIBuilder::shield_from_tools`](crate::facade::ActonAIBuilder::shield_from_tools).

mod actor;
mod chat;
mod folder;
mod limit;
mod put_back;
mod state;
mod step;

pub use actor::{
    ChangesListed, CopyKept, FilesPutBack, ForgetKept, KeepFilesOf, KeepTurnFiles, KeptCopied,
    KeptFiles, KeptFilesConfig, KeptFilesOpened, KeptFilesRemoved, KeptForgotten, KeptLetGone,
    LetGoOfFiles, ListChanges, Named, PutBack, PutBackFile, Restored, SessionsIn, TurnFilesReady,
    DEFAULT_FILE_LIMIT_MB, DEFAULT_KEPT_LIMIT_MB,
};
pub use step::TurnFiles;

pub(crate) use limit::remove as remove_kept;

use std::fmt;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::types::{ConversationId, TurnId};

/// Names a file's content.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct Digest(String);

impl Digest {
    pub(crate) fn of(bytes: &[u8]) -> Self {
        Self(blake3::hash(bytes).to_hex().to_string())
    }

    /// The digest a file of contents is named after.
    fn from_name(name: &str) -> Option<Self> {
        let hex = |byte: u8| matches!(byte, b'0'..=b'9' | b'a'..=b'f');
        (name.len() == 64 && name.bytes().all(hex)).then(|| Self(name.to_string()))
    }

    /// The digest as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A digest read from a list names a file, so it must be one.
impl TryFrom<String> for Digest {
    type Error = &'static str;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        Self::from_name(&text).ok_or("not a digest")
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// What one turn changed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TurnChanges {
    /// The turn. What an agent did for it is counted here too.
    pub turn: TurnId,
    /// Whether this is no turn but a [going back](PutBack), which is on the
    /// list so that it can be undone.
    pub going_back: bool,
    /// The files its tools wrote, in the order of the first change. A file
    /// that is what it was before the turn is left out.
    pub files: Vec<FileChange>,
    /// What going back to before this turn is about: the files that it and
    /// all that came after it changed, a [going back](PutBack) included. A
    /// file that is what it was before the turn is left out. This is what
    /// [`PutBack`] goes by.
    pub with_later: Vec<FileChange>,
    /// How many of its tool calls may have changed files that nobody can
    /// name: shell commands, and tools of MCP servers and of the program.
    pub others: usize,
}

/// A file that a turn changed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FileChange {
    /// Where it is, with links resolved.
    pub path: PathBuf,
    /// What it was before the turn.
    pub was: FileWas,
    /// How it is now, for going back to before the turn.
    pub now: FileNow,
    /// The content it has now. `None` when it is gone or can't be read.
    pub seen: Option<Digest>,
}

/// What a file was before a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FileWas {
    /// It was there.
    There,
    /// The turn made it.
    Absent,
}

/// How a changed file is now, seen from before a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FileNow {
    /// As the model left it.
    AsLeft,
    /// As it was when a command ended that ran after the model wrote it.
    /// The command changed or removed it, or somebody else did while it ran.
    CommandToo,
    /// Somebody else changed it: the person, another chat or a program.
    ChangedSince,
    /// Somebody else removed it.
    Gone,
    /// What it was before the turn was not kept.
    NotKept(NotKept),
}

/// Why a file's content was not kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum NotKept {
    /// It is larger than [`KeptFilesConfig::file_limit_mb`].
    TooLarge,
    /// The disk was full.
    NoRoom,
    /// The copy could not be written.
    NotWritten,
    /// The file could not be read.
    Unreadable,
    /// It is a folder, a link, a device or the like.
    NotAFile,
    /// The copy was not made in time, and the tool did not wait for it.
    TooSlow,
}

impl NotKept {
    fn from_write(error: &std::io::Error) -> Self {
        match error.kind() {
            std::io::ErrorKind::StorageFull | std::io::ErrorKind::QuotaExceeded => Self::NoRoom,
            _ => Self::NotWritten,
        }
    }
}

/// Why a file was left as it is when others were put back.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum WhyLeft {
    /// Somebody else changed it, and the person did not
    /// [name](PutBack::and) it.
    ChangedSince,
    /// It is gone, and the person did not name it.
    Gone,
    /// It is not what the person was shown any more.
    ChangedAgain,
    /// What it was before the turn was not kept.
    NotKept(NotKept),
    /// What it is now could not be kept, so it could not have been undone.
    NowNotKept(NotKept),
    /// A link is on the way to it now, or in its place, so it would be
    /// written somewhere else.
    ThroughALink,
    /// It could not be written or removed.
    Failed {
        /// What the system said.
        why: String,
    },
}

/// Why something about kept files could not be done.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct KeptFilesError {
    /// What went wrong.
    pub kind: KeptFilesErrorKind,
}

/// The ways it can go wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeptFilesErrorKind {
    /// Nobody asked to keep this conversation's files.
    NotOpen {
        /// The conversation.
        conversation: ConversationId,
    },
    /// Another program has the conversation open.
    OpenElsewhere {
        /// The conversation.
        conversation: ConversationId,
    },
    /// The turn is not on the list: it was not kept, or it is forgotten.
    TurnNotKept {
        /// The turn.
        turn: TurnId,
    },
    /// A turn of the conversation can still change files. Wait until it is
    /// over: [`Conversation::sync`](crate::conversation::Conversation::sync)
    /// does.
    TurnRunning {
        /// The turn.
        turn: TurnId,
    },
    /// The folder could not be read or written.
    Folder {
        /// The conversation's folder.
        folder: PathBuf,
        /// What the system said.
        why: String,
    },
}

impl KeptFilesError {
    const fn new(kind: KeptFilesErrorKind) -> Self {
        Self { kind }
    }

    fn folder(folder: &std::path::Path, why: impl fmt::Display) -> Self {
        Self::new(KeptFilesErrorKind::Folder {
            folder: folder.to_path_buf(),
            why: why.to_string(),
        })
    }
}

impl fmt::Display for KeptFilesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            KeptFilesErrorKind::NotOpen { conversation } => {
                write!(f, "the files of {conversation} are not being kept")
            }
            KeptFilesErrorKind::OpenElsewhere { conversation } => {
                write!(f, "{conversation} is open in another program")
            }
            KeptFilesErrorKind::TurnNotKept { turn } => {
                write!(f, "it is not known what {turn} changed")
            }
            KeptFilesErrorKind::TurnRunning { turn } => {
                write!(f, "{turn} is still running")
            }
            KeptFilesErrorKind::Folder { folder, why } => {
                write!(f, "the kept files in {}: {why}", folder.display())
            }
        }
    }
}

impl std::error::Error for KeptFilesError {}
