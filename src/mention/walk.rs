//! Walking a folder for the files a person may point at.

use super::pictures::looks_like_a_picture;
use super::rank::MatchKind;
use crate::tools::builtins::has_cache_tag;
use crate::tools::security::PathValidator;
use ignore::{DirEntry, WalkBuilder, WalkState};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tokio::sync::mpsc;

/// How often a walk hands over what it has, so the first matches can be
/// shown before it ends.
const HAND_OVER: Duration = Duration::from_millis(100);
/// The most entries one thread of a walk holds back.
const HELD: usize = 1000;

/// How much of the folder the matches were taken from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Coverage {
    /// The first walk is still going. More may come.
    #[default]
    Walking,
    /// All of it.
    Whole,
    /// The walk stopped at its limit, so some files are not listed.
    StoppedAt {
        /// How many files and folders are listed.
        entries: usize,
    },
}

/// One file or folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Entry {
    /// Its path below the folder, with `/` between the names.
    pub path: Box<str>,
    pub kind: MatchKind,
    /// When it last changed, if the file system says.
    pub changed: Option<SystemTime>,
}

/// How far a walk goes.
#[derive(Debug, Clone, Copy)]
pub(super) struct Limits {
    pub entries: usize,
    pub time: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            entries: 200_000,
            time: Duration::from_secs(10),
        }
    }
}

/// The folder as the file tools see it.
#[derive(Debug, Clone)]
pub(super) struct Reach {
    /// Resolved, so that every path below it that has no link is resolved
    /// too.
    root: PathBuf,
    validator: PathValidator,
    kept_out: Vec<PathBuf>,
}

impl Reach {
    /// Reads the file system, so not for a handler.
    pub(super) fn new(folder: &Path, kept_out: &[PathBuf]) -> std::io::Result<Self> {
        let root = folder.canonicalize()?;
        let validator = PathValidator::scoped(root.clone()).with_kept_out(kept_out.to_vec());
        Ok(Self {
            kept_out: validator.kept_out(),
            root,
            validator,
        })
    }

    pub(super) fn root(&self) -> &Path {
        &self.root
    }

    pub(super) const fn validator(&self) -> &PathValidator {
        &self.validator
    }

    /// Whether the file tools would refuse `entry`. Resolving every path of
    /// a big folder would take longer than walking it, so only a link is
    /// resolved: nothing else can lead elsewhere.
    fn refuses(&self, entry: &DirEntry) -> bool {
        let path = entry.path();
        if entry.path_is_symlink() {
            return self.validator.validate(path).is_err();
        }
        let below = path.strip_prefix(&self.root).unwrap_or(path);
        self.validator.denied_pattern_in(below).is_some()
            || self.kept_out.iter().any(|kept| path.starts_with(kept))
    }

    /// The entry as it is listed. `None` for the folder itself, for a link
    /// to a folder, which isn't entered, and for a name that isn't text,
    /// which a message can't carry.
    fn listed(&self, entry: &DirEntry) -> Option<Entry> {
        let path = entry.path();
        let below = path.strip_prefix(&self.root).ok()?.to_str()?;
        if below.is_empty() {
            return None;
        }
        let found = if entry.path_is_symlink() {
            // Follows the link.
            path.metadata().ok().filter(|to| to.is_file())
        } else {
            entry.metadata().ok()
        }?;
        let kind = if found.is_dir() {
            MatchKind::Folder
        } else if !found.is_file() {
            return None;
        } else if looks_like_a_picture(path) {
            MatchKind::Picture
        } else {
            MatchKind::File
        };
        let below = if std::path::MAIN_SEPARATOR == '/' {
            below.into()
        } else {
            below.replace(std::path::MAIN_SEPARATOR, "/").into()
        };
        Some(Entry {
            path: below,
            kind,
            changed: found.modified().ok(),
        })
    }
}

/// What one thread of a walk has not handed over yet.
struct Share {
    held: Vec<Entry>,
    since: Instant,
    to: mpsc::Sender<Vec<Entry>>,
}

impl Share {
    fn hand_over(&mut self) -> Result<(), ()> {
        self.since = Instant::now();
        if self.held.is_empty() {
            return Ok(());
        }
        let held = std::mem::take(&mut self.held);
        self.to.blocking_send(held).map_err(|_| ())
    }
}

impl Drop for Share {
    fn drop(&mut self) {
        let _nobody_left_to_tell = self.hand_over();
    }
}

/// Walks the folder and sends what it finds to `to`, a part at a time. Ends
/// early when nobody receives any more. Blocks.
///
/// What git ignores is left out, and so are cache folders and what the file
/// tools refuse. Links are not followed.
pub(super) fn walk(reach: &Arc<Reach>, limits: Limits, to: &mpsc::Sender<Vec<Entry>>) -> Coverage {
    let deadline = Instant::now() + limits.time;
    let listed = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    let inside = Arc::clone(reach);
    WalkBuilder::new(reach.root())
        .hidden(false)
        .filter_entry(move |entry| {
            entry.depth() == 0
                || !inside.refuses(entry)
                    && !(entry.file_type().is_some_and(|kind| kind.is_dir())
                        && has_cache_tag(entry.path()))
        })
        .build_parallel()
        .run(|| {
            let mut share = Share {
                held: Vec::new(),
                since: Instant::now(),
                to: to.clone(),
            };
            let (listed, stopped) = (&listed, &stopped);
            Box::new(move |entry| {
                if to.is_closed() {
                    return WalkState::Quit;
                }
                if Instant::now() >= deadline {
                    stopped.store(true, Ordering::Relaxed);
                    return WalkState::Quit;
                }
                // An unreadable entry is no reason to give up on the others.
                let Some(entry) = entry.ok().and_then(|entry| reach.listed(&entry)) else {
                    return WalkState::Continue;
                };
                if listed.fetch_add(1, Ordering::Relaxed) >= limits.entries {
                    stopped.store(true, Ordering::Relaxed);
                    return WalkState::Quit;
                }
                share.held.push(entry);
                let due = share.held.len() >= HELD || share.since.elapsed() >= HAND_OVER;
                if due && share.hand_over().is_err() {
                    return WalkState::Quit;
                }
                WalkState::Continue
            })
        });
    if stopped.into_inner() {
        let entries = listed.into_inner().min(limits.entries);
        Coverage::StoppedAt { entries }
    } else {
        Coverage::Whole
    }
}
