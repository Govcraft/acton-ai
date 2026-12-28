//! Puts files back to how they were before a turn.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use super::folder::{Folder, Found, LeftBy, Line};
use super::state::{began, ways, Way};
use super::{
    Digest, FileNow, KeptFilesError, KeptFilesErrorKind, Named, NotKept, PutBack, PutBackFile,
    Restored, WhyLeft,
};
use crate::types::TurnId;

/// Puts back what `back` asks for, with what is kept in `folder`.
pub(super) fn put_back(folder: &Folder, back: &PutBack) -> Result<Restored, KeptFilesError> {
    let lines = folder.lines();
    let lines = lines.map_err(|error| KeptFilesError::folder(&folder.path, error))?;
    let Some(from) = began(&lines, &back.before) else {
        return Err(KeptFilesError::new(KeptFilesErrorKind::TurnNotKept {
            turn: back.before.clone(),
        }));
    };
    let mut going = GoingBack {
        folder,
        this: TurnId::new(),
        before: &back.before,
        began: false,
    };
    let mut restored = Restored::default();
    // From the first line on: what an earlier going back wrote can be what
    // somebody else had put there.
    let whole: HashMap<PathBuf, Way> = ways(&lines, 0).into_iter().collect();
    for (path, way) in ways(&lines, from) {
        let named = back.also.iter().find(|named| named.path == path);
        match going.one(&path, &way, whole.get(&path), named) {
            Ok(None) => {}
            Ok(Some(found)) => restored.put_back.push(PutBackFile { path, found }),
            Err(why) => restored.left.push((path, why)),
        }
    }
    restored.undo = (!restored.put_back.is_empty()).then_some(going.this);
    Ok(restored)
}

/// One going back. It is on the list like a turn, so that it can be undone.
struct GoingBack<'a> {
    folder: &'a Folder,
    this: TurnId,
    before: &'a TurnId,
    /// Whether it is on the list yet.
    began: bool,
}

impl GoingBack<'_> {
    /// Puts one file back, and says how it was found. `None` when it is as
    /// it was already.
    fn one(
        &mut self,
        path: &Path,
        way: &Way,
        whole: Option<&Way>,
        named: Option<&Named>,
    ) -> Result<Option<FileNow>, WhyLeft> {
        let there = self.folder.look(path);
        let Some(now) = way.now(&there) else {
            return Ok(None);
        };
        match (now, named) {
            (FileNow::NotKept(why), _) => return Err(WhyLeft::NotKept(why)),
            (_, Some(named)) if named.seen.as_ref() != there.digest() => {
                return Err(WhyLeft::ChangedAgain)
            }
            (FileNow::AsLeft | FileNow::CommandToo, _) | (_, Some(_)) => {}
            (FileNow::Gone, None) => return Err(WhyLeft::Gone),
            (FileNow::ChangedSince, None) => return Err(WhyLeft::ChangedSince),
        }
        if !leads_straight_to(path) {
            return Err(WhyLeft::ThroughALink);
        }
        let kept = self.folder.keep(path, || true);
        if let Found::NotKept { why } = kept {
            return Err(WhyLeft::NowNotKept(why));
        }
        if !kept.same_as(&there) {
            return Err(WhyLeft::ChangedAgain);
        }
        let left_by = whole.and_then(|whole| whole.left_by(&there));
        self.note(path, &there, left_by)
            .map_err(|error| WhyLeft::NowNotKept(NotKept::from_write(&error)))?;
        let done = self.replace(path, &way.was, &there);
        // Also when it failed: then it is what it was.
        let changed = Line::Changed {
            turn: self.this.clone(),
            path: path.to_path_buf(),
            now: self.folder.look(path),
        };
        if let Err(error) = self.folder.add(&[changed]) {
            tracing::warn!(%error, "a file that was put back could not be listed");
        }
        done.map(|()| Some(now))
    }

    /// Says on the list that `path` is about to be changed.
    fn note(&mut self, path: &Path, there: &Found, left_by: Option<LeftBy>) -> io::Result<()> {
        let mut lines = Vec::new();
        if !self.began {
            lines.push(Line::Began {
                turn: self.this.clone(),
                going_back: true,
                before: Some(self.before.clone()),
            });
        }
        lines.push(Line::Changing {
            turn: self.this.clone(),
            path: path.to_path_buf(),
            was: there.clone(),
            left_by,
        });
        self.folder.add(&lines)?;
        self.began = true;
        Ok(())
    }

    /// Makes `path` what it `was`, if it is still as it was found `there`.
    fn replace(&self, path: &Path, was: &Found, there: &Found) -> Result<(), WhyLeft> {
        let still = || match self.folder.look(path).same_as(there) {
            true => Ok(()),
            false => Err(WhyLeft::ChangedAgain),
        };
        match was {
            Found::Absent => {
                still()?;
                std::fs::remove_file(path).map_err(failed)
            }
            Found::File { digest, mode } => {
                let bytes = self.content(digest).map_err(failed)?;
                let new = self.write_beside(path, &bytes, *mode).map_err(failed)?;
                let done = still().and_then(|()| std::fs::rename(&new, path).map_err(failed));
                if done.is_err() {
                    let _ = std::fs::remove_file(&new);
                }
                done
            }
            Found::NotKept { why } => Err(WhyLeft::NotKept(*why)),
        }
    }

    fn content(&self, digest: &Digest) -> io::Result<Vec<u8>> {
        let bytes = std::fs::read(self.folder.content_file(digest))?;
        if Digest::of(&bytes) == *digest {
            Ok(bytes)
        } else {
            Err(io::Error::other("the copy of it is damaged"))
        }
    }

    /// Writes a new file in the folder of `path`, with the permissions the
    /// file there has. One that is gone gets `mode`, those it had.
    fn write_beside(&self, path: &Path, bytes: &[u8], mode: Option<u32>) -> io::Result<PathBuf> {
        let folder = path.parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(folder)?;
        let new = folder.join(format!(".acton-ai-{}", self.this));
        // Its owner's alone until it is known who may read it.
        let mut file = crate::owner_only::options()
            .create_new(true)
            .write(true)
            .open(&new)?;
        let written = file
            .write_all(bytes)
            .and_then(|()| allow_as(&file, path, mode))
            .and_then(|()| file.sync_all());
        if let Err(error) = written {
            let _ = std::fs::remove_file(&new);
            return Err(error);
        }
        Ok(new)
    }
}

fn failed(error: io::Error) -> WhyLeft {
    WhyLeft::Failed {
        why: error.to_string(),
    }
}

/// Gives `file` the permissions of the one at `path`, or `mode` when none is
/// there.
#[cfg(unix)]
fn allow_as(file: &File, path: &Path, mode: Option<u32>) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    let there = std::fs::symlink_metadata(path).map(|about| about.permissions());
    let mode = there.map_or(mode, |there| Some(there.mode()));
    match mode {
        // Never more than to read, write and run it.
        Some(mode) => file.set_permissions(std::fs::Permissions::from_mode(mode & 0o777)),
        None => Ok(()),
    }
}

/// A new file takes its access from the folder it is in.
#[cfg(not(unix))]
fn allow_as(_file: &File, _path: &Path, _mode: Option<u32>) -> io::Result<()> {
    Ok(())
}

/// Whether `path`, which had no link in it when the model wrote there, still
/// has none. What is missing of it has none either.
fn leads_straight_to(path: &Path) -> bool {
    path.ancestors()
        .all(|at| std::fs::symlink_metadata(at).map_or(true, |about| !about.is_symlink()))
}
