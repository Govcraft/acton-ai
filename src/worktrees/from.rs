//! Worktrees that begin with what is in another one.
//!
//! The commit with what was in the other is what the new one starts from, so
//! its change is only what was done in itself. It can't be merged before the
//! other is. What becomes of the other is handed on to it in the same step:
//! when that was merged, it goes on by itself, and when it was thrown away or
//! kept as a branch, it starts from where the other did and has the work of
//! both.

use std::path::{Path, PathBuf};

use super::change::{BeganWith, Brought, NotMade, Worktree, WorktreeError};
use super::kept::{About, After, Began, Had};
use super::steps::Steps;
use super::MakeWorktreeFrom;
use crate::types::WorktreeId;

/// What became of a worktree that another one began from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Gone {
    /// The person's branch has its change.
    Merged,
    /// The person's files have its change, and no commit does.
    AsEdits,
    /// The person has nothing of it in their folder.
    Away {
        /// The branch they made out of it.
        kept_as: Option<String>,
    },
}

/// What a worktree that goes leaves to those that began from it.
struct Left {
    made_for: String,
    /// What it began with, as a commit.
    start: String,
    /// The files it changed.
    files: Vec<PathBuf>,
    /// What it had of others itself.
    began: Began,
}

impl Steps {
    /// Makes a worktree with what is in another one.
    pub(super) async fn begin_from(
        &self,
        make: MakeWorktreeFrom,
        now: u64,
    ) -> Result<Worktree, NotMade> {
        let other = self.look(&make.from).await?;
        self.no_filter_is_missed().await?;
        let tree = self.tree_of(&other.change).await?;
        let is_there = self.inside.as_os_str().is_empty() || self.has(&tree, &self.inside).await?;
        if !is_there {
            return Err(NotMade::LeftOutByGit);
        }
        let of = other.about;
        let mut about = self.new_one(make.made_for, of.branch, of.head, now);
        about.empty = of.empty;
        about.too_large = of.too_large;
        self.place.save(&about)?;
        let with = self.files_of(&other.start, &other.change).await?;
        let began = Began {
            had: Some(Had {
                start: other.start.clone(),
                change: other.change.clone(),
            }),
            after: Some(After {
                id: of.id,
                made_for: of.made_for,
                start: other.start,
                had: other.change.clone(),
            }),
            only_reads: make.only_reads,
            with,
            ..Began::default()
        };
        self.place.save_began(&about.id, &began)?;
        let filled = self.fill_with(&mut about, other.change, other.left_out);
        let filled = filled.await;
        self.is_made(about, filled).await
    }

    /// What a worktree began with from another one: all of it, or what it is
    /// in the file `path`. That is nothing for one that began from no other.
    pub(super) async fn start_of(
        &self,
        id: &WorktreeId,
        path: Option<&Path>,
    ) -> Result<BeganWith, WorktreeError> {
        // Whether there is such a worktree.
        self.about(id)?;
        let Some(Had { start, change }) = self.place.began(id)?.had else {
            return Ok(BeganWith::default());
        };
        let mut files = self.files_between(&start, &change).await?;
        files.retain(|file| path.is_none_or(|path| file.path == path));
        if files.is_empty() {
            return Ok(BeganWith::default());
        }
        let of = files.first().filter(|_| path.is_some());
        let diff = self.diff_between(&start, &change, of).await?;
        Ok(BeganWith { files, diff })
    }

    /// What is known of `id` and of what it began from. When that is gone and
    /// nobody handed on how, it is found out here.
    pub(super) async fn in_order(&self, id: &WorktreeId) -> Result<(About, Began), WorktreeError> {
        let (mut about, mut began) = (self.about(id)?, self.place.began(id)?);
        let Some(after) = began.after.clone() else {
            return Ok((about, began));
        };
        if self.about(&after.id) != Err(WorktreeError::NoSuchWorktree) {
            return Ok((about, began));
        }
        let gone = self.how_it_went(&after).await?;
        let left = Left {
            files: self.files_of(&after.start, &after.had).await?,
            made_for: after.made_for,
            start: after.start,
            began: Began::default(),
        };
        self.takes_over(&mut about, &mut began, &left, gone).await?;
        Ok((about, began))
    }

    /// Whether the person has what a worktree began with, by what is in their
    /// folder.
    async fn how_it_went(&self, after: &After) -> Result<Gone, WorktreeError> {
        let has = |files: String| async move {
            let with = self.applied(&after.start, &after.had, &files).await?;
            Ok::<_, WorktreeError>(with == Ok(files))
        };
        if has(self.tree_of("HEAD").await?).await? {
            return Ok(Gone::Merged);
        }
        let scratch = self.place.scratch()?;
        let folder = self.files_now(&self.theirs, scratch.path(), "folder");
        Ok(match has(folder.await?.tree).await? {
            true => Gone::AsEdits,
            false => Gone::Away { kept_as: None },
        })
    }

    /// Tells every worktree that began from this one what became of it. Once
    /// they know, another time changes nothing.
    pub(super) async fn hand_on(&self, about: &About, gone: Gone) -> Result<(), WorktreeError> {
        let Some(start) = about.start.clone() else {
            return Ok(());
        };
        let (known, _) = self.place.all()?;
        let mut left = None;
        for mut next in known {
            let mut began = match self.place.began(&next.id) {
                Ok(began) => began,
                Err(error) => {
                    tracing::warn!(id = %next.id, %error, "nothing can be read about where it began");
                    continue;
                }
            };
            let is_next = |after: &After| after.id == about.id;
            if !began.after.as_ref().is_some_and(is_next) {
                continue;
            }
            if left.is_none() {
                let change = about.change.as_deref().unwrap_or(&start);
                left = Some(Left {
                    made_for: about.made_for.clone(),
                    files: self.files_of(&start, change).await?,
                    start: start.clone(),
                    began: self.place.began(&about.id)?,
                });
            }
            if let Some(left) = &left {
                let taken = self.takes_over(&mut next, &mut began, left, gone.clone());
                taken.await?;
            }
        }
        Ok(())
    }

    async fn takes_over(
        &self,
        about: &mut About,
        began: &mut Began,
        left: &Left,
        gone: Gone,
    ) -> Result<(), WorktreeError> {
        let Some(after) = began.after.take() else {
            return Ok(());
        };
        match gone {
            Gone::Merged => {}
            Gone::AsEdits => {
                began.edits.extend(left.began.edits.iter().cloned());
                began.edits.extend(left.files.iter().cloned());
            }
            // It has no change, and needn't get one.
            Gone::Away { .. } if began.only_reads => {}
            Gone::Away { kept_as } => {
                let had = self.tree_of(&after.had).await?;
                began.after.clone_from(&left.began.after);
                began.edits.extend(left.began.edits.iter().cloned());
                began.brings.extend(left.began.brings.iter().cloned());
                if had != self.tree_of(&left.start).await? {
                    let made_for = left.made_for.clone();
                    began.brings.push(Brought { made_for, kept_as });
                }
                // This first: until the other file is written, it is done
                // once more, to the same end.
                about.start = Some(left.start.clone());
                self.place.save(about)?;
            }
        }
        self.place.save_began(&about.id, began)?;
        Ok(())
    }

    /// Whether something else is in the worktree that another one began from
    /// than what was there then.
    pub(super) async fn has_changed(&self, after: &After) -> bool {
        let now = async {
            let about = self.about(&after.id)?;
            let start = about.start.clone().unwrap_or_else(|| after.start.clone());
            // While the change is out of it, the files are not the agent's.
            let tree = match self.has_files(&about) && about.aside.is_none() {
                true => self.agents_files(&about, &start).await?.0,
                false => self.tree_of(&about.change.unwrap_or(start)).await?,
            };
            Ok::<_, WorktreeError>(tree != self.tree_of(&after.had).await?)
        };
        now.await.unwrap_or_else(|error| {
            tracing::debug!(id = %after.id, %error, "it is not known whether it has changed");
            false
        })
    }

    async fn files_of(&self, start: &str, change: &str) -> Result<Vec<PathBuf>, WorktreeError> {
        let names = self.names_between(start, change).await?;
        Ok(names.into_iter().map(|(_, path)| path).collect())
    }
}
