//! The folders of a project as they are on the disk.

use std::fmt;
use std::path::{Component, Path, PathBuf};

use super::file::ProjectFile;
use crate::safe_defaults::sign_in_folders;

/// Why no work begins in a folder that a project names.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FolderTrouble {
    /// It is where the application keeps files of its own or a sign-in, or it
    /// lies in there. No model reads those.
    KeptApart,
    /// There is no folder at its path, as on a disk that is not connected.
    Missing,
    /// It is this other one, which the project names before it. Links are
    /// followed to find that out.
    SameAs(PathBuf),
    /// It lies in this one, which the project names before it.
    Within(PathBuf),
    /// This one, which the project names before it, lies in it.
    Around(PathBuf),
}

/// A folder of a project in which no work begins, and why.
///
/// The project goes on with its others.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FolderUnusable {
    /// The folder.
    pub folder: PathBuf,
    /// Why.
    pub why: FolderTrouble,
}

impl fmt::Display for FolderUnusable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let folder = self.folder.display();
        match &self.why {
            FolderTrouble::KeptApart => write!(
                f,
                "{folder} holds files that the application keeps for itself, or a sign-in"
            ),
            FolderTrouble::Missing => write!(f, "there is no folder {folder}"),
            FolderTrouble::SameAs(other) if *other == self.folder => {
                write!(f, "the project names the folder {folder} twice")
            }
            FolderTrouble::SameAs(other) => {
                write!(f, "{folder} is the same folder as {}", other.display())
            }
            FolderTrouble::Within(other) => write!(
                f,
                "{folder} lies in {}, which is a folder of the project itself",
                other.display()
            ),
            FolderTrouble::Around(other) => write!(
                f,
                "{} lies in {folder}, and both are folders of the project",
                other.display()
            ),
        }
    }
}

impl std::error::Error for FolderUnusable {}

impl ProjectFile {
    /// The project's folders in which no work begins, and why. `home` stands
    /// for `~`.
    ///
    /// It looks at the disk, so call it where that may take a moment. While a
    /// project is open, [`ProjectView::folders`] says it.
    ///
    /// [`ProjectView::folders`]: super::work::ProjectView::folders
    #[must_use]
    pub fn unusable_folders(&self, home: &Path) -> Vec<FolderUnusable> {
        let found = look_at(self.folders_at(home), &sign_in_folders()).into_iter();
        found.filter_map(|one| one.usable().err()).collect()
    }
}

/// A folder of a project, as it was found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Standing {
    /// As the project names it, whole.
    pub(super) path: PathBuf,
    /// Where it is, with links followed.
    real: PathBuf,
    pub(super) trouble: Option<FolderTrouble>,
}

impl Standing {
    pub(super) fn is_usable(&self) -> bool {
        self.trouble.is_none()
    }

    /// Its path, or why nothing begins there.
    pub(super) fn usable(&self) -> Result<PathBuf, FolderUnusable> {
        match self.trouble.clone() {
            None => Ok(self.path.clone()),
            Some(why) => Err(FolderUnusable {
                folder: self.path.clone(),
                why,
            }),
        }
    }

    /// Whether `path` leads to it.
    pub(super) fn is_at(&self, path: &Path) -> bool {
        self.path == path || self.real == whole(path)
    }
}

fn whole(path: &Path) -> PathBuf {
    dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Looks at the folders of a project, in its order. Of two that overlap, the
/// first is as good as any. None of those in `apart` is used, and nothing in
/// them.
///
/// It blocks.
pub(super) fn look_at(folders: Vec<PathBuf>, apart: &[PathBuf]) -> Vec<Standing> {
    let apart: Vec<PathBuf> = apart
        .iter()
        .map(|one| acton_sandbox::resolved(one))
        .collect();
    let mut found: Vec<Standing> = Vec::with_capacity(folders.len());
    for path in folders {
        let real = whole(&path);
        let before = found.iter().find_map(|other| {
            let name = || other.path.clone();
            if real == other.real {
                Some(FolderTrouble::SameAs(name()))
            } else if real.starts_with(&other.real) {
                Some(FolderTrouble::Within(name()))
            } else {
                let is_around = other.real.starts_with(&real);
                is_around.then(|| FolderTrouble::Around(name()))
            }
        });
        let is_apart = apart.iter().any(|one| real.starts_with(one));
        let is_there = real.is_dir();
        found.push(Standing {
            trouble: (is_apart.then_some(FolderTrouble::KeptApart))
                .or(before)
                .or((!is_there).then_some(FolderTrouble::Missing)),
            path,
            real,
        });
    }
    found
}

/// The first folder of `project` that overlaps with one before it.
///
/// It blocks.
pub(super) fn overlap(project: &ProjectFile, home: &Path) -> Option<FolderUnusable> {
    let mut wrong = project.unusable_folders(home).into_iter();
    wrong.find(|one| one.why != FolderTrouble::Missing)
}

/// The one of a project's folders that is meant by `said`: its path, another
/// path that leads there, or its own name where no other has that.
///
/// It blocks.
pub(super) fn meant<'a>(found: &'a [Standing], said: &Path) -> Option<&'a Standing> {
    let by_path = found.iter().find(|one| one.path == said);
    if by_path.is_some() {
        return by_path;
    }
    let mut parts = said.components();
    let is_a_name = matches!(
        (parts.next(), parts.next()),
        (Some(Component::Normal(_)), None)
    );
    if is_a_name {
        let mut named = found.iter().filter(|one| one.path.ends_with(said));
        return named.next().filter(|_| named.next().is_none());
    }
    // A path from the folder that the program happened to start in says
    // nothing.
    let mut same = found.iter().filter(|_| said.is_absolute());
    same.find(|one| one.is_at(said))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().expect("a folder");
        let root = dir.path().canonicalize().expect("it is there");
        for folder in ["shop/tills", "client", "old/client"] {
            std::fs::create_dir_all(root.join(folder)).expect("made");
        }
        (dir, root)
    }

    #[test]
    fn a_folder_that_overlaps_with_one_before_it_is_not_used() {
        let (_dir, root) = place();
        let (shop, tills, client) = (
            root.join("shop"),
            root.join("shop/tills"),
            root.join("client"),
        );
        let troubles = |folders: &[&PathBuf]| {
            let found = look_at(
                folders.iter().map(|folder| (*folder).clone()).collect(),
                &[],
            );
            let troubles = found.into_iter().map(|one| one.trouble);
            troubles.collect::<Vec<_>>()
        };
        let within = FolderTrouble::Within(shop.clone());
        assert_eq!(
            troubles(&[&shop, &tills, &client]),
            [None, Some(within), None]
        );
        let around = FolderTrouble::Around(tills.clone());
        assert_eq!(troubles(&[&tills, &shop]), [None, Some(around)]);
        let twice = FolderTrouble::SameAs(shop.clone());
        assert_eq!(troubles(&[&shop, &shop]), [None, Some(twice)]);
        // A name that begins the same is no folder around it.
        let gone = root.join("shop-2");
        assert_eq!(
            troubles(&[&shop, &gone]),
            [None, Some(FolderTrouble::Missing)]
        );

        let mut project = ProjectFile::new("Shop");
        project.folders = vec![shop.clone(), gone];
        assert_eq!(overlap(&project, &root), None);
        project.folders = vec![client, "~/shop".into(), tills.clone()];
        let wrong = overlap(&project, &root).expect("it lies in one");
        assert_eq!(wrong.folder, tills);
        assert!(wrong.to_string().contains("which is a folder of the"));
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_the_folder_that_it_leads_to() {
        let (_dir, root) = place();
        let (shop, link) = (root.join("shop"), root.join("link"));
        std::os::unix::fs::symlink(&shop, &link).expect("linked");
        let found = look_at(vec![shop.clone(), link.clone()], &[]);
        assert_eq!(found[1].trouble, Some(FolderTrouble::SameAs(shop.clone())));
        let only = look_at(vec![link.clone()], &[]);
        assert!(only[0].is_usable());
        let one = meant(&only, &shop).expect("it leads there");
        assert_eq!(one.path, link);
    }

    #[test]
    fn a_folder_is_meant_by_its_path_or_by_a_name_of_its_own() {
        let (_dir, root) = place();
        let all =
            |folders: &[&str]| look_at(folders.iter().map(|one| root.join(one)).collect(), &[]);
        let found = all(&["shop", "client"]);
        let is = |found: &[Standing], said: &Path| meant(found, said).map(|one| one.path.clone());
        assert_eq!(is(&found, Path::new("client")), Some(root.join("client")));
        let around = root.join("shop/../client");
        assert_eq!(is(&found, &around), Some(root.join("client")));
        assert_eq!(is(&found, &root.join("old/client")), None);
        assert_eq!(is(&found, &root.join("shop/tills")), None);
        assert_eq!(is(&found, Path::new("./client")), None);
        let two = all(&["old/client", "client"]);
        assert_eq!(is(&two, Path::new("client")), None);
        assert_eq!(is(&two, &root.join("client")), Some(root.join("client")));
    }
}
