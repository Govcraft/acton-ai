//! Opening the very file that a check allowed.
//!
//! A path is checked first and opened afterwards, and a command that runs at
//! the same moment can put a link in the place of a folder in between. The
//! path then leads somewhere that nobody checked. So a file is opened one
//! folder at a time from the root down, each inside the one before it, and no
//! step follows a link. A checked path has none in it, so a link found on the
//! way came later.

use std::ffi::OsStr;
use std::io::{self, Read as _, Seek as _, Write as _};
use std::path::{Component, Path, PathBuf};

use cap_fs_ext::{DirExt as _, FollowSymlinks, MetadataExt as _, OpenOptionsFollowExt as _};
use cap_std::fs::{Dir, File, OpenOptions};

/// Where a file lies that a [`PathValidator`](super::PathValidator) allowed:
/// a root of its, and the way from there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Spot {
    root: PathBuf,
    way: PathBuf,
}

impl Spot {
    /// `way` below `root`, which has every link in it resolved. `None` when
    /// it doesn't lead to a file straight down.
    pub(super) fn new(root: &Path, way: &Path) -> Option<Self> {
        let is_down = |part| matches!(part, Component::Normal(_));
        let leads = way.components().next().is_some() && way.components().all(is_down);
        leads.then(|| Self {
            root: root.to_path_buf(),
            way: way.to_path_buf(),
        })
    }

    /// Opens the file for reading.
    pub(crate) fn open(&self) -> io::Result<File> {
        self.open_with(OpenOptions::new().read(true), false)
    }

    /// The bytes in the file.
    pub(crate) fn read(&self) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.open()?.read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    /// The text in the file. Fails when it isn't UTF-8.
    pub(crate) fn read_text(&self) -> io::Result<String> {
        let mut text = String::new();
        self.open()?.read_to_string(&mut text)?;
        Ok(text)
    }

    /// Whether the file has `text` and nothing else.
    pub(crate) fn holds(&self, text: &[u8]) -> bool {
        let about = self.open().and_then(|file| file.metadata());
        about.is_ok_and(|about| about.len() == text.len() as u64)
            && self.read().is_ok_and(|now| now == text)
    }

    /// Makes the folders that the file will be in, where they are missing.
    pub(crate) fn make_folders(&self) -> io::Result<()> {
        self.folder(true).map(|_| ())
    }

    /// Has the file hold `text` and nothing else. Makes the file when there
    /// is none, in a folder that is there.
    pub(crate) fn write(&self, text: &[u8]) -> io::Result<()> {
        let mut how = OpenOptions::new();
        how.write(true).create(true).truncate(true);
        self.open_with(&mut how, true)?.write_all(text)
    }

    /// As [`write`](Self::write), unless `refuses` has a word against it when
    /// it is given what the file holds now. That word is what comes back.
    ///
    /// The file is open from the look to the write, so what is replaced is
    /// what was looked at, and a file that turns up where there was none is
    /// looked at too.
    pub(crate) fn write_unless(
        &self,
        text: &[u8],
        refuses: impl Fn(&[u8]) -> Option<String>,
    ) -> io::Result<Option<String>> {
        let mut new = OpenOptions::new();
        new.write(true).create_new(true);
        let mut file = match self.open_with(OpenOptions::new().read(true).write(true), false) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                match self.open_with(&mut new, true) {
                    Ok(mut file) => return file.write_all(text).map(|()| None),
                    // Somebody else was quicker.
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                        self.open_with(OpenOptions::new().read(true).write(true), false)?
                    }
                    Err(error) => return Err(error),
                }
            }
            opened => opened?,
        };
        let mut now = Vec::new();
        file.read_to_end(&mut now)?;
        if let Some(why) = refuses(&now) {
            return Ok(Some(why));
        }
        file.rewind()?;
        file.set_len(0)?;
        file.write_all(text)?;
        Ok(None)
    }

    /// Whether the file, if it is there, has no other name. With a second
    /// one it can be a file of somebody's outside the root too.
    pub(crate) fn has_one_name(&self) -> io::Result<bool> {
        match self.open() {
            Ok(file) => Ok(file.metadata()?.nlink() == 1),
            // Its folders may be new too.
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(true),
            Err(error) => Err(error),
        }
    }

    fn name(&self) -> &OsStr {
        self.way.file_name().unwrap_or_default()
    }

    fn open_with(&self, how: &mut OpenOptions, may_be_new: bool) -> io::Result<File> {
        let folder = self.folder(false)?;
        // A pipe or a device would keep whoever opens it waiting.
        match folder.symlink_metadata(self.name()) {
            Ok(about) if about.is_file() => {}
            Ok(about) if about.is_dir() => return Err(io::ErrorKind::IsADirectory.into()),
            Ok(about) if about.is_symlink() => return Err(replaced(self.name())),
            Ok(_) => return Err(io::Error::other("it is not a file")),
            Err(error) if may_be_new && error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        let opened = folder.open_with(self.name(), how.follow(FollowSymlinks::No));
        opened.map_err(|error| said_plainly(&folder, self.name(), error))
    }

    /// Opens the folder that the file is in.
    fn folder(&self, make: bool) -> io::Result<Dir> {
        let mut folder = open_root(&self.root)?;
        for part in self.way.parent().into_iter().flat_map(Path::iter) {
            let below = match folder.open_dir_nofollow(part) {
                Err(error) if make && error.kind() == io::ErrorKind::NotFound => {
                    match folder.create_dir(part) {
                        // Somebody else was quicker.
                        Err(error) if error.kind() != io::ErrorKind::AlreadyExists => {
                            return Err(error);
                        }
                        _ => folder.open_dir_nofollow(part),
                    }
                }
                opened => opened,
            };
            folder = below.map_err(|error| said_plainly(&folder, part, error))?;
        }
        Ok(folder)
    }
}

/// Opens a root to go down from, and no more than that. The sandbox grants
/// what is in a root and not the root itself when a kept-out folder lies in
/// it, and then nobody may list it.
///
/// `Dir::open_ambient_dir` asks for the same, but by a flag that the standard
/// library drops on musl.
#[cfg(target_os = "linux")]
fn open_root(root: &Path) -> io::Result<Dir> {
    use nix::fcntl::{open, OFlag};
    use nix::sys::stat::Mode;

    let only_to_go_down = OFlag::O_PATH | OFlag::O_DIRECTORY | OFlag::O_CLOEXEC;
    let opened = open(root, only_to_go_down, Mode::empty())?;
    Ok(Dir::from_std_file(opened.into()))
}

/// Opens a root to go down from.
#[cfg(not(target_os = "linux"))]
fn open_root(root: &Path) -> io::Result<Dir> {
    Dir::open_ambient_dir(root, cap_std::ambient_authority())
}

/// What to say when `name` in `folder` could not be opened. The system's own
/// words for a link, "too many levels", say nothing here.
fn said_plainly(folder: &Dir, name: &OsStr, error: io::Error) -> io::Error {
    match folder.symlink_metadata(name) {
        Ok(about) if about.is_symlink() => replaced(name),
        _ => error,
    }
}

fn replaced(name: &OsStr) -> io::Error {
    let name = Path::new(name).display();
    io::Error::other(format!(
        "`{name}` was replaced by a symbolic link while the call ran"
    ))
}

#[cfg(test)]
mod tests {
    use super::super::PathValidator;
    use super::*;

    /// A root with `src/main.rs`, and a folder outside with a file of the
    /// same name.
    struct Place {
        _dir: tempfile::TempDir,
        root: PathBuf,
        outside: PathBuf,
    }

    fn place() -> Place {
        let dir = tempfile::tempdir().expect("a folder");
        let top = dir.path().canonicalize().expect("it is there");
        let (root, outside) = (top.join("root"), top.join("outside"));
        for folder in [&root.join("src"), &outside] {
            std::fs::create_dir_all(folder).expect("made");
            std::fs::write(folder.join("main.rs"), "old").expect("written");
        }
        Place {
            _dir: dir,
            root,
            outside,
        }
    }

    impl Place {
        fn spot(&self, path: &str) -> Spot {
            let validator = PathValidator::scoped(self.root.clone());
            let path = self.root.join(path);
            let checked = match path.exists() {
                true => validator.validate_file(&path),
                false => validator.validate_parent(&path),
            };
            let checked = checked.expect("it is allowed");
            validator.spot(&checked).expect("it is below the root")
        }
    }

    #[cfg(unix)]
    use std::os::unix::fs::symlink as link_to_folder;
    #[cfg(windows)]
    use std::os::windows::fs::symlink_dir as link_to_folder;

    fn read(path: &Path) -> String {
        std::fs::read_to_string(path).expect("it can be read")
    }

    #[test]
    fn a_file_is_read_and_written_and_folders_are_made() {
        let place = place();
        let spot = place.spot("src/main.rs");
        assert_eq!(spot.read_text().expect("read"), "old");
        spot.write(b"new").expect("written");
        assert_eq!(read(&place.root.join("src/main.rs")), "new");

        let spot = place.spot("a/b/c.txt");
        spot.make_folders().expect("made");
        spot.write(b"deep").expect("written");
        assert_eq!(read(&place.root.join("a/b/c.txt")), "deep");
        assert_eq!(spot.read().expect("read"), b"deep");
    }

    #[test]
    fn a_file_is_replaced_unless_what_it_holds_speaks_against_it() {
        let place = place();
        let spot = place.spot("src/main.rs");
        let if_it_is = |was: &'static [u8]| {
            move |now: &[u8]| (now != was).then(|| String::from_utf8_lossy(now).into_owned())
        };
        let refused = spot.write_unless(b"new", if_it_is(b"other"));
        assert_eq!(refused.expect("read").as_deref(), Some("old"));
        assert_eq!(read(&place.root.join("src/main.rs")), "old");
        // Also by something shorter.
        assert_eq!(
            spot.write_unless(b"n", if_it_is(b"old")).expect("read"),
            None
        );
        assert_eq!(read(&place.root.join("src/main.rs")), "n");
        // Nobody is asked about a file that is new.
        let new = place.spot("src/new.rs");
        let written = new.write_unless(b"new", |_| Some("no".to_string()));
        assert_eq!(written.expect("written"), None);
        assert_eq!(read(&place.root.join("src/new.rs")), "new");
    }

    #[test]
    fn a_folder_that_became_a_link_after_the_check_leads_nowhere() {
        let place = place();
        let spot = place.spot("src/main.rs");
        let new = place.spot("src/deep/new.rs");
        std::fs::rename(place.root.join("src"), place.root.join("was")).expect("moved");
        link_to_folder(&place.outside, place.root.join("src")).expect("linked");

        for refused in [
            spot.write(b"new"),
            spot.read().map(|_| ()),
            new.make_folders(),
            new.write(b"new"),
        ] {
            let why = refused.expect_err("nothing goes there").to_string();
            assert!(why.contains("replaced by a symbolic link"), "{why}");
        }
        assert_eq!(read(&place.outside.join("main.rs")), "old");
        assert!(!place.outside.join("deep").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_file_that_became_a_link_after_the_check_leads_nowhere() {
        let place = place();
        let spot = place.spot("src/main.rs");
        let new = place.spot("src/new.rs");
        let there = place.root.join("src/main.rs");
        std::fs::remove_file(&there).expect("removed");
        link_to_folder(place.outside.join("main.rs"), &there).expect("linked");
        link_to_folder(place.outside.join("new.rs"), place.root.join("src/new.rs"))
            .expect("linked");
        spot.write(b"new").expect_err("nothing goes there");
        spot.read().expect_err("nothing comes from there");
        new.write(b"new").expect_err("nothing goes there");
        assert_eq!(read(&place.outside.join("main.rs")), "old");
        assert!(!place.outside.join("new.rs").exists());
    }

    /// Whatever this is built for: musl has another idea of the flags.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_root_is_opened_without_asking_to_list_it() {
        use nix::fcntl::{fcntl, FcntlArg, OFlag};
        let place = place();
        let root = open_root(&place.root).expect("it is there");
        let how = fcntl(&root, FcntlArg::F_GETFL).expect("it is open");
        let how = OFlag::from_bits_retain(how);
        assert!(how.contains(OFlag::O_PATH), "{how:?}");
    }

    #[cfg(unix)]
    #[test]
    fn a_link_inside_the_root_still_works() {
        let place = place();
        link_to_folder("src", place.root.join("source")).expect("linked");
        for path in ["source/main.rs", "source/new/one.rs"] {
            let spot = place.spot(path);
            spot.make_folders().expect("made");
            spot.write(b"new").expect("written");
            let behind = path.replace("source", "src");
            assert_eq!(read(&place.root.join(behind)), "new");
        }
    }
}
