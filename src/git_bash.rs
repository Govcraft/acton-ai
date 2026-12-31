//! The bash that runs commands on Windows.
//!
//! The `bash` tool, a person's `!` commands and an evaluation's grader are
//! written for a POSIX shell. Windows has none of its own, and what it calls
//! `bash.exe` is no answer: that starts the Linux subsystem, which most
//! computers do not have set up, and which sees another file system where they
//! do. Asked for `bash` by name, Windows finds that one before any other. So
//! the bash that Git for Windows brings is looked for here, and started by its
//! full path.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// What to say where there is none.
#[cfg(windows)]
pub(crate) const MISSING: &str = "no bash was found on this computer. Install Git for Windows \
     (https://git-scm.com/downloads/win), which brings one, and start this program again";

/// Where the command stands for the bash that runs it.
#[cfg(windows)]
const COMMAND_VARIABLE: &str = "ACTON_AI_COMMAND";

/// The bash on this computer, wherever this process may look for programs.
///
/// None in the `PATH` is taken from the current folder or from `folder`, where
/// the work is done, nor from a folder in them: a project someone sent is not
/// to choose what runs its commands.
#[cfg(windows)]
pub(crate) fn here(folder: Option<&Path>) -> Option<PathBuf> {
    let current = std::env::current_dir().ok();
    let home = dirs::home_dir();
    let is_of_work = |found: &Path| {
        let mut work = folder.into_iter().chain(current.as_deref());
        work.any(|work| is_of(work, found, home.as_deref()))
    };
    let path = std::env::var_os("PATH").unwrap_or_default();
    let installed = [("ProgramFiles", ""), ("LOCALAPPDATA", "Programs")]
        .into_iter()
        .filter_map(|(variable, below)| {
            Some(PathBuf::from(std::env::var_os(variable)?).join(below))
        })
        .map(|programs| programs.join("Git"));
    find(
        std::env::split_paths(&path),
        installed,
        is_of_work,
        Path::is_file,
    )
}

/// `bash`, asked to run `command` in `folder`.
#[cfg(windows)]
pub(crate) fn running(
    bash: &Path,
    command: &str,
    folder: Option<&Path>,
) -> tokio::process::Command {
    let mut asked = tokio::process::Command::new(bash);
    // Handed over apart from the arguments, whose quoting this bash reads by
    // rules of its own.
    asked
        .arg("-c")
        .arg("__acton_ai_command=$ACTON_AI_COMMAND; unset ACTON_AI_COMMAND; eval \"$__acton_ai_command\"")
        .env(COMMAND_VARIABLE, command);
    if let Some(folder) = folder {
        asked.current_dir(plain(folder));
    }
    asked
}

/// `folder` without the `\\?\` that a resolved path begins with on Windows,
/// where that can be left out. `cmd` starts in no folder that has it.
pub(crate) fn plain(folder: &Path) -> PathBuf {
    let without = folder
        .to_str()
        .and_then(|folder| folder.strip_prefix(r"\\?\"))
        .filter(|rest| {
            let mut letters = rest.chars();
            letters
                .next()
                .is_some_and(|drive| drive.is_ascii_alphabetic())
                && letters.next() == Some(':')
        });
    without.map_or_else(|| folder.to_path_buf(), PathBuf::from)
}

/// The first bash in the folders of the `PATH`, or beside a `git` there, whose
/// folder is not one of the work, and else in one of those Git is `installed`
/// in.
fn find(
    path: impl Iterator<Item = PathBuf>,
    installed: impl Iterator<Item = PathBuf>,
    is_of_work: impl Fn(&Path) -> bool,
    is_file: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    let of_git = |git: &Path| Some(git.join("bin").join("bash.exe")).filter(|bash| is_file(bash));
    let in_path = path
        // One that is not absolute depends on the current folder.
        .filter(|folder| folder.is_absolute() && !is_windows_own(folder))
        .filter(|folder| !is_of_work(folder))
        .find_map(|folder| {
            let bash = folder.join("bash.exe");
            if is_file(&bash) {
                return Some(bash);
            }
            // Its installer adds `Git\cmd` alone, which holds no bash.
            // `Git\mingw64\bin` is the other folder with a `git`.
            is_file(&folder.join("git.exe")).then_some(())?;
            folder.ancestors().skip(1).take(2).find_map(of_git)
        });
    in_path.or_else(|| {
        let mut installed = installed.filter(|git| git.is_absolute());
        installed.find_map(|git| of_git(&git))
    })
}

/// Whether `folder` is one where Windows keeps the `bash.exe` that starts the
/// Linux subsystem.
fn is_windows_own(folder: &Path) -> bool {
    let is_own = |name: &OsStr| {
        ["System32", "Sysnative", "SysWOW64", "WindowsApps"]
            .iter()
            .any(|own| name.eq_ignore_ascii_case(own))
    };
    folder.iter().any(is_own)
}

/// Whether `folder` belongs to the work done in `work`: it is that folder, or
/// one in it. Where the person's `home` is in it too, only the folder itself
/// counts, or no program they installed for themselves would be found.
fn is_of(work: &Path, folder: &Path, home: Option<&Path>) -> bool {
    let holds_home = home.is_some_and(|home| is_in(home, work));
    is_in(folder, work) && (!holds_home || is_in(work, folder))
}

/// Whether `folder` is `other` or in it, for a system that does not tell large
/// letters from small ones.
fn is_in(folder: &Path, other: &Path) -> bool {
    let (folder, other) = (plain(folder), plain(other));
    folder.components().count() >= other.components().count()
        && folder
            .iter()
            .zip(other.iter())
            .all(|(one, other)| one.eq_ignore_ascii_case(other))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An absolute path of either system.
    fn at(path: &str) -> PathBuf {
        let root = if cfg!(windows) { r"C:\" } else { "/" };
        Path::new(root).join(path.split('/').collect::<PathBuf>())
    }

    /// What is found when only the files `there` exist.
    fn found(path: &[PathBuf], work: &[&Path], there: &[&str]) -> Option<PathBuf> {
        let there: Vec<PathBuf> = there.iter().map(|file| at(file)).collect();
        find(
            path.iter().cloned(),
            [at("Program Files/Git")].into_iter(),
            |folder| {
                let home = at("Users/dana");
                work.iter().any(|work| is_of(work, folder, Some(&home)))
            },
            |file| there.iter().any(|it| it == file),
        )
    }

    #[test]
    fn the_one_of_the_linux_subsystem_is_never_taken() {
        let path = [
            at("Windows/system32"),
            at("Users/dana/AppData/Local/Microsoft/WindowsApps"),
        ];
        let theirs = [
            "Windows/system32/bash.exe",
            "Users/dana/AppData/Local/Microsoft/WindowsApps/bash.exe",
        ];
        assert_eq!(found(&path, &[], &theirs), None);

        let git = "Program Files/Git/bin/bash.exe";
        let with_git = [theirs[0], theirs[1], git];
        assert_eq!(found(&path, &[], &with_git), Some(at(git)));
    }

    #[test]
    fn it_is_found_beside_the_git_that_is_in_the_path() {
        let bash = "tools/Git/bin/bash.exe";
        for folder in ["tools/Git/cmd", "tools/Git/mingw64/bin"] {
            let git = format!("{folder}/git.exe");
            let there = [bash, git.as_str(), "Program Files/Git/bin/bash.exe"];
            assert_eq!(found(&[at(folder)], &[], &there), Some(at(bash)));
        }
    }

    #[test]
    fn the_first_in_the_path_wins() {
        let path = [at("msys64/usr/bin"), at("Program Files/Git/bin")];
        let there = ["msys64/usr/bin/bash.exe", "Program Files/Git/bin/bash.exe"];
        assert_eq!(found(&path, &[], &there), Some(at(there[0])));
    }

    #[test]
    fn a_project_does_not_choose_what_runs_its_commands() {
        let project = at("work/project");
        let there = [
            "work/project/bash.exe",
            "work/project/.venv/Scripts/bash.exe",
            "work/project/git/cmd/git.exe",
            "work/project/git/bin/bash.exe",
        ];
        let named_otherwise = at("Work/Project");
        for path in [
            &project,
            &named_otherwise,
            &project.join(".venv").join("Scripts"),
            &project.join("git").join("cmd"),
            &PathBuf::from("."),
            &PathBuf::new(),
        ] {
            assert_eq!(found(std::slice::from_ref(path), &[&project], &there), None);
        }
    }

    #[test]
    fn work_in_the_home_folder_does_not_hide_the_persons_own_git() {
        let home = at("Users/dana");
        let theirs = "Users/dana/scoop/apps/git/current/bin/bash.exe";
        let there = [theirs, "Users/dana/bash.exe"];
        let path = [home.clone(), at("Users/dana/scoop/apps/git/current/bin")];
        assert_eq!(found(&path, &[&home], &there), Some(at(theirs)));
    }

    #[test]
    fn only_a_drive_is_named_without_the_prefix() {
        assert_eq!(plain(Path::new(r"\\?\C:\work")), Path::new(r"C:\work"));
        for same in [r"\\?\UNC\host\share", r"C:\work", "/work"] {
            assert_eq!(plain(Path::new(same)), Path::new(same));
        }
    }
}
