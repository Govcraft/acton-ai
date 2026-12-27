//! What the command keeps for the person, which no file tool may touch: the
//! chats, what was typed in them, the records of their turns and the files
//! kept for going back.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use super::{chat_records, typed};

/// The files and folders kept beside the session database at `db_path`, and
/// the `memory` that is shared by project, when it is a file.
///
/// A database can be inside a project. Then nothing else in the project may
/// be closed: a folder of the person's that happens to have the name of one
/// of these stays open.
pub(super) fn of(db_path: impl AsRef<Path>, memory: Option<&Path>) -> Vec<PathBuf> {
    let db_path = db_path.as_ref();
    let folders = chat_records::all_folders(db_path);
    let kept = [
        Some(folders.folder),
        folders.runs,
        folders.kept_files,
        Some(typed::directory(db_path)),
    ];
    let folders = kept.into_iter().flatten().filter(|folder| is_ours(folder));
    let databases = [Some(db_path), memory].into_iter().flatten();
    // A configuration can name them from where the command was started.
    let absolute = |path: PathBuf| std::path::absolute(&path).unwrap_or(path);
    let all = databases.flat_map(database).chain(folders);
    all.map(absolute).collect()
}

/// A database's files. The last two are there while it is open.
fn database(file: &Path) -> [PathBuf; 3] {
    ["", "-wal", "-shm"].map(|end| {
        let mut name = OsString::from(file);
        name.push(end);
        PathBuf::from(name)
    })
}

/// What a desktop leaves in a folder that somebody opens.
const LEFT_BY_A_DESKTOP: [&str; 3] = [".DS_Store", "Thumbs.db", "desktop.ini"];

/// Whether nothing is in `folder` that the command did not make: what it
/// makes there is named by a conversation or a turn.
fn is_ours(folder: &Path) -> bool {
    std::fs::read_dir(folder).map_or(true, |entries| {
        entries.flatten().all(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name.starts_with("conv_")
                || name.starts_with("turn_")
                || LEFT_BY_A_DESKTOP.contains(&name.as_ref())
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_database_in_a_project_closes_only_what_is_kept() {
        let project = tempfile::tempdir().expect("a scratch folder");
        let at = |name: &str| project.path().join(name);
        // The project has a folder `typed` of its own.
        std::fs::create_dir(at("typed")).expect("a folder");
        std::fs::write(at("typed/index.ts"), "").expect("a file");
        std::fs::create_dir_all(at("turns/conv_1")).expect("a folder");
        // Finder was here. That opens nothing.
        std::fs::write(at("turns/.DS_Store"), "").expect("a file");

        let closed = of(at("chats.db"), Some(&at("memory.db")));

        let expected = [
            "chats.db",
            "chats.db-wal",
            "chats.db-shm",
            "memory.db",
            "memory.db-wal",
            "memory.db-shm",
            "turns",
            "again",
            "kept",
        ];
        assert_eq!(closed, expected.map(at));
    }
}
