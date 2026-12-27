//! The messages a person typed in a chat, which the up arrow brings back.
//!
//! Each session has a file of its own beside the session database, named
//! by its conversation. So two setups that both have a session `main` do
//! not read each other's messages, and deleting a session deletes what was
//! typed in it.
//!
//! Earlier versions kept one file per session name for every setup of the
//! person, `history/<session>.txt` in the data folder. A chat that has no
//! file of its own yet starts with a copy of it. The file itself is never
//! changed or removed: another setup, or an earlier version beside this
//! one, may still use it.

use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use crate::cli::error::CliError;
use crate::types::ConversationId;

/// Where the typed messages of a session database are kept.
#[derive(Debug, Clone)]
pub(crate) struct Typed {
    /// The session's own file.
    file: PathBuf,
    /// The file an earlier version kept for the session's name.
    earlier: Option<PathBuf>,
}

/// The folder of the typed messages of the database at `db_path`.
pub(super) fn directory(db_path: impl AsRef<Path>) -> PathBuf {
    super::chat_records::beside(db_path).join("typed")
}

impl Typed {
    /// The files of the session `name`, whose conversation is `id`, in the
    /// database at `db_path`.
    pub(crate) fn of(db_path: impl AsRef<Path>, id: &ConversationId, name: &str) -> Self {
        Self {
            file: directory(db_path).join(format!("{id}.txt")),
            earlier: dirs::data_dir().map(|data| {
                data.join("acton-ai")
                    .join("history")
                    .join(format!("{}.txt", as_a_file_name(name)))
            }),
        }
    }

    /// Makes the session's file ready to be read and added to, for the
    /// owner only, and returns where it is. `None` when it cannot be made:
    /// the chat then forgets what was typed when it ends.
    pub(crate) async fn ready(self) -> Option<PathBuf> {
        let ready = tokio::task::spawn_blocking(move || {
            if let Some(folder) = self.file.parent() {
                crate::owner_only::create_dir_all(folder)?;
            }
            if let Some(earlier) = self.earlier.filter(|_| !self.file.exists()) {
                copy(&earlier, &self.file)?;
            }
            // The line editor would create it with the umask's mode.
            crate::owner_only::file(&self.file)?;
            Ok::<_, io::Error>(self.file)
        })
        .await
        .map_err(io::Error::other)
        .and_then(|ready| ready);
        match ready {
            Ok(file) => Some(file),
            Err(error) => {
                tracing::warn!(%error, "typed messages are not kept");
                None
            }
        }
    }

    /// Removes what was typed in a session that was deleted. Returns the
    /// file of an earlier version when there is one for the session's name,
    /// which is left: it can hold messages of this session, and of any
    /// other of that name.
    pub(crate) async fn remove(self) -> Result<Option<PathBuf>, CliError> {
        let file = self.file;
        let at = file.clone();
        tokio::task::spawn_blocking(move || match std::fs::remove_file(&at) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
            _ => Ok(self.earlier.filter(|earlier| earlier.exists())),
        })
        .await
        .map_err(io::Error::other)
        .and_then(|removed| removed)
        .map_err(|error| {
            CliError::request(format!(
                "the session is deleted, but the messages typed in it are left in '{}': {error}. \
                 Delete that file yourself",
                file.display()
            ))
        })
    }
}

/// Copies the file at `from` to a new file at `to`, for the owner only.
/// Nothing there is nothing to copy.
fn copy(from: &Path, to: &Path) -> io::Result<()> {
    let text = match std::fs::read(from) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    crate::owner_only::options()
        .create_new(true)
        .write(true)
        .open(to)?
        .write_all(&text)
}

/// The command that removes `file`, to be copied into a shell.
pub(crate) fn removal_of(file: &Path) -> String {
    if cfg!(windows) {
        format!("del \"{}\"", file.display())
    } else {
        format!("rm '{}'", file.display().to_string().replace('\'', r"'\''"))
    }
}

/// The name an earlier version gave a session's file: every character that
/// is not alphanumeric, a dash or an underscore became an underscore.
fn as_a_file_name(session: &str) -> String {
    session
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(folder: &Path, name: &str) -> Typed {
        Typed {
            file: folder.join("typed").join(format!("{name}.txt")),
            earlier: Some(folder.join("history").join("main.txt")),
        }
    }

    fn earlier(folder: &Path) -> PathBuf {
        let file = folder.join("history").join("main.txt");
        std::fs::create_dir_all(folder.join("history")).expect("a folder");
        std::fs::write(&file, "typed before\n").expect("written");
        file
    }

    #[test]
    fn a_name_of_an_earlier_file_stays_in_its_folder() {
        assert_eq!(as_a_file_name("main"), "main");
        assert_eq!(as_a_file_name("foo/bar"), "foo_bar");
        assert_eq!(as_a_file_name("../etc"), "___etc");
        assert_eq!(as_a_file_name("work-1_2"), "work-1_2");
    }

    #[tokio::test]
    async fn a_session_starts_with_a_copy_of_the_earlier_file() {
        let folder = tempfile::tempdir().expect("a folder");
        let before = earlier(folder.path());

        let one = typed(folder.path(), "one").ready().await.expect("a file");
        std::fs::write(&one, "typed since\n").expect("written");
        let two = typed(folder.path(), "two").ready().await.expect("a file");
        let one = typed(folder.path(), "one").ready().await.map(|file| {
            assert_eq!(file, one);
            std::fs::read_to_string(file).expect("readable")
        });

        // Copied once: what was typed since is not lost to a second copy.
        assert_eq!(one.as_deref(), Some("typed since\n"));
        for file in [two, before] {
            let text = std::fs::read_to_string(file).expect("readable");
            assert_eq!(text, "typed before\n");
        }
    }

    #[tokio::test]
    async fn a_deleted_session_takes_its_own_file_and_names_the_earlier_one() {
        let folder = tempfile::tempdir().expect("a folder");
        let one = typed(folder.path(), "one").ready().await.expect("a file");
        let two = typed(folder.path(), "two").ready().await.expect("a file");

        let left = typed(folder.path(), "one").remove().await;
        assert_eq!(left.expect("removed"), None);
        assert!(!one.exists() && two.exists());

        let before = earlier(folder.path());
        let left = typed(folder.path(), "one").remove().await;
        assert_eq!(left.expect("nothing to remove"), Some(before.clone()));
        assert!(before.exists() && two.exists());
    }

    #[cfg(unix)]
    #[test]
    fn the_command_that_removes_a_file_can_be_copied() {
        assert_eq!(
            removal_of(Path::new("/it's here/main.txt")),
            r"rm '/it'\''s here/main.txt'"
        );
    }

    #[tokio::test]
    async fn a_file_that_cannot_be_removed_is_named() {
        let folder = tempfile::tempdir().expect("a folder");
        let in_the_way = folder.path().join("typed").join("one.txt");
        std::fs::create_dir_all(&in_the_way).expect("a folder of that name");

        let refused = typed(folder.path(), "one")
            .remove()
            .await
            .expect_err("it is a folder")
            .to_string();

        assert!(
            refused.contains(&in_the_way.display().to_string()),
            "{refused}"
        );
    }
}
