//! The messages a person typed in a chat, which the up arrow brings back.
//!
//! The library's [`TypedMessages`] keeps them: a file for each session,
//! named by its conversation, beside the session database. Here is what
//! only the command knows of.
//!
//! Earlier versions kept one file per session name for every setup of the
//! person, `history/<session>.txt` in the data folder. A chat that has no
//! file of its own yet starts with a copy of it. The file itself is never
//! changed or removed: another setup, or an earlier version beside this
//! one, may still use it.

use std::io;
use std::path::{Path, PathBuf};

use acton_reactive::prelude::*;

use crate::cli::error::CliError;
use crate::cli::runtime::CliRuntime;
use crate::input::typed::file_of;
use crate::input::{KeepTyped, OpenTyped, TypedMessages};
use crate::record::ChatFiles;
use crate::types::ConversationId;

/// Keeps what is typed in the session a chat has open.
#[derive(Debug, Clone)]
pub(crate) struct ChatTyped {
    keeper: ActorHandle,
    conversation: ConversationId,
}

impl ChatTyped {
    /// Starts keeping it for the session `name`, whose conversation is
    /// `id`, and gives what was typed in it before, the oldest first.
    /// `None` when its file cannot be used: the chat then forgets what was
    /// typed when it ends.
    pub(crate) async fn open(
        rt: &CliRuntime,
        id: &ConversationId,
        name: &str,
    ) -> Option<(Self, Vec<String>)> {
        let folder = ChatFiles::beside(rt.session_database()).typed;
        let secrets = rt.ai.secret_source();
        let keeper = TypedMessages::start(rt.ai.runtime(), folder, secrets).await;
        let mut open = OpenTyped::new(id.clone());
        open.starting_with = earlier(name);
        let failed = match keeper.ask(open).await.map(|opened| opened.result) {
            Ok(Ok(before)) => {
                let conversation = id.clone();
                return Some((
                    Self {
                        keeper,
                        conversation,
                    },
                    before,
                ));
            }
            Ok(Err(error)) => error.to_string(),
            Err(error) => error.to_string(),
        };
        tracing::warn!(error = %failed, "typed messages are not kept");
        None
    }

    /// The person typed `text` and sent it.
    pub(crate) async fn keep(&self, text: impl Into<String>) {
        self.keeper
            .send(KeepTyped::new(self.conversation.clone(), text))
            .await;
    }

    /// Ends it, once what was typed is on the disk.
    pub(crate) async fn stop(self) {
        let _ = self.keeper.stop().await;
    }
}

/// The file an earlier version kept for the sessions named `name`.
fn earlier(name: &str) -> Option<PathBuf> {
    dirs::data_dir().map(|data| {
        data.join("acton-ai")
            .join("history")
            .join(format!("{}.txt", as_a_file_name(name)))
    })
}

/// What was typed in a session, for the command that deletes it.
#[derive(Debug, Clone)]
pub(crate) struct Typed {
    /// The session's own file.
    file: PathBuf,
    /// The file an earlier version kept for the session's name.
    earlier: Option<PathBuf>,
}

impl Typed {
    /// The files of the session `name`, whose conversation is `id`, in the
    /// database at `db_path`.
    pub(crate) fn of(db_path: impl AsRef<Path>, id: &ConversationId, name: &str) -> Self {
        Self {
            file: file_of(&ChatFiles::beside(db_path).typed, id),
            earlier: earlier(name),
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

    fn kept(folder: &Path, name: &str) -> PathBuf {
        let file = typed(folder, name).file;
        std::fs::create_dir_all(folder.join("typed")).expect("a folder");
        std::fs::write(&file, "typed\n").expect("written");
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
    async fn a_deleted_session_takes_its_own_file_and_names_the_earlier_one() {
        let folder = tempfile::tempdir().expect("a folder");
        let one = kept(folder.path(), "one");
        let two = kept(folder.path(), "two");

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
