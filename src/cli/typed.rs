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
//!
//! A known key or sign-in token is taken out on the way to the disk, as it
//! is from a saved message. The running chat still brings back what was
//! typed.

use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use acton_reactive::prelude::*;

use crate::cli::chat_ui::composer::append_history;
use crate::cli::error::CliError;
use crate::secrets::{SecretSource, Secrets};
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
    /// owner only and without `secrets` in what it starts with, and returns where it is. `None` when it cannot be made:
    /// the chat then forgets what was typed when it ends.
    pub(crate) async fn ready(self, secrets: Secrets) -> Option<PathBuf> {
        let ready = tokio::task::spawn_blocking(move || {
            if let Some(folder) = self.file.parent() {
                crate::owner_only::create_dir_all(folder)?;
            }
            if let Some(earlier) = self.earlier.filter(|_| !self.file.exists()) {
                copy(&earlier, &self.file, &secrets)?;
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

/// Adds what the person types to their session's file, one message after
/// the other, from the moment the chat begins.
#[acton_actor]
struct Writer {
    file: PathBuf,
    secrets: SecretSource,
}

/// The person sent this.
#[acton_message]
pub(crate) struct TypedJustNow {
    /// The message or the command, as it was typed.
    pub(crate) text: String,
}

/// Starts the actor that adds each [`TypedJustNow`] to `file`, without the
/// secrets known at that moment. What it was sent before it is stopped is
/// still written.
pub(crate) async fn keep_in(
    runtime: &mut ActorRuntime,
    file: PathBuf,
    secrets: SecretSource,
) -> ActorHandle {
    let mut writer = runtime.new_actor::<Writer>();
    writer.model.file = file;
    writer.model.secrets = secrets;
    // One at a time, so the file has them in the order they were sent.
    writer.mutate_on::<TypedJustNow>(|actor, ctx| {
        let text = ctx.message().text.clone();
        let file = actor.model.file.clone();
        let secrets = actor.model.secrets.clone();
        Reply::pending(async move {
            let text = secrets.now().await.taken_out_of(&text).unwrap_or(text);
            let added = runtime::task::spawn_blocking(move || append_history(&file, &text))
                .await
                .map_err(io::Error::other)
                .and_then(|added| added);
            if let Err(error) = added {
                tracing::debug!(%error, "the message was not added to the history file");
            }
        })
    });
    writer.start().await
}

/// Copies the file at `from` to a new file at `to`, for the owner only and
/// without `secrets`.
/// Nothing there is nothing to copy.
fn copy(from: &Path, to: &Path, secrets: &Secrets) -> io::Result<()> {
    let text = match std::fs::read(from) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    // A file that is no text holds nothing the chat could bring back.
    let text = match std::str::from_utf8(&text).map(|text| secrets.taken_out_of(text)) {
        Ok(Some(cleaned)) => cleaned.into_bytes(),
        _ => text,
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

        let one = typed(folder.path(), "one")
            .ready(Secrets::default())
            .await
            .expect("a file");
        std::fs::write(&one, "typed since\n").expect("written");
        let two = typed(folder.path(), "two")
            .ready(Secrets::default())
            .await
            .expect("a file");
        let one = typed(folder.path(), "one")
            .ready(Secrets::default())
            .await
            .map(|file| {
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
    async fn a_key_the_person_typed_does_not_reach_the_disk() {
        let key = "sk-live-0123456789";
        let folder = tempfile::tempdir().expect("a folder");
        let before = earlier(folder.path());
        std::fs::write(&before, format!("my key is {key}\n")).expect("written");
        let known = Secrets::new([key]);
        let file = typed(folder.path(), "one")
            .ready(known.clone())
            .await
            .expect("a file");

        let mut runtime = ActonApp::launch_async().await;
        let writer = keep_in(&mut runtime, file.clone(), known.into()).await;
        for text in [
            format!("/case {{\"contains\": \"{key}\"}}"),
            "two\nlines".into(),
        ] {
            writer.send(TypedJustNow { text }).await;
        }
        // Stopped at once, as a chat that ends does.
        writer.stop().await.expect("it stops");

        assert_eq!(
            std::fs::read_to_string(file).expect("readable"),
            "my key is [redacted]\n/case {\"contains\": \"[redacted]\"}\ntwo<\\n>lines\n"
        );
        runtime.shutdown_all().await.expect("it shuts down");
    }

    #[tokio::test]
    async fn a_deleted_session_takes_its_own_file_and_names_the_earlier_one() {
        let folder = tempfile::tempdir().expect("a folder");
        let one = typed(folder.path(), "one")
            .ready(Secrets::default())
            .await
            .expect("a file");
        let two = typed(folder.path(), "two")
            .ready(Secrets::default())
            .await
            .expect("a file");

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
