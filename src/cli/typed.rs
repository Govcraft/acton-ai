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

use std::path::{Path, PathBuf};

use acton_reactive::prelude::*;

use crate::cli::runtime::CliRuntime;
use crate::input::{
    sent_in, KeepTyped, KeepUnsent, OpenTyped, ReadTyped, ReadUnsent, SavedUnsent, TypedMessages,
    Unsent, UnsentError,
};
use crate::record::ChatFiles;
use crate::session::row::Row;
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
    /// One with nothing typed in it begins with what was typed in the
    /// conversation it `went_on_from`, or else in what an earlier version
    /// kept, or else with what the person sent in `rows`. `None` when its
    /// file cannot be used: the chat then forgets what was typed when it
    /// ends.
    pub(crate) async fn open(
        rt: &CliRuntime,
        id: &ConversationId,
        name: &str,
        went_on_from: Option<&ConversationId>,
        rows: &[Row],
    ) -> Option<(Self, Vec<String>)> {
        let folder = ChatFiles::beside(rt.session_database()).typed;
        let secrets = rt.ai.secret_source();
        let keeper = TypedMessages::start(rt.ai.runtime(), folder, secrets).await;
        let mut open = OpenTyped::new(id.clone()).sent_before(sent_in(rows));
        open.went_on_from = went_on_from.cloned();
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
        let _ = keeper.stop().await;
        None
    }

    /// The person typed `text` and sent it.
    pub(crate) async fn keep(&self, text: impl Into<String>) {
        self.keeper
            .send(KeepTyped::new(self.conversation.clone(), text))
            .await;
    }

    /// The input box holds this now, which is not sent yet.
    pub(crate) async fn keep_unsent(&self, unsent: Unsent) {
        self.keeper
            .send(KeepUnsent::new(self.conversation.clone(), unsent))
            .await;
    }

    /// What the input box held when the chat was last open.
    ///
    /// # Errors
    ///
    /// When it is there and cannot be read.
    pub(crate) async fn unsent(&self) -> Result<Option<SavedUnsent>, UnsentError> {
        let read = self.keeper.ask(ReadUnsent::new(self.conversation.clone()));
        read.await.map_or(Ok(None), |read| read.result)
    }

    /// The conversation it keeps what is typed in.
    pub(crate) const fn conversation(&self) -> &ConversationId {
        &self.conversation
    }

    /// What was typed in other conversations. Nothing when it cannot be
    /// read.
    pub(crate) async fn of_others(
        &self,
        others: Vec<ConversationId>,
    ) -> Vec<(ConversationId, Vec<String>)> {
        let read = self.keeper.ask(ReadTyped::new(others)).await;
        read.map(|read| read.typed).unwrap_or_default()
    }

    /// Ends it, once what was typed is on the disk.
    pub(crate) async fn stop(self) {
        let _ = self.keeper.stop().await;
    }
}

/// The file an earlier version kept for the sessions named `name`, when it
/// is there. It is left when one of them is deleted: it can hold messages
/// of that session, and of any other of that name.
pub(crate) async fn left_by_an_earlier_version(name: &str) -> Option<PathBuf> {
    let file = earlier(name)?;
    let there = tokio::fs::try_exists(&file).await.unwrap_or(false);
    there.then_some(file)
}

/// Where an earlier version kept what was typed in the sessions named
/// `name`.
fn earlier(name: &str) -> Option<PathBuf> {
    dirs::data_dir().map(|data| {
        data.join("acton-ai")
            .join("history")
            .join(format!("{}.txt", as_a_file_name(name)))
    })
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

    #[test]
    fn a_name_of_an_earlier_file_stays_in_its_folder() {
        assert_eq!(as_a_file_name("main"), "main");
        assert_eq!(as_a_file_name("foo/bar"), "foo_bar");
        assert_eq!(as_a_file_name("../etc"), "___etc");
        assert_eq!(as_a_file_name("work-1_2"), "work-1_2");
    }

    #[cfg(unix)]
    #[test]
    fn the_command_that_removes_a_file_can_be_copied() {
        assert_eq!(
            removal_of(Path::new("/it's here/main.txt")),
            r"rm '/it'\''s here/main.txt'"
        );
    }
}
