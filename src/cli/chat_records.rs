//! The records of a chat's turns, as the command keeps them.
//!
//! The library's [`TurnRecords`] makes the records and writes them. Here is
//! what only the command knows: where they go, how much room they may
//! take, how long the person waits for a write, and what they are told.

use std::path::{Path, PathBuf};
use std::time::Duration;

use acton_reactive::prelude::*;

use crate::audit::ContextSource;
use crate::cli::error::CliError;
use crate::cli::runtime::CliRuntime;
use crate::cli::trust::Trust;
use crate::cli::turn_shelf;
use crate::record::{
    KeepConversation, MemoryUse, ReadRecord, Recorded, RecordsConfig, RunRecorder, StoredRecord,
    TurnBegan, TurnEnding, TurnOver, TurnRecords, WhenKept,
};
use crate::types::{ConversationId, TurnId};

/// How long the last write of a turn's record may take before the command
/// goes on without it. The answer is already on screen by then; what waits
/// is the next message, or the end of a one-shot command.
const LAST_WRITE_WAIT: Duration = Duration::from_secs(30);

/// Where the records of chat turns are kept: a folder per conversation,
/// beside the session database.
pub(super) fn directory(db_path: impl AsRef<Path>) -> PathBuf {
    beside(db_path).join("turns")
}

/// The folder the session database is in.
pub(super) fn beside(db_path: impl AsRef<Path>) -> PathBuf {
    db_path
        .as_ref()
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

/// Removes the records of a conversation whose session was deleted, in a
/// command that runs no [`TurnRecords`]. Returns how many there were.
pub(super) async fn remove(
    db_path: &str,
    conversation: &ConversationId,
) -> Result<usize, CliError> {
    let folder = directory(db_path).join(conversation.to_string());
    let at = folder.clone();
    tokio::task::spawn_blocking(move || crate::record::shelf::remove(&at, None))
        .await
        .map_err(std::io::Error::other)
        .and_then(|removed| removed)
        .map_err(|error| {
            CliError::request(format!(
                "the session is deleted, but the records of its turns are left in '{}': {error}. \
                 They hold what was said, so delete that folder yourself",
                folder.display()
            ))
        })
}

/// Keeps a record of each turn of a chat, or of a one-shot message.
pub(super) struct ChatRecords {
    records: ActorHandle,
    conversation: ConversationId,
    /// Where the conversation's records are.
    folder: PathBuf,
    /// The folder the chat's tools work in.
    workspace: PathBuf,
    /// The most all records may take, in MiB. 0 for no limit.
    limit_mb: u64,
}

/// What the command knows of the chat whose turns are recorded.
pub(super) struct Chat<'a> {
    pub(super) conversation: &'a ConversationId,
    pub(super) session: &'a str,
    pub(super) memory: Option<MemoryUse>,
    pub(super) tool_history: bool,
}

impl ChatRecords {
    /// Starts recording a chat's turns. `None` when the config says not to,
    /// or when the actor that records them does not answer.
    pub(super) async fn start(
        rt: &CliRuntime,
        trust: &Trust,
        limit_mb: Option<u64>,
        chat: Chat<'_>,
    ) -> Option<Self> {
        let limit_mb = limit_mb.unwrap_or(turn_shelf::DEFAULT_LIMIT_MB);
        let config = RecordsConfig::new(rt.records_directory()).with_limit_mb(limit_mb);
        let records = TurnRecords::start(&rt.ai, config).await;
        let keep = KeepConversation::new(chat.conversation.clone(), &trust.workspace)
            .in_session(chat.session)
            .told(chat.memory)
            .keeps_tool_history(chat.tool_history)
            .approving(trust.approval);
        let kept = match records.ask(keep).await {
            Ok(kept) => kept,
            Err(error) => {
                tracing::warn!(%error, "this chat's turns are not recorded");
                return None;
            }
        };
        Some(Self {
            records,
            conversation: kept.conversation,
            folder: kept.folder,
            workspace: trust.workspace.clone(),
            limit_mb,
        })
    }

    /// Starts the record of the turn that `message` opens. The file is
    /// written as the turn goes, so a chat that is killed leaves it.
    pub(super) async fn begin(
        &self,
        turn: &TurnId,
        message: &str,
        sources: &[ContextSource],
    ) -> Result<RunRecorder, String> {
        let began = TurnBegan::new(self.conversation.clone(), turn.clone(), message)
            .context_sources(sources.iter().cloned());
        match self.records.ask(began).await {
            Ok(ready) => ready.recorder.map_err(|error| error.to_string()),
            Err(error) => Err(error.to_string()),
        }
    }

    /// Ends the record of a turn and returns what it says. The disk is not
    /// waited for: [`kept`](Self::kept) does that.
    pub(super) async fn over(&self, turn: &TurnId, ending: TurnEnding) -> Result<Recorded, String> {
        let over = TurnOver::new(self.conversation.clone(), turn.clone(), ending);
        match self.records.ask(over).await {
            Ok(recorded) => recorded.result.map_err(|error| error.to_string()),
            Err(error) => Err(error.to_string()),
        }
    }

    /// Waits for the last write of a turn's record. Returns what to tell
    /// the person when older records were removed for it, or why the record
    /// was not kept.
    pub(super) async fn kept(&self, turn: &TurnId) -> Result<Option<String>, String> {
        let when = WhenKept::new(self.conversation.clone(), turn.clone());
        let kept = self
            .records
            .ask_with_timeout(when, LAST_WRITE_WAIT)
            .await
            .map_err(|error| format!("could not write the run record: {error}"))?;
        kept.result.map_err(|error| error.to_string())?;
        Ok(turn_shelf::said(
            kept.removed,
            kept.removed_bytes,
            self.limit_mb,
        ))
    }

    /// The conversation's last recorded turn, for a chat that is taken up
    /// again or opened after a one-shot message. `None` when no record can
    /// be read.
    pub(super) async fn last(&self) -> Option<StoredRecord> {
        let read = self
            .records
            .ask(ReadRecord::last(self.conversation.clone()))
            .await
            .ok()?;
        read.result.unwrap_or_else(|error| {
            tracing::debug!(%error, "the last turn's record could not be read");
            None
        })
    }

    /// The folder the chat's tools work in.
    pub(super) fn workspace(&self) -> &Path {
        &self.workspace
    }

    /// Where `/again` keeps its runs: beside the folder of turn records,
    /// not inside it. What is in there is one folder per conversation, kept
    /// under a size limit.
    pub(super) fn again(&self) -> PathBuf {
        self.folder
            .parent()
            .and_then(Path::parent)
            .unwrap_or(&self.folder)
            .join("again")
    }
}
