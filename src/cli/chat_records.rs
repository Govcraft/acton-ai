//! The records of a chat's turns, as the command keeps them.
//!
//! The library's [`TurnRecords`] makes the records and writes them. Here is
//! what only the command knows: where they go, how much room they may
//! take, how long the person waits for a write, and what they are told.

use std::path::{Path, PathBuf};
use std::time::Duration;

use acton_reactive::prelude::*;

use crate::audit::ContextSource;
use crate::cli::chat_changes;
use crate::cli::error::CliError;
use crate::cli::runtime::CliRuntime;
use crate::cli::trust::Trust;
use crate::cli::turn_shelf;
use crate::record::remover;
use crate::record::{
    ContextAt, KeepConversation, MemoryUse, ReadContext, ReadRecord, Recorded, RecordsConfig,
    RunRecorder, StoredRecord, TurnBegan, TurnEnding, TurnOver, TurnRecords, WhenKept, WhichTurn,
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

/// Where `/again` keeps its runs: beside the folder of turn records, not
/// inside it. What is in there is one folder per conversation, kept under a
/// size limit of its own.
fn runs_beside(turns: &Path) -> PathBuf {
    turns.with_file_name("again")
}

/// The folders the command keeps records in, given that of the turns.
fn folders(turns: PathBuf) -> RecordsConfig {
    let runs = runs_beside(&turns);
    RecordsConfig::new(turns).with_runs(runs)
}

/// Every folder in which something is kept of a conversation.
pub(super) fn all_folders(db_path: impl AsRef<Path>) -> RecordsConfig {
    let kept = chat_changes::directory(&db_path);
    folders(directory(db_path)).with_kept_files(kept)
}

/// How many records went with a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Gone {
    pub(super) turns: usize,
    /// Those of the runs that `/again` made of its turns.
    pub(super) runs: usize,
    /// The turns that had files kept.
    pub(super) kept_files: usize,
}

/// Removes the records of a conversation whose session was deleted, in a
/// command that runs no [`TurnRecords`].
pub(super) async fn remove(db_path: &str, conversation: &ConversationId) -> Result<Gone, CliError> {
    let removed = remover::remove(&all_folders(db_path), conversation, None).await;
    match removed.result {
        Ok(turns) => Ok(Gone {
            turns,
            runs: removed.runs,
            kept_files: removed.kept_files,
        }),
        Err(error) => Err(CliError::request(format!(
            "the session is deleted, but some of what was kept of it is left: \
             {error}. It holds what was said or what was in your files, so \
             delete that folder yourself"
        ))),
    }
}

/// Keeps a record of each turn of a chat, or of a one-shot message.
pub(super) struct ChatRecords {
    records: ActorHandle,
    conversation: ConversationId,
    /// Where the conversation's records are.
    folder: PathBuf,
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
        let config = folders(rt.records_directory()).with_limit_mb(limit_mb);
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

    /// What a turn sent the model, and the turns beside it. `None` when
    /// there is no such turn.
    pub(super) async fn context(&self, which: WhichTurn) -> Option<ContextAt> {
        let conversation = self.conversation.clone();
        let mut asked = ReadContext::last(conversation);
        asked.which = which;
        self.records.ask(asked).await.ok()?.at
    }

    /// The session's conversation, which the records are kept under. The
    /// chat's own ID is another one: it is new each time a session is
    /// opened.
    pub(super) const fn conversation(&self) -> &ConversationId {
        &self.conversation
    }

    /// The actor that keeps the records.
    pub(super) const fn handle(&self) -> &ActorHandle {
        &self.records
    }

    /// Where `/again` keeps its runs.
    pub(super) fn again(&self) -> PathBuf {
        runs_beside(self.folder.parent().unwrap_or(&self.folder))
    }

    /// The most all records of turns may take, in MiB, and all records of
    /// runs. 0 for no limit.
    pub(super) const fn limit_mb(&self) -> u64 {
        self.limit_mb
    }
}
