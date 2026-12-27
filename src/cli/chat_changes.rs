//! The files a chat's tools change, kept so that going back can undo it.
//!
//! The library's [`KeptFiles`] keeps them. Here is what only the command
//! knows: where they go and how much room they may take.

use std::path::{Path, PathBuf};

use acton_reactive::prelude::*;

use crate::cli::chat_records::beside;
use crate::cli::runtime::CliRuntime;
use crate::config::CliFileConfig;
use crate::conversation::TurnOptions;
use crate::kept_files::{
    KeepFilesOf, KeepTurnFiles, KeptFiles, KeptFilesConfig, DEFAULT_KEPT_LIMIT_MB,
};
use crate::types::{ConversationId, TurnId};

/// Where changed files are kept: beside the session database.
pub(super) fn directory(db_path: impl AsRef<Path>) -> PathBuf {
    beside(db_path).join("kept")
}

/// Keeps the files that the turns of one chat change.
pub(super) struct ChatChanges {
    kept: ActorHandle,
    conversation: ConversationId,
}

impl ChatChanges {
    /// Starts keeping them. `None` when the config says not to, or when
    /// they can't be kept: the chat goes on without.
    ///
    /// `sessions` is the store of the run's session database.
    pub(super) async fn start(
        rt: &CliRuntime,
        config: &CliFileConfig,
        sessions: &ActorHandle,
        conversation: &ConversationId,
    ) -> Option<Self> {
        if !config.keep_changes.unwrap_or(true) {
            return None;
        }
        let limit = config.keep_changes_max_mb;
        let config = KeptFilesConfig::new(directory(rt.session_database()))
            .with_limit_mb(limit.unwrap_or(DEFAULT_KEPT_LIMIT_MB))
            .with_sessions_in(sessions, rt.session_database());
        let kept = KeptFiles::start(rt.ai.runtime(), config).await;
        let opened = kept.ask(KeepFilesOf::new(conversation.clone())).await;
        let failed = match opened.map(|opened| opened.result) {
            Ok(Ok(())) => {
                return Some(Self {
                    kept,
                    conversation: conversation.clone(),
                })
            }
            Ok(Err(error)) => error.to_string(),
            Err(error) => error.to_string(),
        };
        tracing::warn!(error = %failed, "files this chat changes are not kept");
        None
    }

    /// Has the turn that `options` are for keep what it changes.
    pub(super) async fn keep(&self, turn: &TurnId, options: TurnOptions) -> TurnOptions {
        let begins = KeepTurnFiles::new(self.conversation.clone(), turn.clone());
        let failed = match self.kept.ask(begins).await.map(|ready| ready.result) {
            Ok(Ok(files)) => return options.turn_id(turn.clone()).keep_files(&files),
            Ok(Err(error)) => error.to_string(),
            Err(error) => error.to_string(),
        };
        tracing::warn!(error = %failed, "files this turn changes are not kept");
        options
    }
}
