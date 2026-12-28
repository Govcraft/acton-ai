//! The files a chat's tools change, kept so that going back can undo it.
//!
//! The library's [`KeptFiles`] keeps them. Here is what only the command
//! knows: where they go and how much room they may take.

use acton_reactive::prelude::*;

use crate::cli::runtime::CliRuntime;
use crate::config::CliFileConfig;
use crate::kept_files::{KeepFilesOf, KeptFiles, KeptFilesConfig, DEFAULT_KEPT_LIMIT_MB};
use crate::types::ConversationId;

/// Keeps the files that the turns of one chat change.
pub(super) struct ChatChanges {
    kept: ActorHandle,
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
        let config = KeptFilesConfig::new(rt.chat_files().kept_files)
            .with_limit_mb(limit.unwrap_or(DEFAULT_KEPT_LIMIT_MB))
            .with_sessions_in(sessions, rt.session_database());
        let kept = KeptFiles::start(rt.ai.runtime(), config).await;
        let opened = kept.ask(KeepFilesOf::new(conversation.clone())).await;
        let failed = match opened.map(|opened| opened.result) {
            Ok(Ok(())) => {
                return Some(Self { kept });
            }
            Ok(Err(error)) => error.to_string(),
            Err(error) => error.to_string(),
        };
        tracing::warn!(error = %failed, "files this chat changes are not kept");
        None
    }

    /// The same for the conversation the chat goes on as, once it went back.
    pub(super) async fn on_to(self, conversation: &ConversationId) -> Option<Self> {
        let opened = self
            .kept
            .ask(KeepFilesOf::new(conversation.clone()))
            .await
            .map_err(|error| error.to_string())
            .and_then(|opened| opened.result.map_err(|error| error.to_string()));
        match opened {
            Ok(()) => Some(self),
            Err(error) => {
                tracing::warn!(%error, "files this chat changes are not kept");
                None
            }
        }
    }

    /// Stops keeping them. What is kept stays.
    pub(super) async fn stop(self) {
        let _ = self.kept.stop().await;
    }

    /// The actor that keeps them.
    pub(super) const fn handle(&self) -> &ActorHandle {
        &self.kept
    }
}
