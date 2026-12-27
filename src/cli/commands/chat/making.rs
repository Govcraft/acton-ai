//! What each conversation of one `chat` command is made with.
//!
//! There is one to begin with. When the person goes back to before an
//! earlier message, the session goes on as another conversation, and the
//! chat is opened again on that: the same runtime, prompt and tools, with
//! what belongs to one conversation made anew.

use acton_reactive::prelude::*;

use super::ChatArgs;
use crate::cli::chat_records::{Chat, ChatRecords};
use crate::cli::chat_session::{self, SessionChoice};
use crate::cli::error::CliError;
use crate::cli::project::Project;
use crate::cli::runtime::CliRuntime;
use crate::cli::settings::{self, Sheet};
use crate::cli::trust::Trust;
use crate::config::conversation::{ConversationSettings, OpensOn};
use crate::config::tool::StartedSettingsTool;
use crate::conversation::Conversation;
use crate::llm::SamplingParams;
use crate::memory::facts::window_holds_memory;
use crate::memory::{MemoryTold, MemoryTools, ProjectMemoryConfig};
use crate::record::MemoryUse;
use crate::session::open::OpenedChat;
use crate::session::row::Row;

/// What the chat's conversations have in common.
pub(super) struct Making<'a> {
    pub(super) rt: &'a CliRuntime,
    pub(super) args: &'a ChatArgs,
    pub(super) trust: &'a Trust,
    pub(super) project: &'a Project,
    pub(super) store: &'a ActorHandle,
    /// The name of the session, whatever conversation it goes on as.
    pub(super) session: &'a str,
    /// Whether the person wants what earlier chats saved about the project.
    pub(super) memory_wanted: bool,
}

/// What belongs to one conversation, made for the one the session goes on
/// as.
pub(super) struct OpenAgain {
    pub(super) opened: OpenedChat,
    pub(super) conv: Conversation,
    pub(super) memory: Option<Memory>,
    pub(super) settings_tool: Option<StartedSettingsTool>,
    pub(super) rows: std::sync::Arc<[Row]>,
    /// The provider the chat is on.
    pub(super) provider: String,
}

/// The project's facts for one conversation: the actor that answers for
/// them, and what the model is told of them.
pub(super) type Memory = (ActorHandle, MemoryTold);

impl Making<'_> {
    /// The room the model of `provider` has, in tokens, where it is known.
    pub(super) fn window_of(&self, provider: &str) -> Option<usize> {
        let window = self.rt.ai.context_window_for(provider)?;
        Some(window.config().max_tokens)
    }

    /// Reads what earlier chats saved about the project, for a conversation
    /// with `provider`. `None` when it is not wanted or the model has no
    /// room for it.
    pub(super) async fn memory(&self, provider: &str) -> Result<Option<Memory>, CliError> {
        if !(self.memory_wanted && window_holds_memory(self.window_of(provider))) {
            return Ok(None);
        }
        let config = ProjectMemoryConfig::new(self.rt.open_facts().await?, self.project.key())
            .in_app(crate::cli::APP_NAME)
            .for_session(self.session)
            .counting_turns_in(self.store.clone())
            .within(self.rt.ai.context_window_for(provider));
        self.rt.open_memory(config).await.map(Some)
    }

    /// The conversation that goes on where `opened` was left.
    ///
    /// The exit tool is always there, because the interactive loop depends
    /// on the model being able to end the chat with it.
    pub(super) async fn conversation(
        &self,
        opened: &OpenedChat,
        system: &str,
        sampling: SamplingParams,
        own_provider: Option<&str>,
        memory: Option<&Memory>,
        sheet: Option<&Sheet>,
    ) -> Result<(Conversation, Option<StartedSettingsTool>), CliError> {
        let mut conv = opened
            .conversation(&self.rt.ai)
            .system(system)
            .sampling(sampling)
            .with_exit_tool();
        if let Some((_, told)) = memory {
            conv = conv.restore(told.resume(opened.history.clone()));
        }
        if self.args.no_tool_history {
            conv = conv.keep_tool_rounds(false);
        }
        if let Some((memory, _)) = memory {
            // The tools act for this project and this session and nothing
            // else. Each call is a request to the chat's memory actor, and
            // is checked, asked about and audited like any other tool call.
            conv = MemoryTools::new(memory.clone()).install(conv)?;
        }
        // The model can look its own settings up instead of guessing at them
        // from the files it happens to see, and propose a change to a few.
        // The open chat stops the tool as it ends.
        let settings_tool = match sheet {
            Some(sheet) => {
                let tool = settings::tool::start(&self.rt.ai, sheet.clone()).await;
                conv = tool.install(conv)?;
                Some(tool)
            }
            None => None,
        };
        let conv = conv.build().await;
        if let Some(own) = own_provider {
            conv.set_provider(own.to_string()).await?;
        }
        Ok((conv, settings_tool))
    }

    /// Opens the session again after it went back, with what the chat had
    /// chosen for itself until then.
    pub(super) async fn open_again(
        &self,
        system: &str,
        chosen: &ConversationSettings,
        sheet: Option<&Sheet>,
    ) -> Result<OpenAgain, CliError> {
        let choice = SessionChoice::Named {
            name: self.session.to_string(),
            create_if_missing: false,
        };
        // The session is there, and keeps the prompt it was made with.
        let opened = chat_session::open(self.store, &choice, self.project, "").await?;
        let own = self.own_provider(chosen);
        let default = self.rt.ai.default_provider_name();
        let provider = own.clone().unwrap_or_else(|| default.to_string());
        let memory = self.memory(&provider).await?;
        let sampling = chosen.sampling();
        let conv = self.conversation(
            &opened,
            system,
            sampling,
            own.as_deref(),
            memory.as_ref(),
            sheet,
        );
        let (conv, settings_tool) = conv.await?;
        let rows = chat_session::rows(&opened, self.store).await?;
        Ok(OpenAgain {
            opened,
            conv,
            memory,
            settings_tool,
            rows,
            provider,
        })
    }

    /// The provider that a chat with these settings is on, when it is not
    /// the one every chat starts on.
    fn own_provider(&self, own: &ConversationSettings) -> Option<String> {
        match own.opens_on(&self.rt.ai.providers()) {
            OpensOn::Chosen(name) if name != self.rt.ai.default_provider_name() => Some(name),
            _ => None,
        }
    }

    /// Records the turns of `conv`, with `records` when another
    /// conversation of this chat was recorded before.
    pub(super) async fn records(
        &self,
        conv: &Conversation,
        memory: Option<&Memory>,
        limit_mb: Option<u64>,
        records: Option<ActorHandle>,
    ) -> Option<ChatRecords> {
        // What a record of a turn says of the chat it belongs to.
        let chat = Chat {
            conversation: conv.id(),
            session: self.session,
            // A chat has the tools to change what is saved.
            memory: memory.map(|(_, told)| MemoryUse::of(told)),
            tool_history: conv.keeps_tool_rounds(),
        };
        ChatRecords::start(self.rt, self.trust, limit_mb, chat, records).await
    }
}
