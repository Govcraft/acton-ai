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
use crate::cli::settings;
use crate::cli::trust::Trust;
use crate::config::conversation::{ConversationSettings, OpensOn};
use crate::conversation::Conversation;
use crate::llm::SamplingParams;
use crate::memory::{MemoryTold, MemoryTools, ProjectMemoryConfig};
use crate::record::MemoryUse;
use crate::session::open::OpenedChat;

/// What the chat's conversations have in common.
pub(super) struct Making<'a> {
    pub(super) rt: &'a CliRuntime,
    pub(super) args: &'a ChatArgs,
    pub(super) trust: &'a Trust,
    pub(super) project: &'a Project,
    pub(super) store: &'a ActorHandle,
    /// The name of the session, whatever conversation it goes on as.
    pub(super) session: &'a str,
}

/// The project's facts for one conversation: the actor that answers for
/// them, and what the model is told of them.
pub(super) type Memory = (ActorHandle, MemoryTold);

impl Making<'_> {
    /// Reads what earlier chats saved about the project, for a conversation
    /// with `provider`.
    pub(super) async fn memory(&self, provider: &str) -> Result<Memory, CliError> {
        let config = ProjectMemoryConfig::new(self.rt.open_facts().await?, self.project.key())
            .in_app(crate::cli::APP_NAME)
            .for_session(self.session)
            .counting_turns_in(self.store.clone())
            .within(self.rt.ai.context_window_for(provider));
        self.rt.open_memory(config).await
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
        keeper: Option<&ActorHandle>,
    ) -> Result<Conversation, CliError> {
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
        if let Some(keeper) = keeper {
            // The model can look its own settings up instead of guessing at
            // them from the files it happens to see.
            conv = settings::tool::install(conv, keeper.clone())?;
        }
        let conv = conv.build().await;
        if let Some(own) = own_provider {
            conv.set_provider(own.to_string()).await?;
        }
        Ok(conv)
    }

    /// Opens the session again after it went back.
    pub(super) async fn open_again(&self) -> Result<OpenedChat, CliError> {
        let choice = SessionChoice::Named {
            name: self.session.to_string(),
            create_if_missing: false,
        };
        // The session is there, and keeps the prompt it was made with.
        chat_session::open(self.store, &choice, self.project, "").await
    }

    /// The provider that a chat with these settings is on, when it is not
    /// the one every chat starts on.
    pub(super) fn own_provider(&self, own: &ConversationSettings) -> Option<String> {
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
