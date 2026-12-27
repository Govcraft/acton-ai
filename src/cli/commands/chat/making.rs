//! What each conversation of one `chat` command is made with.
//!
//! There is one to begin with. When the person goes back to before an
//! earlier message, the session goes on as another conversation, and the
//! chat is opened again on that: the same runtime, prompt and tools, with
//! what belongs to one conversation made anew.

use acton_reactive::prelude::*;

use super::{gone_provider, with_screen_note, AskedFor, ChatArgs, Listed};
use crate::cli::chat_changes::ChatChanges;
use crate::cli::chat_records::{Chat, ChatRecords};
use crate::cli::chat_session::{self, SessionChoice};
use crate::cli::error::CliError;
use crate::cli::project::Project;
use crate::cli::runtime::CliRuntime;
use crate::cli::settings::keeper::{self, Reach};
use crate::cli::settings::{self, Flags, Launch, Ready, Relist, Running, Sheet, Source};
use crate::cli::trust::Trust;
use crate::cli::typed::ChatTyped;
use crate::config::conversation::{ConversationSettings, OpensOn};
use crate::config::tool::StartedSettingsTool;
use crate::config::CliFileConfig;
use crate::conversation::{Conversation, DEFAULT_SYSTEM_PROMPT};
use crate::memory::facts::window_holds_memory;
use crate::memory::{MemoryTold, MemoryTools, ProjectMemoryConfig};
use crate::record::MemoryUse;
use crate::session::open::OpenedChat;
use crate::session::row::Row;
use std::sync::Arc;

/// What the chat's conversations have in common.
pub(super) struct Making<'a> {
    pub(super) rt: &'a CliRuntime,
    pub(super) args: &'a ChatArgs,
    pub(super) trust: &'a Trust,
    pub(super) project: &'a Project,
    pub(super) store: &'a ActorHandle,
    /// The `[cli]` section.
    pub(super) defaults: &'a CliFileConfig,
    /// `--provider`.
    pub(super) provider_override: Option<&'a str>,
    /// What else the command line asked for.
    pub(super) flags: AskedFor,
    /// What `/settings` lists. `None` with nobody at the terminal.
    pub(super) listed: Option<&'a Listed>,
    /// Whether the system prompt has the project's instruction files. With
    /// somebody at the terminal the session puts them there, once they were
    /// asked about them.
    pub(super) tells_of_files: bool,
    /// Whether turns are recorded.
    pub(super) records: bool,
}

/// A chat this command has open, and what was made for it alone.
pub(super) struct Open {
    pub(super) opened: OpenedChat,
    pub(super) conv: Conversation,
    /// What the chat was sent with when it was opened: its own settings,
    /// with what this command asked for over them.
    pub(super) settings: ConversationSettings,
    /// The provider the chat is on.
    pub(super) provider: String,
    /// What the model is told, without what the session adds.
    system: String,
    pub(super) memory: Option<Memory>,
    /// Owns what `/settings` shows and changes. `None` with nobody at the
    /// terminal, and so is the sheet.
    pub(super) keeper: Option<ActorHandle>,
    sheet: Option<Sheet>,
    pub(super) settings_tool: Option<StartedSettingsTool>,
    /// The files its tools change, for going back.
    pub(super) changes: Option<ChatChanges>,
    /// What keeps a record of its turns, until the chat's screen takes it.
    pub(super) records: Option<ChatRecords>,
    /// What was typed in it, until the screen takes that.
    pub(super) typed: Option<(ChatTyped, Vec<String>)>,
    /// What there is to draw. Empty with nobody at the terminal.
    pub(super) rows: Arc<[Row]>,
    /// That the chat is not on the provider it would be expected on.
    pub(super) moved_note: Option<String>,
    /// What there is to say of the project's memory.
    pub(super) memory_note: Option<String>,
}

/// The project's facts for one conversation: the actor that answers for
/// them, and what the model is told of them.
pub(super) type Memory = (ActorHandle, MemoryTold);

/// What a chat is sent with, settled before anything is made for it.
struct Settled {
    /// What the session remembers.
    remembered: ConversationSettings,
    /// The same, under this command's flags.
    own: ConversationSettings,
    provider: String,
    moved_note: Option<String>,
}

impl Making<'_> {
    /// Makes what `opened` needs to go on. `source` is where the session's
    /// name came from, for `/settings`.
    ///
    /// # Errors
    ///
    /// When nobody can say that the chat may be sent to the provider it
    /// would go on with, and when a part of it cannot be made.
    pub(super) async fn open(&self, opened: OpenedChat, source: Source) -> Result<Open, CliError> {
        let settled = self.settle(&opened)?;
        let session = opened.session.name.as_str();
        tracing::info!(
            session,
            origin = if opened.created { "created" } else { "resumed" },
            conversation_id = %opened.session.conversation_id,
            history_len = opened.history.len(),
            project = %self.project.root().display(),
            "chat session resolved",
        );
        let system = self.system(&opened);
        // What earlier chats saved about this project. Like the AGENTS.md
        // files, the facts are read fresh each time and never stored with
        // the session, so one that is corrected or forgotten is gone from
        // the next start.
        let memory = self.memory(session, &settled.provider).await?;
        let memory_note = self.memory_note(memory.as_ref(), &settled.provider);
        let (keeper, sheet) = self.keeper(session, source, &settled).await?;
        let (conv, settings_tool) = self
            .conversation(
                &opened,
                &system,
                &settled.own,
                memory.as_ref(),
                sheet.as_ref(),
            )
            .await?;
        let changes = ChatChanges::start(self.rt, self.defaults, self.store, conv.id()).await;
        let records = self.recorded(session, &conv, memory.as_ref(), None).await;
        let (rows, typed) = if self.listed.is_some() {
            let rows = chat_session::rows(&opened, self.store).await?;
            let typed = ChatTyped::open(self.rt, conv.id(), session, None).await;
            (rows, typed)
        } else {
            Default::default()
        };
        Ok(Open {
            opened,
            conv,
            settings: settled.own,
            provider: settled.provider,
            system,
            memory,
            keeper,
            sheet,
            settings_tool,
            changes,
            records,
            typed,
            rows,
            moved_note: settled.moved_note,
            memory_note,
        })
    }

    /// Opens the session again after it went back, with what the chat had
    /// `chosen` for itself until then. What belongs to one conversation is
    /// made anew for it, and everything else goes on: the settings with
    /// what was changed in them, and `recorded_by`, which keeps the records.
    ///
    /// # Errors
    ///
    /// When a part of it cannot be made. The chat cannot go on then.
    pub(super) async fn go_on(
        &self,
        open: &mut Open,
        chosen: ConversationSettings,
        recorded_by: Option<ActorHandle>,
    ) -> Result<(), CliError> {
        if let Some((before, _)) = open.memory.take() {
            let _ = before.stop().await;
        }
        let session = open.opened.session.name.clone();
        let choice = SessionChoice::Named {
            name: session.clone(),
            create_if_missing: false,
        };
        // The session is there, and keeps the prompt it was made with.
        open.opened = chat_session::open(self.store, &choice, self.project, "").await?;
        open.provider = self
            .own_provider(&chosen)
            .unwrap_or_else(|| self.rt.ai.default_provider_name().to_string());
        open.memory = self.memory(&session, &open.provider).await?;
        let went_on_from = open.conv.id().clone();
        (open.conv, open.settings_tool) = self
            .conversation(
                &open.opened,
                &open.system,
                &chosen,
                open.memory.as_ref(),
                open.sheet.as_ref(),
            )
            .await?;
        open.settings = chosen;
        open.rows = chat_session::rows(&open.opened, self.store).await?;
        let id = open.conv.id();
        open.changes = match open.changes.take() {
            Some(changes) => changes.on_to(id).await,
            None => None,
        };
        open.records = match recorded_by {
            Some(by) => {
                self.recorded(&session, &open.conv, open.memory.as_ref(), Some(by))
                    .await
            }
            None => None,
        };
        open.typed = ChatTyped::open(self.rt, id, &session, Some(&went_on_from)).await;
        Ok(())
    }

    /// Settles which provider the chat goes on with, and with what.
    fn settle(&self, opened: &OpenedChat) -> Result<Settled, CliError> {
        // What the session remembers of the settings changed in it comes under
        // this command's flags and over the configuration.
        let remembered = opened.settings.clone();
        let own = remembered.clone().asked_for(
            self.provider_override.map(str::to_string),
            self.args.sampling.params(self.args.extra_body.as_ref()),
        );
        let sampling = own.sampling();
        // A session that was moved to another provider reopens on it, unless
        // this command names one. A provider the configuration no longer has
        // cannot answer, and the chat says so.
        let opens_on = own.opens_on(&self.rt.ai.providers());
        let default = self.rt.ai.default_provider_name();
        let moved_note = match &opens_on {
            // The conversation stayed on this machine or the person's own
            // network, and the provider that would answer now is elsewhere.
            // Nothing is sent there on the strength of a default.
            OpensOn::AskFirst { gone, host } => {
                let program = crate::cli::program_name();
                let gone = gone_provider(gone, &self.rt.ai.providers());
                return Err(CliError::configuration(format!(
                    "session '{}' was on {gone}. The default provider, '{default}', would send this conversation to \
                     {host}, and until now it stayed on this machine or your own network. Nothing \
                     was sent. Name the provider to use: `{program} chat --session {} --provider \
                     NAME`. `/model NAME` in the chat then keeps the session there.",
                    opened.session.name, opened.session.name
                )));
            }
            OpensOn::DefaultInstead { gone } => Some(format!(
                "This session was on {}. It is on '{default}' now.",
                gone_provider(gone, &self.rt.ai.providers())
            )),
            _ => None,
        };
        let own_provider = match opens_on {
            OpensOn::Chosen(name) if self.provider_override.is_none() => Some(name),
            _ => None,
        };
        // A chat that reopens on a provider other than the configuration's
        // says which, so that nobody takes one model's answers for another's.
        let moved_note = moved_note.or_else(|| {
            let own = own_provider.as_deref().filter(|own| *own != default)?;
            let model = self.rt.ai.provider_model(own);
            let model = model.unwrap_or_else(|| own.to_string());
            Some(format!(
                "This session is on '{own}' ({model}), where /model put it. Your configuration's \
                 default is '{default}'."
            ))
        });
        let provider = own_provider
            .clone()
            .unwrap_or_else(|| self.rt.ai.default_provider_name().to_string());
        self.rt.ai.check_sampling(&provider, &sampling)?;
        Ok(Settled {
            remembered,
            own,
            provider,
            moved_note,
        })
    }

    /// What the model is told in this chat, without what the session adds.
    fn system(&self, opened: &OpenedChat) -> String {
        // The CLI flag wins, followed by any prompt persisted
        // on the session, then the configured or library default.
        let (system, system_source) = if let Some(s) = self.args.system.clone() {
            (s, "cli-flag")
        } else if let Some(s) = opened.session.system_prompt.clone() {
            (s, "session-persisted")
        } else if let Some(s) = self.defaults.default_system_prompt.clone() {
            (s, "config-default")
        } else {
            (DEFAULT_SYSTEM_PROMPT.to_string(), "default")
        };

        tracing::info!(
            source = %system_source,
            len = system.len(),
            prompt = %system,
            "system prompt",
        );
        // A chat on the pinned screen tells the model how its answers are
        // shown. Like the instruction files, this is said on every run and
        // never stored with the session: a session resumed in a pipe is not
        // told it, and one with colours off is told what is true there.
        let note = self.listed.and_then(|_| crate::cli::chat_ui::screen_note());
        let system = match note {
            Some(note) => with_screen_note(&system, note),
            None => system,
        };
        if self.tells_of_files {
            self.rt.system_prompt(&system)
        } else {
            system
        }
    }

    /// Starts what owns the settings `/settings` shows and changes. It is
    /// told how to reach the two actors a change can take effect in at
    /// once: the approval desk and the conversation.
    async fn keeper(
        &self,
        session: &str,
        session_source: Source,
        settled: &Settled,
    ) -> Result<(Option<ActorHandle>, Option<Sheet>), CliError> {
        let Some((config, origins, provider_from)) = self.listed else {
            return Ok((None, None));
        };
        let ready: Vec<Ready> = self
            .rt
            .ai
            .provider_names()
            .map(|name| Ready {
                window: self
                    .rt
                    .ai
                    .context_window_for(&name)
                    .map(|window| window.config().max_tokens)
                    .zip(self.rt.ai.context_window_source(&name)),
                summaries: self.rt.ai.compaction_for(&name).is_some(),
                name,
            })
            .collect();
        // A chat with a provider on a ChatGPT plan lists the sign-in.
        let on_a_plan = self
            .rt
            .ai
            .provider_names()
            .any(|name| self.rt.ai.uses_chatgpt_plan(&name));
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        let signed_in = if on_a_plan {
            Some(
                crate::cli::runtime::chatgpt_not_ready(&self.rt.ai)
                    .await
                    .is_none(),
            )
        } else {
            None
        };
        #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
        let signed_in = on_a_plan.then_some(false);
        let relist = Relist {
            config: config.clone(),
            origins: origins.clone(),
            approval_flag: self.flags.approval,
            flags: Flags {
                effort: self.args.sampling.reasoning_effort,
                temperature: self.args.sampling.temperature,
                max_tokens: self.args.sampling.max_tokens,
            },
            provider_from: *provider_from,
            running: Running {
                approval: self.trust.approval,
                sandboxed: self.rt.ai.sandbox_config().is_some(),
                workspace: self.trust.workspace.clone(),
                workspace_flag: self.flags.workspace,
                window: None,
                summaries: false,
                tool_rounds: self.rt.ai.default_max_tool_rounds(),
                session: session.to_string(),
                session_source,
                remembered: settled.remembered.clone(),
                windows: Vec::new(),
                signed_in,
                caps_live: self.rt.ai.caps_follow_configuration(),
                limits_live: self.rt.ai.limits_live(),
            },
            ready,
        };
        let running = relist.on(&settled.provider);
        let sheet = settings::sheet(
            Launch {
                config,
                origins,
                provider_flag: self.provider_override,
                approval_flag: self.flags.approval,
                flags: relist.flags,
                provider_from: *provider_from,
            },
            Some(&running),
        )?;
        let reach = Reach {
            approvals: self.rt.approvals().cloned(),
            // The conversation is built below, and is handed over once
            // it exists.
            chat: None,
            own: settled.own.clone(),
            config: Some(self.rt.ai.config_keeper().clone()),
            relist: Some(relist),
            runtime: Some(self.rt.ai.clone()),
        };
        let mut runtime = self.rt.ai.runtime().clone();
        let keeper = keeper::start(&mut runtime, sheet.clone(), reach).await;
        Ok((Some(keeper), Some(sheet)))
    }

    /// What there is to say of the project's memory in a chat with
    /// `provider`.
    fn memory_note(&self, memory: Option<&Memory>, provider: &str) -> Option<String> {
        match (memory, self.window_of(provider)) {
            (Some((_, told)), _) => {
                crate::cli::project_memory::note(told, &crate::cli::program_name())
            }
            // Left out for want of room, not because anyone turned it off:
            // say so, or facts saved earlier seem to have been lost.
            (None, Some(tokens)) if self.memory_wanted() => Some(format!(
                "Memory is off in this chat: the model's window of {tokens} tokens is too small \
                 for it."
            )),
            (None, _) => None,
        }
    }

    /// Whether the person wants what earlier chats saved about the project.
    fn memory_wanted(&self) -> bool {
        !(self.args.no_memory || self.defaults.memory == Some(false))
    }

    /// The room the model of `provider` has, in tokens, where it is known.
    fn window_of(&self, provider: &str) -> Option<usize> {
        let window = self.rt.ai.context_window_for(provider)?;
        Some(window.config().max_tokens)
    }

    /// Reads what earlier chats saved about the project, for a conversation
    /// with `provider`. `None` when it is not wanted or the model has no
    /// room for it.
    async fn memory(&self, session: &str, provider: &str) -> Result<Option<Memory>, CliError> {
        if !(self.memory_wanted() && window_holds_memory(self.window_of(provider))) {
            return Ok(None);
        }
        let config = ProjectMemoryConfig::new(self.rt.open_facts().await?, self.project.key())
            .in_app(crate::cli::APP_NAME)
            .for_session(session)
            .counting_turns_in(self.store.clone())
            .within(self.rt.ai.context_window_for(provider));
        self.rt.open_memory(config).await.map(Some)
    }

    /// The conversation that goes on where `opened` was left.
    ///
    /// The exit tool is always there, because the interactive loop depends
    /// on the model being able to end the chat with it.
    async fn conversation(
        &self,
        opened: &OpenedChat,
        system: &str,
        settings: &ConversationSettings,
        memory: Option<&Memory>,
        sheet: Option<&Sheet>,
    ) -> Result<(Conversation, Option<StartedSettingsTool>), CliError> {
        let mut conv = opened
            .conversation(&self.rt.ai)
            .system(system)
            .sampling(settings.sampling())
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
        if let Some(own) = self.own_provider(settings) {
            conv.set_provider(own).await?;
        }
        Ok((conv, settings_tool))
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
    async fn recorded(
        &self,
        session: &str,
        conv: &Conversation,
        memory: Option<&Memory>,
        records: Option<ActorHandle>,
    ) -> Option<ChatRecords> {
        if !self.records {
            return None;
        }
        // What a record of a turn says of the chat it belongs to.
        let chat = Chat {
            conversation: conv.id(),
            session,
            // A chat has the tools to change what is saved.
            memory: memory.map(|(_, told)| MemoryUse::of(told)),
            tool_history: conv.keeps_tool_rounds(),
        };
        ChatRecords::start(
            self.rt,
            self.trust,
            self.defaults.record_chat_max_mb,
            chat,
            records,
        )
        .await
    }
}
