//! What each conversation of one `chat` command is made with.
//!
//! There is one to begin with. When the person goes back to before an
//! earlier message, the session goes on as another conversation, and the
//! chat is opened again on that: the same runtime, prompt and tools, with
//! what belongs to one conversation made anew.

use acton_reactive::prelude::*;

use super::place::{self, who_answers};
use super::{with_screen_note, AskedFor, ChatArgs, Listed};
use crate::cli::agents::AgentDesk;
use crate::cli::chat_changes::ChatChanges;
use crate::cli::chat_records::{Chat, ChatRecords};
use crate::cli::chat_session::{self, SessionChoice};
use crate::cli::error::CliError;
use crate::cli::project::Project;
use crate::cli::runtime::CliRuntime;
use crate::cli::settings::keeper::{self, OnTo, Reach};
use crate::cli::settings::{self, Flags, Launch, Ready, Relist, Running, Sheet, Source};
use crate::cli::trust::Trust;
use crate::cli::typed::ChatTyped;
use crate::config::conversation::{ConversationSettings, Finds, OpensOn};
use crate::config::keeper::EndWithItsChat;
use crate::config::tool::StartedSettingsTool;
use crate::config::{ApprovalMode, CliFileConfig, SettingsOutcome};
use crate::conversation::{Conversation, DEFAULT_SYSTEM_PROMPT};
use crate::error::{ActonAIError, ActonAIErrorKind};
use crate::facade::ActonAI;
use crate::llm::SamplingParams;
use crate::memory::facts::window_holds_memory;
use crate::memory::{MemoryTold, MemoryTools, ProjectMemoryConfig, ReleaseSession};
use crate::providers::ProviderInfo;
use crate::record::MemoryUse;
use crate::session::note::NewPlace;
use crate::session::open::{OpenError, OpenedChat};
use crate::session::row::Row;
use crate::tools::present_plan::PresentPlan;
use std::sync::Arc;

/// What the chat's conversations have in common.
pub(super) struct Making<'a> {
    pub(super) rt: &'a CliRuntime,
    pub(super) args: &'a ChatArgs,
    pub(super) trust: &'a Trust,
    pub(super) project: &'a Project,
    pub(super) store: &'a ActorHandle,
    /// The agents a chat can run as.
    pub(super) desk: &'a AgentDesk,
    /// The `[cli]` section.
    pub(super) defaults: &'a CliFileConfig,
    /// `--provider`.
    pub(super) provider_override: Option<&'a str>,
    /// How a chat is sent.
    pub(super) going: Going,
    /// What else the command line asked for.
    pub(super) flags: AskedFor,
    /// Whether the chat takes more than one message, so that there is
    /// something to leave.
    pub(super) goes_on: bool,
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
    /// Who the chat runs as.
    pub(super) agent_note: Option<String>,
    /// What there is to say of the project's memory.
    pub(super) memory_note: Option<String>,
    /// The new place the person agreed to when it was opened.
    agreed: Option<NewPlace>,
}

impl Open {
    /// Stops what was made for this chat alone. The session it was open as
    /// is closed already, and with it went its claim and its settings tool.
    pub(super) async fn let_go(self) {
        if let Some((memory, _)) = self.memory {
            let _ = memory.stop().await;
        }
        if let Some(changes) = self.changes {
            changes.stop().await;
        }
    }
}

/// The project's facts for one conversation: the actor that answers for
/// them, and what the model is told of them.
pub(super) type Memory = (ActorHandle, MemoryTold);

/// How the chats of this command are sent, whichever is open.
#[derive(Debug, Clone)]
pub(crate) struct Going {
    pub(crate) ai: ActonAI,
    /// `--provider`.
    pub(crate) provider_override: Option<String>,
    /// `--agent`.
    pub(crate) agent: Option<String>,
    /// How the command line says the model is sampled.
    pub(crate) sampling: SamplingParams,
}

/// What the configuration offers a chat that is opened now.
pub(crate) struct Standing {
    /// The provider that answers in a chat with none of its own. A default
    /// that was saved while the program ran counts from the next chat.
    pub(crate) default: String,
    /// The runtime's providers, with that one marked.
    pub(crate) providers: Vec<ProviderInfo>,
    /// Why the chat's own model could not be added again.
    not_added: Option<String>,
}

impl Standing {
    /// What `opened` finds. Its own model was added again if it could be, so
    /// one that is not among the providers is gone.
    pub(crate) fn finds(&self, opened: &OpenedChat) -> Finds<'_> {
        let finds = Finds::new(&self.providers)
            .standing_in(&self.default)
            .with_every_model_listed();
        if opened.history.is_empty() {
            finds.in_an_empty_chat()
        } else {
            finds
        }
    }

    /// What a chat was on that is not there now, as the end of a sentence.
    fn gone(&self, gone: &str) -> String {
        match &self.not_added {
            Some(why) => format!("the model '{gone}', which cannot be used now ({why})"),
            None => format!("the provider '{gone}', which the configuration no longer has"),
        }
    }
}

/// Who agreed to where a chat goes.
pub(super) enum Word {
    /// The person, to this place, or with nothing there was to ask.
    Person(Option<NewPlace>),
    /// Nobody could be asked.
    Nobody,
}

/// What a chat takes over from the one before it in this command.
#[derive(Clone)]
pub(super) struct Before {
    /// Who keeps the settings.
    pub(super) keeper: Option<ActorHandle>,
    /// Who keeps the records.
    pub(super) recorded_by: Option<ActorHandle>,
}

impl Going {
    /// What there is for `opened` to go on with. A model it was moved to
    /// that the configuration does not name is added again, for this run.
    pub(crate) async fn standing(&self, opened: &OpenedChat) -> Standing {
        let mut providers = self.ai.providers();
        let mut not_added = None;
        let opens_on = self.own(opened).opens_on(&Finds::new(&providers));
        if let OpensOn::ToAdd { provider, model } = opens_on {
            match self.ai.add_model(&provider, &model).await {
                Ok(_) => providers = self.ai.providers(),
                Err(error) => not_added = Some(why_not_added(&error)),
            }
        }
        let mut default = self.ai.default_provider_name().to_string();
        if self.provider_override.is_none() {
            let settings = self.ai.settings().await.ok();
            let saved = settings
                .as_ref()
                .and_then(|held| held.get("default_provider"));
            let saved = saved.map(|name| name.trim_matches('"'));
            if let Some(saved) = saved.filter(|name| providers.iter().any(|one| one.name == *name))
            {
                default = saved.to_string();
            }
        }
        for provider in &mut providers {
            provider.is_default = provider.name == default;
        }
        Standing {
            default,
            providers,
            not_added,
        }
    }

    /// Where `opened` would go with its next message, when that is somebody
    /// new.
    ///
    /// # Errors
    ///
    /// When the store cannot say where the chat went last.
    pub(super) async fn new_place(
        &self,
        opened: &OpenedChat,
        store: &ActorHandle,
        standing: &Standing,
    ) -> Result<Option<NewPlace>, OpenError> {
        let own = self.own(opened);
        opened.new_place(store, &own, &standing.finds(opened)).await
    }

    /// The agent of `--agent`, when `opened` is the chat that is to run as
    /// it.
    pub(crate) fn takes_on(&self, opened: &OpenedChat) -> Option<&str> {
        let runs_as = opened.settings.agent()?;
        let named = self.agent.as_deref();
        named.filter(|name| *name == runs_as.name)
    }

    /// The settings of `opened`, under this command's flags.
    pub(crate) fn own(&self, opened: &OpenedChat) -> ConversationSettings {
        let remembered = opened.settings.clone();
        remembered.asked_for(self.provider_override.clone(), self.sampling.clone())
    }

    /// Settles which provider the chat goes on with, and with what.
    ///
    /// `agreed` says that the person knows where the chat goes from here.
    ///
    /// # Errors
    ///
    /// When another provider than the chat's own would answer, somewhere
    /// other than on this machine, and nobody agreed to it, and when its provider does not take what the chat is sent with.
    pub(crate) fn settle(
        &self,
        opened: &OpenedChat,
        standing: &Standing,
        agreed: bool,
    ) -> Result<Settled, CliError> {
        // What the session remembers of the settings changed in it comes under
        // this command's flags and over the configuration.
        let mut remembered = opened.settings.clone();
        let mut own = self.own(opened);
        let sampling = own.sampling();
        // A session that was moved to another provider reopens on it, unless
        // this command names one. A provider the configuration no longer has
        // cannot answer, and the chat says so.
        let finds = standing.finds(opened);
        let opens_on = own.opens_on(&finds);
        let default = standing.default.as_str();
        let is_empty = opened.history.is_empty();
        let moved_note = match &opens_on {
            // Its provider was picked for what the agent does. In a chat in
            // which nothing was said there was nothing to ask about yet.
            OpensOn::AskFirst { gone, .. } if own.agent().is_some() && (is_empty || !agreed) => {
                let agent = own
                    .agent()
                    .map(|agent| agent.name.as_str())
                    .unwrap_or_default();
                return Err(CliError::request(format!(
                    "the agent '{agent}' answers on {}. Nothing was sent. {}",
                    standing.gone(gone),
                    place::another(&opened.session.name, self.takes_on(opened))
                )));
            }
            // They agreed to what answers now, so it is the chat's own from
            // here on.
            OpensOn::AskFirst { gone, by, .. } if agreed => {
                if let Some(provider) = finds.answering(&opens_on) {
                    remembered = remembered.starting_on(&provider, None);
                }
                own = remembered.clone().asked_for(None, self.sampling.clone());
                let gone = standing.gone(gone);
                Some(format!("This session was on {gone}. It is on '{by}' now."))
            }
            // Nothing is sent there on the strength of a default.
            OpensOn::AskFirst { gone, by, at } => {
                let gone = standing.gone(gone);
                let to = at.host().unwrap_or("a place that it does not name");
                let session = &opened.session.name;
                return Err(CliError::request(format!(
                    "session '{session}' was on {gone}. The default provider, '{by}', would send \
                     this conversation to {to}. Nothing was sent. {}",
                    place::another(session, self.takes_on(opened))
                )));
            }
            OpensOn::Instead { gone, by } => {
                let gone = standing.gone(gone);
                Some(format!("This session was on {gone}. It is on '{by}' now."))
            }
            _ => self.passed_over(opened, standing),
        };
        let stands_in = matches!(opens_on, OpensOn::Default | OpensOn::Instead { .. });
        let own_provider = match opens_on {
            OpensOn::Chosen(name) if self.provider_override.is_none() => Some(name),
            _ => None,
        };
        // A chat that reopens on a provider other than the configuration's
        // says which, so that nobody takes one model's answers for another's.
        let moved_note = moved_note.or_else(|| {
            let own = own_provider.as_deref().filter(|own| *own != default)?;
            let model = self.ai.provider_model(own);
            let model = model.unwrap_or_else(|| own.to_string());
            Some(format!(
                "This session is on '{own}' ({model}) and stays there. Your configuration's \
                 default is '{default}'. /model moves it."
            ))
        });
        let provider = own_provider.unwrap_or_else(|| default.to_string());
        // The runtime goes on sending to the default it started with, so a
        // chat on a newer one has to say so.
        if stands_in && default != self.ai.default_provider_name() {
            own = own.asked_for(Some(default.to_string()), self.sampling.clone());
        }
        self.ai.check_sampling(&provider, &sampling)?;
        Ok(Settled {
            remembered,
            own,
            provider,
            moved_note,
        })
    }

    /// What to say of a session whose own provider is gone and that this
    /// command names another one for. The flag holds for one run, so the
    /// next one would find it gone again.
    fn passed_over(&self, opened: &OpenedChat, standing: &Standing) -> Option<String> {
        let named = self.provider_override.as_deref()?;
        let own = &opened.settings;
        // One that only has to be added again is not gone.
        if let OpensOn::ToAdd { .. } = own.opens_on(&Finds::new(&standing.providers)) {
            return None;
        }
        match own.opens_on(&standing.finds(opened)) {
            OpensOn::AskFirst { gone, .. } | OpensOn::Instead { gone, .. } => Some(format!(
                "This session was on {}. It is on '{named}' for this run. `/model {named}` in the \
                 chat keeps it there.",
                standing.gone(&gone)
            )),
            _ => None,
        }
    }
}

/// Why a model could not be added, as a reason in the middle of a sentence.
fn why_not_added(error: &ActonAIError) -> String {
    let why = match &error.kind {
        ActonAIErrorKind::Configuration { reason, .. } => reason.clone(),
        _ => error.to_string(),
    };
    why.trim_end_matches('.').to_string()
}

/// What a chat is sent with, settled before anything is made for it.
pub(crate) struct Settled {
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
    /// `word` is what the person said to where the chat goes from here.
    /// `before` is what goes on from the chat before this one, when they
    /// changed to it from there.
    ///
    /// # Errors
    ///
    /// When nobody can say that the chat may be sent to the provider it
    /// would go on with, and when a part of it cannot be made.
    pub(super) async fn open(
        &self,
        opened: OpenedChat,
        source: Source,
        word: Word,
        before: Option<Before>,
    ) -> Result<Open, CliError> {
        // Where the chat goes is read once, here. What was asked before is
        // held against it: the configuration can have changed since.
        let standing = self.going.standing(&opened).await;
        let (by_a_person, agreed) = match word {
            Word::Person(agreed) => (true, agreed),
            Word::Nobody => (false, None),
        };
        let settled = self.going.settle(&opened, &standing, by_a_person)?;
        let place = self.going.new_place(&opened, self.store, &standing).await;
        if let Some(place) = place.map_err(chat_session::not_opened)? {
            let known = agreed.as_ref();
            if !by_a_person {
                place::refuse(&opened.session.name, self.going.takes_on(&opened), &place)?;
            } else if !known.is_some_and(|then| place.is_settled_by(then)) {
                return Err(CliError::request(format!(
                    "it would now go to {}, which you were not asked about. Nothing was sent.",
                    who_answers(&place)
                )));
            }
        }
        let (keeper, recorded_by) = match before {
            Some(before) => (before.keeper, before.recorded_by),
            None => (None, None),
        };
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
        // Read first: with nothing made yet, there is nothing to undo when
        // it fails.
        let rows = if self.listed.is_some() {
            chat_session::rows(&opened, self.store).await?
        } else {
            Default::default()
        };
        // What earlier chats saved about this project. Like the AGENTS.md
        // files, the facts are read fresh each time and never stored with
        // the session, so one that is corrected or forgotten is gone from
        // the next start.
        let memory = self.memory(session, &settled.provider).await?;
        let memory_note = self.memory_note(memory.as_ref(), &settled.provider);
        let made = async {
            let (keeper, sheet) = match keeper {
                Some(keeper) => self.on_to(keeper, session, source, &settled).await?,
                None => self.keeper(session, source, &settled).await?,
            };
            let (memory, sheet_now) = (memory.as_ref(), sheet.as_ref());
            let (conv, settings_tool) = self
                .conversation(&opened, &system, &settled.own, memory, sheet_now)
                .await?;
            Ok::<_, CliError>((keeper, sheet, conv, settings_tool))
        };
        let (keeper, sheet, conv, settings_tool) = match made.await {
            Ok(made) => made,
            Err(error) => {
                if let Some((memory, _)) = memory {
                    let _ = memory.stop().await;
                }
                return Err(error);
            }
        };
        let changes = ChatChanges::start(self.rt, self.defaults, self.store, conv.id()).await;
        let records = self
            .recorded(session, &conv, memory.as_ref(), recorded_by)
            .await;
        let typed = if self.listed.is_some() {
            ChatTyped::open(self.rt, conv.id(), session, None, &rows).await
        } else {
            None
        };
        let agent_note = match settled.own.agent() {
            Some(agent) => Some(self.desk.said_of(agent, &conv).await),
            None => None,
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
            agent_note,
            memory_note,
            agreed,
        })
    }

    /// Makes what `chat` needs, which the person changed to from the chat
    /// `left` and agreed to have go to `place`. The one they left is closed.
    /// When it cannot be done they are put back into it, with the reason.
    ///
    /// Returns the chat they are in, how it came to be, and that reason.
    ///
    /// # Errors
    ///
    /// When neither can be opened.
    pub(super) async fn change_to(
        &self,
        chat: OpenedChat,
        place: Option<NewPlace>,
        left: &Open,
        before: Before,
    ) -> Result<(Open, &'static str, Option<String>), CliError> {
        let source = || Source::Because("you changed to it".to_string());
        let origin = if chat.created { "created" } else { "resumed" };
        let name = chat.session.name.clone();
        let word = Word::Person(place);
        let first = match self.open(chat, source(), word, Some(before.clone())).await {
            Ok(open) => return Ok((open, origin, None)),
            Err(error) => error,
        };
        let release = ReleaseSession { name: name.clone() };
        let _ = self.store.ask(release).await;
        let left_name = &left.opened.session.name;
        let choice = SessionChoice::Named {
            name: left_name.clone(),
            create_if_missing: false,
        };
        let back = async {
            let back = chat_session::open(self.store, &choice, self.project, "").await?;
            let word = Word::Person(left.agreed.clone());
            self.open(back, source(), word, Some(before)).await
        };
        let why = format!("'{name}' was not opened: {first}");
        match back.await {
            Ok(open) => {
                let why = format!("You are still in '{left_name}'. {why}");
                Ok((open, "resumed", Some(why)))
            }
            Err(error) => Err(CliError::request(format!(
                "{why}\n'{left_name}', which you left for it, was not opened again: {error}"
            ))),
        }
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
        open.typed = ChatTyped::open(self.rt, id, &session, Some(&went_on_from), &open.rows).await;
        Ok(())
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

    /// The settings go on to another chat. A way of approving calls that was
    /// kept to the chat before it ends here.
    async fn on_to(
        &self,
        keeper: ActorHandle,
        session: &str,
        source: Source,
        settled: &Settled,
    ) -> Result<(Option<ActorHandle>, Option<Sheet>), CliError> {
        let approval = self.approval_again().await?;
        let on_to = OnTo {
            session: session.to_string(),
            source,
            remembered: settled.remembered.clone(),
            own: settled.own.clone(),
            provider: settled.provider.clone(),
            by_flag: self.provider_override.is_some(),
            approval,
        };
        let sheet = keeper.ask(on_to).await.map_err(|error| {
            CliError::configuration(format!("the settings could not be listed: {error}"))
        })?;
        Ok((Some(keeper), Some(sheet)))
    }

    /// Ends a mode of approving calls that was set for one chat, and says
    /// which holds now.
    async fn approval_again(&self) -> Result<ApprovalMode, CliError> {
        let key = vec!["cli".to_string(), "approval".to_string()];
        let config = self.rt.ai.config_keeper();
        // A chat must not go on with what was loosened for another one.
        let ended = config.ask(EndWithItsChat { key }).await;
        is_set_back(ended.map_err(|error| error.to_string()))?;
        Ok(match self.rt.approvals() {
            Some(desk) => desk.mode().await.unwrap_or(self.trust.approval),
            None => self.trust.approval,
        })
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
    /// The exit tool is there where the chat goes on: the interactive loop
    /// depends on the model being able to end the chat with it. One message
    /// has nothing to leave, and a small model ended such an answer with the
    /// call written out as text.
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
            .wait_for_room()
            .read_before_replacing();
        if self.goes_on {
            conv = conv.with_exit_tool();
        }
        // Always there, so that asking for a plan changes nothing at the
        // start of what the model is sent.
        conv = PresentPlan::install(conv)?;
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
            if let Err(error) = conv.set_provider(own).await {
                if let Some(tool) = settings_tool {
                    tool.stop().await;
                }
                return Err(error.into());
            }
        }
        Ok((conv, settings_tool))
    }

    /// The provider that a chat with these settings is on, when it is not
    /// the one every chat starts on.
    fn own_provider(&self, own: &ConversationSettings) -> Option<String> {
        let providers = self.rt.ai.providers();
        match own.opens_on(&Finds::new(&providers)) {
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

/// Whether the mode of approving calls that was one chat's own is over. The
/// next chat must not begin while it may still count.
fn is_set_back(ended: Result<SettingsOutcome, String>) -> Result<(), CliError> {
    let why = match ended {
        Ok(SettingsOutcome::Changed { .. }) => return Ok(()),
        Ok(SettingsOutcome::Refused { why }) | Err(why) => why,
        Ok(SettingsOutcome::Held { means, .. }) => means.join(" "),
    };
    Err(CliError::configuration(format!(
        "how calls are approved could not be set back: {why}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mode_that_cannot_be_set_back_is_an_error_with_the_reason() {
        let changed = SettingsOutcome::Changed {
            revision: 2,
            note: None,
        };
        assert!(is_set_back(Ok(changed)).is_ok());
        let refused = SettingsOutcome::Refused {
            why: "The change cannot end on its own.".to_string(),
        };
        let held = SettingsOutcome::Held {
            ticket: crate::types::SettingsTicket::new(),
            word: "auto".to_string(),
            means: vec!["Nobody is asked any more.".to_string()],
        };
        for (ended, reason) in [
            (Ok(refused), "cannot end on its own"),
            (Ok(held), "Nobody is asked any more"),
            (Err("the actor stopped".to_string()), "the actor stopped"),
        ] {
            let error = is_set_back(ended).expect_err("it is not set back");
            assert!(error.to_string().contains(reason), "{error}");
        }
    }
}
