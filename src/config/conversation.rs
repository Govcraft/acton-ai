//! What one conversation has chosen for itself, over the configuration.
//!
//! A person moves a chat to another model, or asks for more reasoning in
//! it, and means that chat and no other. [`ConversationSettings`] holds
//! those choices for one conversation: the provider, the reasoning effort
//! and the temperature. It is plain data. Whoever owns the open
//! conversation owns this too, and changes it as part of its own state.
//!
//! The choices are kept with the saved session, as the text
//! [`written`](ConversationSettings::written) gives, and are there again
//! when it is opened. The approval mode is never among them: a mode that
//! was loosened ends with its run.
//!
//! ```rust
//! use acton_ai::config::conversation::ConversationSettings;
//!
//! // As the session store gave it back.
//! let chosen = ConversationSettings::read(Some(r#"{"reasoning_effort":"high"}"#));
//! assert!(chosen.sampling().reasoning_effort.is_some());
//! // No provider of its own: the configuration's default answers.
//! assert_eq!(chosen.provider(), None);
//! ```

use std::fmt;

use serde::{Deserialize, Serialize};

use super::list::{number, NextValue, SettingEntry, SettingSource, SettingsList, Untaken};
use super::models::{model_name, provider_of};
use super::tool::ConversationOn;
use crate::agents::{AgentFile, AgentFrom, AskedAs, ChosenAgent, RanAs};
use crate::llm::{ReasoningEffort, SamplingParams};
use crate::messages::Message;
use crate::providers::{ProviderInfo, ProviderLocation};

/// One conversation's own settings.
///
/// Two things can give a value: a choice made in the conversation, which is
/// kept with its session, and what the front end
/// [asked for](Self::asked_for) when it opened the conversation, such as a
/// flag, which is not. What was asked for comes first, until the person
/// chooses again.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConversationSettings {
    kept: Kept,
    asked_provider: Option<String>,
    asked: SamplingParams,
}

/// The choices that are kept with the session, as they are stored. A field
/// that is `None` is one the conversation has no value of its own for.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Kept {
    /// Who the conversation runs as, whole: it stays who it is when the file
    /// changes or goes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    agent: Option<AgentFile>,
    /// Where it was taken from.
    #[serde(
        default,
        deserialize_with = "crate::agents::if_known",
        skip_serializing_if = "Option::is_none"
    )]
    agent_from: Option<AgentFrom>,
    /// The provider, by its name in the configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provider: Option<String>,
    /// Where that provider's requests went, when that was somewhere other
    /// than this machine or the person's own network.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provider_hosted_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    /// What the conversation was on before its agent brought a provider.
    /// `None` when the provider in force is no agent's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provider_before: Option<ProviderBefore>,
    /// The same of the effort, which an agent with a provider replaces too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    effort_before: Option<EffortBefore>,
    /// Whom the model answered as so far. No choice of the person's.
    #[serde(default, skip_serializing_if = "AskedAs::is_empty")]
    asked_as: AskedAs,
}

/// A provider that an agent's own took the place of.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct ProviderBefore {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hosted_at: Option<String>,
}

/// An effort that an agent's own took the place of.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct EffortBefore {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    level: Option<ReasoningEffort>,
}

impl Kept {
    /// Takes the agent away and puts back what it had replaced. What the
    /// person chose since stays.
    fn without_agent(&mut self) {
        self.agent = None;
        self.agent_from = None;
        if let Some(before) = self.provider_before.take() {
            self.provider = before.name;
            self.provider_hosted_at = before.hosted_at;
        }
        if let Some(before) = self.effort_before.take() {
            self.reasoning_effort = before.level;
        }
    }
}

/// A value for one of the settings a conversation can have for itself.
/// `None` goes back to the configuration's.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ConversationChoice {
    /// The provider that answers.
    Provider(Option<ChosenProvider>),
    /// How much the model reasons before it answers.
    Effort(Option<ReasoningEffort>),
    /// How varied the model's wording is.
    Temperature(Option<f64>),
    /// Who the conversation runs as. The agent's provider and effort become
    /// the conversation's own with it, and the person can choose another
    /// afterwards. An agent that names no provider says nothing about where
    /// the conversation goes, so it stays where it was before any agent. The
    /// same holds for the effort, but an effort chosen for one model is not
    /// used with an agent's other one.
    ///
    /// The conversation keeps the agent as it is given here. A change to its
    /// file reaches the conversation when it is chosen again. So give one
    /// that [may be used](crate::agents::AgentList::get).
    ///
    /// `None` runs it as nobody in particular, on what it was on before the
    /// agent.
    Agent(Option<Box<ChosenAgent>>),
}

impl ConversationChoice {
    /// This provider, as [`ActonAI::provider_info`] describes it.
    ///
    /// [`ActonAI::provider_info`]: crate::facade::ActonAI::provider_info
    #[must_use]
    pub fn provider(info: &ProviderInfo) -> Self {
        Self::Provider(Some(ChosenProvider {
            name: info.name.clone(),
            hosted_at: info.location.hosted_host().map(str::to_string),
        }))
    }

    /// The provider of this name, for an open
    /// [chat session](crate::session), which looks up where its requests go
    /// and refuses one that its runtime does not have.
    #[must_use]
    pub fn provider_named(name: impl Into<String>) -> Self {
        Self::Provider(Some(ChosenProvider::new(name, None)))
    }

    /// This agent. Given as it was [found](crate::agents::FoundAgent), the
    /// record of each answer says which file it is from.
    #[must_use]
    pub fn agent(agent: impl Into<ChosenAgent>) -> Self {
        Self::Agent(Some(Box::new(agent.into())))
    }
}

/// A provider a conversation is moved to.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChosenProvider {
    /// Its name in the configuration.
    pub name: String,
    /// The host its requests go to, when that is beyond this machine and
    /// the person's own network. It is kept with the session, so that a
    /// conversation that never left is not sent away unasked: see
    /// [`ConversationSettings::opens_on`].
    pub hosted_at: Option<String>,
}

impl ChosenProvider {
    pub(crate) fn new(name: impl Into<String>, hosted_at: Option<String>) -> Self {
        Self {
            name: name.into(),
            hosted_at,
        }
    }
}

/// Why a conversation did not take a choice. Nothing changed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotChosen {
    /// The setting takes something else.
    Takes {
        /// The setting, as a list names it.
        setting: &'static str,
        /// What it takes, as the end of "it takes".
        takes: String,
    },
    /// The setting is not changed here.
    Fixed {
        /// The setting, as a list names it.
        setting: &'static str,
        /// Why not, and what to do instead.
        why: String,
    },
    /// The configuration has no such setting, because the provider the
    /// conversation is on is not in it.
    NotListed,
    /// There is no provider of this name to move to.
    NoProvider {
        /// The name.
        name: String,
    },
    /// The configuration did not say in time what the setting takes.
    NoAnswer,
    /// It would send what was said somewhere else than now, and the choice
    /// does not say that the person agreed to that place. Name it, ask them,
    /// and choose again with
    /// [`agreed_to`](crate::session::choices::ChooseForConversation::agreed_to).
    SentElsewhere {
        /// Where the chat would go.
        to: ProviderLocation,
    },
    /// The chat has closed. What it keeps stays as it is.
    Closed,
}

impl fmt::Display for NotChosen {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Takes { setting, takes } => write!(f, "{setting} takes {takes}"),
            Self::Fixed { why, .. } => f.write_str(why),
            Self::NotListed => {
                f.write_str("the provider this conversation is on is not in the configuration")
            }
            Self::NoProvider { name } => write!(f, "there is no provider '{name}'"),
            Self::NoAnswer => f.write_str("the configuration did not answer"),
            Self::SentElsewhere { to } => {
                f.write_str("it sends the whole chat to ")?;
                f.write_str(to.host().unwrap_or("a place that is not known"))?;
                f.write_str(", and nobody has agreed to that")
            }
            Self::Closed => f.write_str("the chat has closed"),
        }
    }
}

impl std::error::Error for NotChosen {}

/// Which provider answers in a conversation that is opened again. See
/// [`ConversationSettings::opens_on`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpensOn {
    /// This one, which the conversation chose or the front end asked for.
    Chosen(String),
    /// Whichever answers in a conversation that chose none.
    #[default]
    Default,
    /// The conversation's own, once it is added: the provider is there and
    /// this further model of it is not, as when it was picked and never
    /// saved. Add it with [`ActonAI::add_model`]. When that is refused the
    /// model is gone: ask again, with
    /// [`Finds::with_every_model_listed`].
    ///
    /// [`ActonAI::add_model`]: crate::facade::ActonAI::add_model
    ToAdd {
        /// The provider that has the model.
        provider: String,
        /// The model, as the provider calls it.
        model: String,
    },
    /// Another one, because the conversation's own is gone. It is on this
    /// machine, or there is nothing yet to send. Tell the person.
    Instead {
        /// The provider that is gone.
        gone: String,
        /// The one that answers.
        by: String,
    },
    /// None yet. The conversation's own is gone, and what would answer
    /// instead is not on this machine, or the conversation runs as an agent
    /// that has a provider of its own. Nobody has picked that for this
    /// conversation, so send nothing until the person has. Their yes is kept
    /// with [`ConversationSettings::starting_on`], or in an open
    /// [chat session](crate::session) by choosing the provider and naming
    /// the place they
    /// [agreed to](crate::session::choices::ChooseForConversation::agreed_to).
    AskFirst {
        /// The provider that is gone.
        gone: String,
        /// The one that would answer. Empty when there is none.
        by: String,
        /// Where that one would send the conversation.
        at: ProviderLocation,
    },
}

/// What a conversation finds when it is opened, for
/// [`ConversationSettings::opens_on`].
///
/// ```rust,ignore
/// let providers = runtime.providers();
/// let finds = Finds::new(&providers).standing_in(&last_pick);
/// let opens_on = settings.opens_on(&finds);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Finds<'a> {
    providers: &'a [ProviderInfo],
    standing_in: Option<&'a str>,
    empty: bool,
    every_model_listed: bool,
}

impl<'a> Finds<'a> {
    /// The providers of a runtime, as
    /// [`ActonAI::providers`](crate::facade::ActonAI::providers) lists them.
    #[must_use]
    pub const fn new(providers: &'a [ProviderInfo]) -> Self {
        Self {
            providers,
            standing_in: None,
            empty: false,
            every_model_listed: false,
        }
    }

    /// The provider that answers in a conversation with none of its own, by
    /// its name. Without this it is the configuration's default.
    #[must_use]
    pub const fn standing_in(mut self, provider: &'a str) -> Self {
        self.standing_in = Some(provider);
        self
    }

    /// Nothing was said in the conversation yet. There is nothing to send
    /// anywhere, so nobody has to be asked.
    #[must_use]
    pub const fn in_an_empty_chat(mut self) -> Self {
        self.empty = true;
        self
    }

    /// Every model there is to go on with is among the providers, so one
    /// that is not is gone. For a front end that lists each model it uses,
    /// and after [adding](OpensOn::ToAdd) one was refused.
    #[must_use]
    pub const fn with_every_model_listed(mut self) -> Self {
        self.every_model_listed = true;
        self
    }

    /// The provider that answers when a conversation opens on `opens_on`, or
    /// would answer if the person agrees. `None` when there is none.
    ///
    /// A model that is still [to add](OpensOn::ToAdd) is described by the
    /// provider that has it.
    #[must_use]
    pub fn answering(&self, opens_on: &OpensOn) -> Option<ProviderInfo> {
        match opens_on {
            OpensOn::Chosen(name) => self.named(name).cloned(),
            OpensOn::ToAdd { provider, model } => {
                let mut info = self.named(provider)?.clone();
                info.name = model_name(provider, model);
                info.model.clone_from(model);
                info.is_default = false;
                Some(info)
            }
            _ => self.stand_in().cloned(),
        }
    }

    fn named(&self, name: &str) -> Option<&'a ProviderInfo> {
        self.providers.iter().find(|provider| provider.name == name)
    }

    fn stand_in(&self) -> Option<&'a ProviderInfo> {
        match self.standing_in {
            Some(name) => self.named(name),
            None => self.providers.iter().find(|provider| provider.is_default),
        }
    }

    /// The provider and its model that `gone` names, when the provider is
    /// there and can be asked for a further model.
    fn further_model(&self, gone: &str) -> Option<OpensOn> {
        if self.every_model_listed {
            return None;
        }
        // An entry's name can have a slash in it too, so the longest counts.
        let entries = self.providers.iter().map(|provider| &provider.service);
        let (provider, model) = entries
            .filter_map(|entry| {
                let model = gone.strip_prefix(entry.as_str())?.strip_prefix('/')?;
                Some((entry, model))
            })
            .filter(|(_, model)| !model.is_empty())
            .max_by_key(|(entry, _)| entry.len())?;
        Some(OpensOn::ToAdd {
            provider: provider.clone(),
            model: model.to_string(),
        })
    }
}

/// The provider that a conversation calls `name`. That can be an entry of
/// the configuration which a further model has become the own model of since
/// the conversation was moved to it.
pub(crate) fn provider_called<'a>(
    name: &str,
    providers: &'a [ProviderInfo],
) -> Option<&'a ProviderInfo> {
    let named = providers.iter().find(|provider| provider.name == name);
    named.or_else(|| {
        providers
            .iter()
            .find(|provider| is_the_entry_of(name, provider))
    })
}

/// Whether `provider` is an entry of the configuration and `name` is what
/// its own model would be called as a further one.
fn is_the_entry_of(name: &str, provider: &ProviderInfo) -> bool {
    provider.service == provider.name && model_name(&provider.name, &provider.model) == name
}

impl ConversationSettings {
    /// Reads what the store holds for a session.
    ///
    /// Text that is not a session's settings, or a value no request could
    /// carry, is left out: a session opens with what can be used, and says
    /// in the log what could not.
    #[must_use]
    pub fn read(text: Option<&str>) -> Self {
        let mut kept: Kept = match text.map(serde_json::from_str).transpose() {
            Ok(kept) => kept.unwrap_or_default(),
            Err(error) => {
                tracing::warn!("the session's remembered settings could not be read: {error}");
                Kept::default()
            }
        };
        if kept
            .temperature
            .is_some_and(|value| !super::list::TEMPERATURE.contains(&value))
        {
            tracing::warn!("the session's remembered temperature is out of range and is left out");
            kept.temperature = None;
        }
        Self {
            kept,
            ..Self::default()
        }
    }

    /// The text to store with the session, or `None` when there is nothing
    /// to keep.
    #[must_use]
    pub fn written(&self) -> Option<String> {
        if self.kept == Kept::default() {
            return None;
        }
        serde_json::to_string(&self.kept).ok()
    }

    /// Puts what the front end asked for over what the session kept, for
    /// as long as the conversation is open.
    #[must_use]
    pub fn asked_for(mut self, provider: Option<String>, sampling: SamplingParams) -> Self {
        self.asked_provider = provider;
        self.asked = sampling;
        self
    }

    /// Takes a choice the person made in this conversation, to be kept
    /// with its session. `list` is the configuration's list of settings,
    /// which says what each one takes.
    ///
    /// Answers whether [`written`](Self::written) is another text now, and
    /// so has to be stored.
    ///
    /// # Errors
    ///
    /// When the setting does not take the value. Nothing changed then.
    pub fn choose(
        &mut self,
        choice: ConversationChoice,
        list: &SettingsList,
    ) -> Result<bool, NotChosen> {
        self.check(&choice, list)?;
        Ok(self.keep(choice))
    }

    /// Takes a value that has become the configuration's: saved to the
    /// file, or the file's own again. The conversation sends it from now
    /// on and keeps no effort or temperature of its own, so that it follows
    /// the configuration when it is next opened.
    ///
    /// A conversation that keeps a provider keeps this one instead. One that
    /// is going stays with its model, whatever the default becomes later.
    ///
    /// Answers whether [`written`](Self::written) is another text now.
    pub fn follow(&mut self, choice: ConversationChoice) -> bool {
        let before = self.kept.clone();
        match choice {
            // The configuration names no agent.
            ConversationChoice::Agent(_) => return self.keep(choice),
            ConversationChoice::Provider(Some(_)) if self.kept.provider.is_some() => {
                return self.keep(choice);
            }
            ConversationChoice::Provider(provider) => {
                self.kept.provider = None;
                self.kept.provider_hosted_at = None;
                self.kept.provider_before = None;
                self.asked_provider = provider.map(|provider| provider.name);
            }
            ConversationChoice::Effort(level) => {
                self.kept.reasoning_effort = None;
                self.kept.effort_before = None;
                self.asked.reasoning_effort = level;
            }
            ConversationChoice::Temperature(value) => {
                self.kept.temperature = None;
                self.asked.temperature = value;
            }
        }
        self.kept != before
    }

    /// As [`choose`](Self::choose), for a value that was checked already.
    pub(crate) fn keep(&mut self, choice: ConversationChoice) -> bool {
        let before = self.kept.clone();
        match choice {
            ConversationChoice::Provider(provider) => {
                self.asked_provider = None;
                (self.kept.provider, self.kept.provider_hosted_at) = match provider {
                    Some(provider) => (Some(provider.name), provider.hosted_at),
                    None => (None, None),
                };
                self.kept.provider_before = None;
                // It was chosen for the model from before.
                if let Some(before) = &mut self.kept.effort_before {
                    before.level = None;
                }
            }
            ConversationChoice::Effort(level) => {
                self.asked.reasoning_effort = None;
                self.kept.reasoning_effort = level;
                self.kept.effort_before = None;
            }
            ConversationChoice::Temperature(value) => {
                self.asked.temperature = None;
                self.kept.temperature = value;
            }
            ConversationChoice::Agent(Some(chosen)) => {
                let ChosenAgent { agent, from } = *chosen;
                self.kept.without_agent();
                self.kept.agent_from = from;
                if let Some(name) = &agent.provider {
                    let asked = self.asked_provider.take();
                    let kept = self.kept.provider.replace(name.clone());
                    self.kept.provider_before = Some(ProviderBefore {
                        hosted_at: self.kept.provider_hosted_at.take(),
                        name: kept.or(asked),
                    });
                }
                if agent.provider.is_some() || agent.effort.is_some() {
                    let asked = self.asked.reasoning_effort.take();
                    let level = self.kept.reasoning_effort.or(asked);
                    self.kept.effort_before = Some(EffortBefore { level });
                    self.kept.reasoning_effort = agent.effort;
                }
                self.kept.agent = Some(AgentFile {
                    // They mean nothing here, and are not kept.
                    unknown: Vec::new(),
                    ..agent
                });
            }
            ConversationChoice::Agent(None) => self.kept.without_agent(),
        }
        if self.kept.agent != before.agent {
            let Kept {
                agent, asked_as, ..
            } = &mut self.kept;
            asked_as.changes(before.agent.as_ref(), agent.as_ref());
        }
        self.kept != before
    }

    /// The same conversation running as `agent`, with `providers` those of
    /// its runtime: for one that is not open yet. An open
    /// [chat session](crate::session) takes a
    /// [`ConversationChoice::Agent`].
    ///
    /// It does not count as the person's word on where the conversation goes
    /// from here: they may know the agent and not its provider. A chat that
    /// was saved is put to them with
    /// [`OpenedChat::new_place`](crate::session::open::OpenedChat::new_place),
    /// as one whose configuration changed is.
    ///
    /// # Errors
    ///
    /// When the agent names a provider that is not there, or an effort that
    /// its model does not take. Nothing stands in for either. What a further
    /// model takes is known once it is
    /// [added](crate::facade::ActonAI::add_model), so that is not checked
    /// here.
    pub fn running_as(
        self,
        agent: impl Into<ChosenAgent>,
        providers: &[ProviderInfo],
    ) -> Result<Self, NotChosen> {
        let chosen = agent.into();
        let mut own = self.moved_to(&chosen, providers)?;
        if chosen.agent.provider.is_some() {
            own.kept.provider_hosted_at = None;
        }
        Ok(own)
    }

    /// The same, for a conversation whose person knows where the agent's
    /// provider sends it.
    pub(crate) fn moved_to(
        mut self,
        chosen: &ChosenAgent,
        providers: &[ProviderInfo],
    ) -> Result<Self, NotChosen> {
        let agent = &chosen.agent;
        self.keep(ConversationChoice::agent(chosen.clone()));
        if let Some(name) = &agent.provider {
            let there = provider_called(name, providers);
            if let (Some(there), Some(effort)) = (there, agent.effort) {
                there.check_effort(effort).map_err(unfit)?;
            }
            // A further model is asked for when the conversation is open.
            let finds = Finds::new(providers);
            let there = there.cloned();
            let there = there.or_else(|| finds.answering(&finds.further_model(name)?));
            let there = there.ok_or_else(|| NotChosen::NoProvider { name: name.clone() })?;
            self.kept.provider_hosted_at = there.location.hosted_host().map(str::to_string);
        } else if let Some(effort) = agent.effort {
            let on = match self.provider() {
                Some(name) => provider_called(name, providers),
                None => providers.iter().find(|provider| provider.is_default),
            };
            on.map_or(Ok(()), |on| on.check_effort(effort))
                .map_err(unfit)?;
        }
        Ok(self)
    }

    /// Who the conversation runs as.
    #[must_use]
    pub const fn agent(&self) -> Option<&AgentFile> {
        self.kept.agent.as_ref()
    }

    /// The same as a record names it.
    #[must_use]
    pub fn runs_as(&self) -> Option<RanAs> {
        let agent = self.agent()?;
        Some(RanAs::new(agent, self.kept.agent_from.clone()))
    }

    /// The model is about to be asked the question with this number among all
    /// the conversation ever held, with `history` before it. Gives what it is
    /// to be told when somebody else answers by now than before.
    pub(crate) fn asks(&mut self, question: usize, history: &[Message]) -> Option<String> {
        let Kept {
            agent, asked_as, ..
        } = &mut self.kept;
        asked_as.asks(agent.as_ref(), question, history)
    }

    /// Whether the conversation is on the provider that its agent names.
    fn is_on_its_agents(&self) -> bool {
        let agents = self.agent().and_then(|agent| agent.provider.as_ref());
        agents.is_some() && agents == self.kept.provider.as_ref()
    }

    fn check(&self, choice: &ConversationChoice, list: &SettingsList) -> Result<(), NotChosen> {
        let of_provider = |field: &str| {
            let on = self.on(list);
            on.map(|on| {
                list.of_provider(&on, field).map_or_else(
                    || {
                        ["providers", on.as_str(), field]
                            .map(str::to_string)
                            .to_vec()
                    },
                    |entry| entry.key.clone(),
                )
            })
        };
        let (key, value) = match choice {
            // Going back to the configuration is always possible.
            ConversationChoice::Provider(None)
            | ConversationChoice::Effort(None)
            | ConversationChoice::Temperature(None) => return Ok(()),
            ConversationChoice::Provider(Some(provider)) => (
                Some(vec![DEFAULT_PROVIDER.to_string()]),
                toml::Value::from(provider.name.as_str()),
            ),
            ConversationChoice::Effort(Some(level)) => (
                of_provider("reasoning_effort"),
                toml::Value::from(level.to_string()),
            ),
            ConversationChoice::Temperature(Some(value)) => {
                (of_provider("temperature"), toml::Value::from(*value))
            }
            // Which of them are there, only the runtime knows.
            ConversationChoice::Agent(_) => return Ok(()),
        };
        let entry = key
            .and_then(|key| list.entries.iter().find(|entry| entry.key == key))
            .ok_or_else(|| match choice {
                ConversationChoice::Provider(Some(provider)) => NotChosen::NoProvider {
                    name: provider.name.clone(),
                },
                _ => NotChosen::NotListed,
            })?;
        entry.kind.takes(&value).map_err(|untaken| match untaken {
            Untaken::Takes(takes) => NotChosen::Takes {
                setting: entry.name,
                takes,
            },
            Untaken::Fixed(why) => NotChosen::Fixed {
                setting: entry.name,
                why,
            },
        })
    }

    /// The provider the conversation is on, when it is not simply the
    /// configuration's default.
    #[must_use]
    pub fn provider(&self) -> Option<&str> {
        self.asked_provider
            .as_deref()
            .or(self.kept.provider.as_deref())
    }

    /// The provider that is kept with the conversation.
    pub(crate) fn provider_kept(&self) -> Option<&str> {
        self.kept.provider.as_deref()
    }

    /// What the conversation's next message is sent with. A value that is
    /// not set here is the provider's own, from the configuration.
    #[must_use]
    pub fn sampling(&self) -> SamplingParams {
        let mut sampling = self.asked.clone();
        sampling.reasoning_effort = sampling.reasoning_effort.or(self.kept.reasoning_effort);
        sampling.temperature = sampling.temperature.or(self.kept.temperature);
        sampling
    }

    /// The conversation as a [settings tool](super::tool) is told of it.
    /// `default` is the name of the runtime's default provider.
    #[must_use]
    pub fn as_told(&self, default: &str) -> ConversationOn {
        self.as_told_on(self.provider().unwrap_or(default))
    }

    /// The same, for a front end that knows which provider answers.
    pub(crate) fn as_told_on(&self, provider: &str) -> ConversationOn {
        let sampling = self.sampling();
        let effort = sampling.reasoning_effort.map(|level| level.to_string());
        ConversationOn::provider(provider)
            .effort(effort.as_deref())
            .temperature(sampling.temperature)
    }

    /// The provider that answers when this conversation is opened, given
    /// what it finds there.
    ///
    /// A conversation whose own provider is gone goes on by itself with one
    /// on this machine. Before any other gets it the person is asked, and it
    /// makes no difference where the conversation was before: they picked
    /// another model for it. A machine on their own network counts as
    /// elsewhere, and so does a place that nobody can name. An agent's own
    /// provider was picked for what the agent does, so nothing answers in its
    /// place unasked, wherever it is.
    ///
    /// Whether a provider that *is* there sends the conversation to somebody
    /// new is another question, which
    /// [`OpenedChat::new_place`](crate::session::open::OpenedChat::new_place)
    /// answers.
    #[must_use]
    pub fn opens_on(&self, finds: &Finds<'_>) -> OpensOn {
        if let Some(asked) = &self.asked_provider {
            return OpensOn::Chosen(asked.clone());
        }
        let Some(own) = &self.kept.provider else {
            return OpensOn::Default;
        };
        if let Some(there) = provider_called(own, finds.providers) {
            return OpensOn::Chosen(there.name.clone());
        }
        if let Some(to_add) = finds.further_model(own) {
            return to_add;
        }
        let gone = own.clone();
        let (by, at) = finds.stand_in().map_or_else(
            || (String::new(), ProviderLocation::Unknown),
            |stand_in| (stand_in.name.clone(), stand_in.location.clone()),
        );
        let by_itself = finds.empty || at == ProviderLocation::ThisMachine;
        if by_itself && !self.is_on_its_agents() {
            OpensOn::Instead { gone, by }
        } else {
            OpensOn::AskFirst { gone, by, at }
        }
    }

    /// The same settings with `provider` as the conversation's own, to be
    /// kept with it: for a conversation that is not open yet and starts on
    /// this provider, and for one whose person agreed to what
    /// [stands in](OpensOn::AskFirst).
    ///
    /// `effort` is what it starts with. An effort that the conversation has
    /// already stays.
    #[must_use]
    pub fn starting_on(mut self, provider: &ProviderInfo, effort: Option<ReasoningEffort>) -> Self {
        self.keep(ConversationChoice::provider(provider));
        self.kept.reasoning_effort = self.kept.reasoning_effort.or(effort);
        self
    }

    /// Whether the person has said that this conversation goes to
    /// `provider`: the front end was told to use it when it was opened, or
    /// they moved the conversation there and it is still at the same
    /// service.
    ///
    /// The settings do not say on which machine of the person's own
    /// network, or on this one, a provider was when the conversation was
    /// moved. So for one on the network the answer is no, and where the
    /// last question went has to tell.
    #[must_use]
    pub fn agreed_to(&self, provider: &ProviderInfo) -> bool {
        if let Some(asked) = &self.asked_provider {
            return *asked == provider.name;
        }
        let own = self.kept.provider.as_deref();
        if !own.is_some_and(|own| provider.name == own || is_the_entry_of(own, provider)) {
            return false;
        }
        match &provider.location {
            ProviderLocation::ThisMachine => true,
            ProviderLocation::Hosted { host } => {
                self.kept.provider_hosted_at.as_ref() == Some(host)
            }
            ProviderLocation::PrivateNetwork { .. } | ProviderLocation::Unknown => false,
        }
    }

    /// The configuration's list as it stands for this conversation: its
    /// provider is the one in force, and its own values come before the
    /// configuration's, with [`SettingSource::Conversation`] for one it
    /// chose and [`SettingSource::Host`] for one the front end asked for.
    /// Where the two differ, `next` says what another conversation gets.
    #[must_use]
    pub fn over(&self, list: &SettingsList) -> SettingsList {
        let mut list = list.clone();
        let Some(on) = self.on(&list) else {
            return list;
        };
        let own = self.own_on(&list);
        let sampling = self.sampling();
        let effort = sampling.reasoning_effort.map(|level| level.to_string());
        for entry in &mut list.entries {
            if let Some(provider) = &mut entry.provider {
                provider.in_force = provider.name == on;
            }
            let field = match provider_of(&entry.key) {
                Some((name, [field])) if name == on => Some(field.as_str()),
                _ => entry
                    .key
                    .first()
                    .map(String::as_str)
                    .filter(|_| entry.key.len() == 1),
            };
            let own = match field {
                Some(DEFAULT_PROVIDER) => own.as_ref().map(|name| {
                    (
                        name.as_str().into(),
                        name.clone(),
                        self.asked_provider.is_some(),
                    )
                }),
                Some("reasoning_effort") => effort.as_ref().map(|level| {
                    let asked = self.asked.reasoning_effort.is_some();
                    (level.as_str().into(), level.clone(), asked)
                }),
                Some("temperature") => sampling.temperature.map(|value| {
                    let asked = self.asked.temperature.is_some();
                    (value.into(), number(value), asked)
                }),
                _ => None,
            };
            if let Some((value, shown, asked)) = own {
                // A value the conversation only follows is the
                // configuration's.
                if asked && entry.value.as_ref() == Some(&value) {
                    continue;
                }
                let source = if asked {
                    SettingSource::Host
                } else {
                    SettingSource::Conversation
                };
                lay_over(entry, value, shown, source);
            }
        }
        list
    }

    /// The provider the conversation is on, by a list of the
    /// configuration's settings. One the list no longer has is passed over.
    fn on(&self, list: &SettingsList) -> Option<String> {
        let default = || list.get(DEFAULT_PROVIDER)?.value.as_ref()?.as_str();
        self.own_on(list).or_else(|| default().map(str::to_string))
    }

    /// The conversation's own provider, as the list calls it.
    fn own_on(&self, list: &SettingsList) -> Option<String> {
        let name = self.provider()?;
        if list.get(DEFAULT_PROVIDER)?.kind.takes(&name.into()).is_ok() {
            return Some(name.to_string());
        }
        // A further model that has become its entry's own since.
        list.entries.iter().find_map(|entry| {
            let (of, [field]) = provider_of(&entry.key)? else {
                return None;
            };
            let model = entry.value.as_ref()?.as_str()?;
            (field == "model" && model_name(&of, model) == name).then(|| of.to_string())
        })
    }

    /// The provider that is kept with the session.
    pub(crate) fn kept_provider(&self) -> Option<&str> {
        self.kept.provider.as_deref()
    }

    /// The reasoning effort that is kept with the session.
    pub(crate) fn kept_effort(&self) -> Option<ReasoningEffort> {
        self.kept.reasoning_effort
    }

    /// The temperature that is kept with the session.
    pub(crate) fn kept_temperature(&self) -> Option<f64> {
        self.kept.temperature
    }
}

/// The key that names the provider, which has no table above it.
const DEFAULT_PROVIDER: &str = "default_provider";

/// An effort that a model does not take.
pub(crate) const fn unfit(why: String) -> NotChosen {
    NotChosen::Fixed {
        setting: "reasoning effort",
        why,
    }
}

fn lay_over(entry: &mut SettingEntry, value: toml::Value, shown: String, source: SettingSource) {
    if entry.next.is_none() && entry.value.as_ref() != Some(&value) {
        entry.next = Some(NextValue {
            value: entry.value.clone(),
            shown: entry.shown.clone(),
            source: entry.source.clone(),
        });
    }
    entry.value = Some(value);
    entry.shown = shown;
    entry.source = source;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::list::{listed, Facts, LimitsLive};
    use std::collections::BTreeSet;

    const FILE: &str = "default_provider = \"local\"\n\
        [providers.local]\ntype = \"openai-compatible\"\nmodel = \"small\"\n\
        base_url = \"http://127.0.0.1:9/v1\"\ntemperature = 0.7\n\
        [providers.claude]\ntype = \"anthropic\"\nmodel = \"claude-haiku-4-5\"\n";

    fn list() -> SettingsList {
        let config = crate::config::from_str(FILE).expect("a configuration");
        let held: toml::Table = toml::from_str(FILE).expect("TOML");
        SettingsList {
            revision: 0,
            file: None,
            file_exists: true,
            only_read: None,
            entries: listed(&Facts {
                config: &config,
                held: &held,
                file: Some(&held),
                this_run: &BTreeSet::new(),
                by_program: &BTreeSet::new(),
                caps_live: false,
                capped_by_program: &BTreeSet::new(),
                priced_by_program: &BTreeSet::new(),
                on_sign_in: false,
                limits_live: LimitsLive::default(),
                refuses_by_default: false,
                is_set: &|_| false,
            }),
        }
    }

    fn provider(name: &str, is_default: bool, location: ProviderLocation) -> ProviderInfo {
        ProviderInfo {
            name: name.to_string(),
            model: "m".to_string(),
            service: name.to_string(),
            is_default,
            location,
            context_window: None,
            reasoning_efforts: Vec::new(),
            thinking: None,
            uses_chatgpt_plan: false,
        }
    }

    fn hosted() -> ProviderLocation {
        ProviderLocation::Hosted {
            host: "api.example.com".to_string(),
        }
    }

    #[test]
    fn nothing_chosen_writes_nothing_and_reads_back_empty() {
        assert_eq!(ConversationSettings::default().written(), None);
        assert_eq!(
            ConversationSettings::read(None),
            ConversationSettings::default()
        );
    }

    /// Sessions that were saved before keep their choices, so the text
    /// stays what it was.
    #[test]
    fn what_is_written_reads_back_the_same() {
        let mut chosen = ConversationSettings::default();
        chosen.keep(ConversationChoice::Effort(Some(ReasoningEffort::High)));
        chosen.keep(ConversationChoice::Temperature(Some(0.2)));
        let text = chosen.written().expect("something to store");
        assert_eq!(text, r#"{"reasoning_effort":"high","temperature":0.2}"#);
        assert_eq!(ConversationSettings::read(Some(&text)), chosen);

        chosen.keep(ConversationChoice::Effort(None));
        chosen.keep(ConversationChoice::Temperature(None));
        chosen.keep(ConversationChoice::provider(&provider(
            "large",
            false,
            hosted(),
        )));
        assert_eq!(
            chosen.written().as_deref(),
            Some(r#"{"provider":"large","provider_hosted_at":"api.example.com"}"#)
        );
    }

    #[test]
    fn text_that_cannot_be_used_is_left_out() {
        let read = |text| ConversationSettings::read(Some(text));
        assert_eq!(read("not json"), ConversationSettings::default());
        let partly = read(r#"{"temperature":9.0,"reasoning_effort":"low"}"#);
        assert_eq!(
            partly.written().as_deref(),
            Some(r#"{"reasoning_effort":"low"}"#)
        );
        // A setting a later version keeps is no reason to lose these.
        assert_eq!(
            read(r#"{"temperature":0.5,"model":"gemma"}"#).kept_temperature(),
            Some(0.5)
        );
    }

    #[test]
    fn a_saved_value_is_sent_and_no_longer_the_conversations_own() {
        let mut chosen = ConversationSettings::default();
        assert!(chosen.keep(ConversationChoice::Temperature(Some(0.2))));
        assert!(chosen.follow(ConversationChoice::Temperature(Some(0.4))));
        assert_eq!(chosen.written(), None);
        assert_eq!(chosen.sampling().temperature, Some(0.4));
        // Nothing was kept, so nothing has to be stored.
        assert!(!chosen.follow(ConversationChoice::Temperature(None)));
        assert_eq!(chosen.sampling().temperature, None);
    }

    #[test]
    fn what_was_asked_for_comes_first_until_the_person_chooses_again() {
        let kept = r#"{"provider":"local","reasoning_effort":"high","temperature":0.2}"#;
        let asked = SamplingParams {
            temperature: Some(1.0),
            top_k: Some(4),
            ..SamplingParams::default()
        };
        let mut chosen =
            ConversationSettings::read(Some(kept)).asked_for(Some("claude".to_string()), asked);
        assert_eq!(chosen.provider(), Some("claude"));
        assert_eq!(chosen.sampling().temperature, Some(1.0));
        assert_eq!(
            chosen.sampling().reasoning_effort,
            Some(ReasoningEffort::High)
        );
        assert_eq!(chosen.written().as_deref(), Some(kept));

        chosen.keep(ConversationChoice::Temperature(Some(0.3)));
        assert_eq!(chosen.sampling().temperature, Some(0.3));
        assert_eq!(chosen.sampling().top_k, Some(4), "the rest stays");
    }

    #[test]
    fn a_choice_is_held_to_what_the_setting_takes() {
        let list = list();
        let mut chosen = ConversationSettings::default();
        let warm = ConversationChoice::Temperature(Some(3.0));
        let refused = chosen.choose(warm, &list).expect_err("too warm");
        assert_eq!(
            refused.to_string(),
            "temperature takes a number from 0 to 2"
        );
        let gone = ConversationChoice::provider(&provider("gone", false, hosted()));
        assert!(matches!(
            chosen.choose(gone, &list),
            Err(NotChosen::Takes { .. })
        ));
        assert_eq!(chosen, ConversationSettings::default());

        let claude = ConversationChoice::provider(&provider("claude", false, hosted()));
        assert_eq!(chosen.choose(claude, &list), Ok(true));
        // The model takes no effort, so there is none to set on the
        // provider the conversation is on now.
        let effort = ConversationChoice::Effort(Some(ReasoningEffort::Low));
        assert!(matches!(
            chosen.choose(effort, &list),
            Err(NotChosen::Fixed { .. })
        ));
        let back = ConversationChoice::Provider(None);
        assert_eq!(chosen.choose(back, &list), Ok(true));
        let effort = ConversationChoice::Effort(Some(ReasoningEffort::Low));
        assert_eq!(chosen.choose(effort, &list), Ok(true));
        assert_eq!(chosen.as_told("local").effort.as_deref(), Some("low"));
    }

    #[test]
    fn the_list_of_a_conversation_has_its_own_values_over_the_configurations() {
        let list = list();
        let mut chosen = ConversationSettings::default();
        assert_eq!(chosen.over(&list).entries, list.entries);

        chosen.keep(ConversationChoice::Temperature(Some(0.2)));
        let over = chosen.over(&list);
        let entry = over.get("providers.local.temperature").expect("listed");
        assert_eq!(entry.shown, "0.2");
        assert_eq!(entry.source, SettingSource::Conversation);
        let next = entry.next.as_ref().expect("another conversation differs");
        assert_eq!(next.shown, "0.7");
        assert_eq!(next.source, SettingSource::File);

        chosen.keep(ConversationChoice::provider(&provider(
            "claude",
            false,
            hosted(),
        )));
        let over = chosen.over(&list);
        assert_eq!(
            over.get("default_provider").expect("listed").shown,
            "claude"
        );
        let of = |key: &str| over.get(key).expect("listed").clone();
        assert!(of("providers.claude.model").provider.expect("one").in_force);
        assert!(!of("providers.local.model").provider.expect("one").in_force);
        // The value goes to whichever provider answers.
        assert_eq!(of("providers.claude.temperature").shown, "0.2");
        assert_eq!(of("providers.local.temperature").shown, "0.7");
    }

    #[test]
    fn a_move_counts_as_a_yes_for_as_long_as_the_provider_stays_where_it_was() {
        let moved = |to: &ProviderInfo| {
            let mut settings = ConversationSettings::default();
            settings.keep(ConversationChoice::provider(to));
            settings
        };
        let far = provider("far", false, hosted());
        let near = provider("near", false, ProviderLocation::ThisMachine);
        let host = "10.0.0.7".to_string();
        let network = provider("near", false, ProviderLocation::PrivateNetwork { host });

        assert!(moved(&far).agreed_to(&far));
        assert!(!moved(&far).agreed_to(&near));
        assert!(!ConversationSettings::default().agreed_to(&far));
        // It can have been on this machine when the person moved there.
        assert!(!moved(&near).agreed_to(&network));
        assert!(!moved(&network).agreed_to(&network));
        // Named for this run, it is where the person wants it.
        let named = |name: &str| {
            let sampling = SamplingParams::default();
            ConversationSettings::default().asked_for(Some(name.to_string()), sampling)
        };
        assert!(named("near").agreed_to(&network));
    }

    /// Wherever the conversation was before.
    #[test]
    fn what_stands_in_for_a_provider_that_is_gone_is_asked_about_unless_it_is_here() {
        let network = ProviderLocation::PrivateNetwork {
            host: "archie".to_string(),
        };
        let places = [
            (ProviderLocation::ThisMachine, false),
            (network, true),
            (hosted(), true),
            (ProviderLocation::Unknown, true),
        ];
        let before = [
            r#"{"provider":"gone"}"#,
            r#"{"provider":"gone","provider_hosted_at":"api.example.com"}"#,
        ];
        let gone = || "gone".to_string();
        let by = || "other".to_string();
        for (at, asks) in places {
            let providers = [
                provider("default", true, ProviderLocation::ThisMachine),
                provider("other", false, at.clone()),
            ];
            let finds = Finds::new(&providers).standing_in("other");
            for before in before {
                let settings = ConversationSettings::read(Some(before));
                let instead = OpensOn::Instead {
                    gone: gone(),
                    by: by(),
                };
                let expected = if asks {
                    OpensOn::AskFirst {
                        gone: gone(),
                        by: by(),
                        at: at.clone(),
                    }
                } else {
                    instead.clone()
                };
                assert_eq!(settings.opens_on(&finds), expected, "{at:?}");
                // Nothing was said, so nothing would go there.
                let empty = settings.opens_on(&finds.in_an_empty_chat());
                assert_eq!(empty, instead, "{at:?}");
                let answers = finds.answering(&expected).expect("it is there");
                assert_eq!(answers.name, "other");
            }
        }
    }

    #[test]
    fn a_provider_that_is_there_needs_no_stand_in() {
        let providers = [
            provider("local", true, ProviderLocation::ThisMachine),
            provider("own", false, hosted()),
        ];
        let finds = Finds::new(&providers);
        let own = ConversationSettings::read(Some(r#"{"provider":"own"}"#));
        assert_eq!(own.opens_on(&finds), OpensOn::Chosen("own".to_string()));
        let none = ConversationSettings::default().opens_on(&finds);
        assert_eq!(none, OpensOn::Default);
        let answers = finds.answering(&none).expect("the default is there");
        assert_eq!(answers.name, "local");

        // The front end named one, whatever is there.
        let gone = ConversationSettings::read(Some(r#"{"provider":"gone"}"#));
        let named = gone
            .clone()
            .asked_for(Some("local".to_string()), SamplingParams::default());
        assert_eq!(named.opens_on(&finds), OpensOn::Chosen("local".to_string()));

        // With nothing at all to go on with, nobody can say that it stays.
        let nothing = Finds::new(&[]);
        let opens_on = gone.opens_on(&nothing);
        assert!(matches!(&opens_on, OpensOn::AskFirst { by, .. } if by.is_empty()));
        assert_eq!(nothing.answering(&opens_on), None);
    }

    #[test]
    fn a_model_of_a_provider_that_is_there_is_to_be_added() {
        let mut further = provider("claude/sonnet", false, hosted());
        further.service = "claude".to_string();
        let providers = [
            provider("local", true, ProviderLocation::ThisMachine),
            provider("claude", false, hosted()),
            provider("claude/eu", false, hosted()),
            further,
        ];
        let finds = Finds::new(&providers);
        let on = |name: &str| {
            let kept = format!(r#"{{"provider":"{name}"}}"#);
            ConversationSettings::read(Some(&kept))
        };
        let to_add = |provider: &str, model: &str| OpensOn::ToAdd {
            provider: provider.to_string(),
            model: model.to_string(),
        };
        let opus = on("claude/opus").opens_on(&finds);
        assert_eq!(opus, to_add("claude", "opus"));
        let answers = finds.answering(&opus).expect("its provider is there");
        assert_eq!(
            (answers.name.as_str(), answers.model.as_str()),
            ("claude/opus", "opus")
        );
        assert_eq!(answers.location, hosted());
        // A model can have a slash in its name, and an entry too.
        assert_eq!(
            on("claude/org/m").opens_on(&finds),
            to_add("claude", "org/m")
        );
        assert_eq!(
            on("claude/eu/opus").opens_on(&finds),
            to_add("claude/eu", "opus")
        );

        let every = finds.with_every_model_listed();
        for gone in ["claude/opus", "claudette/opus", "claude/"] {
            let instead = OpensOn::Instead {
                gone: gone.to_string(),
                by: "local".to_string(),
            };
            assert_eq!(on(gone).opens_on(&every), instead);
        }
        assert!(matches!(
            on("claudette/opus").opens_on(&finds),
            OpensOn::Instead { .. }
        ));
    }

    fn agent(provider: Option<&str>, effort: Option<ReasoningEffort>) -> AgentFile {
        let mut agent = AgentFile::new("reviewer", "Looks for faults.");
        agent.provider = provider.map(str::to_string);
        agent.effort = effort;
        agent
    }

    #[test]
    fn what_came_with_an_agent_goes_with_it_and_what_the_person_chose_stays() {
        let here = provider("local", true, ProviderLocation::ThisMachine);
        let away = provider("away", false, hosted());
        let providers = [here, away];
        let start = ConversationSettings::default();
        let agents = agent(Some("away"), None);
        let own = start.running_as(&agents, &providers).expect("it is there");
        assert_eq!(own.agent(), Some(&agents));
        assert_eq!(own.provider(), Some("away"));
        assert!(!own.agreed_to(&providers[1]), "nobody named the place");
        let chosen = ConversationSettings::default().moved_to(&agents.into(), &providers);
        assert!(chosen.expect("it is there").agreed_to(&providers[1]));
        assert_eq!(ConversationSettings::read(own.written().as_deref()), own);

        // A later version may keep agents in places this one doesn't know.
        let later = serde_json::json!({
            "agent": { "name": "reviewer", "description": "Looks." },
            "agent_from": { "source": "team", "path": "/srv/reviewer.md" },
            "provider": "away",
        });
        let read = ConversationSettings::read(Some(&later.to_string()));
        assert_eq!(read.provider(), Some("away"));
        let ran_as = read.runs_as().expect("it still runs as the agent");
        assert_eq!((&*ran_as.name, ran_as.from), ("reviewer", None));

        let mut back = own.clone();
        assert!(back.keep(ConversationChoice::Agent(None)));
        assert_eq!(back, ConversationSettings::default());

        let mut moved = own;
        moved.keep(ConversationChoice::provider(&providers[0]));
        moved.keep(ConversationChoice::Agent(None));
        assert_eq!(moved.provider(), Some("local"));
    }

    /// Somebody who talks to a model of their own must not be sent to the
    /// default by an agent that says nothing about a provider.
    #[test]
    fn an_agent_that_names_no_provider_leaves_the_conversation_where_it_was() {
        let here = provider("local", false, ProviderLocation::ThisMachine);
        let away = provider("away", true, hosted());
        let providers = [here, away];
        let mut start = ConversationSettings::default();
        start.keep(ConversationChoice::provider(&providers[0]));
        start.keep(ConversationChoice::Effort(Some(ReasoningEffort::Low)));
        let run = |own: &ConversationSettings, agent: &AgentFile| {
            let own = own.clone().running_as(agent, &providers);
            own.expect("nothing is missing")
        };
        let on = |own: &ConversationSettings| {
            let effort = own.sampling().reasoning_effort;
            (own.provider().map(str::to_string), effort)
        };
        let local = Some("local".to_string());
        let low = Some(ReasoningEffort::Low);

        let plain = run(&start, &agent(None, None));
        assert_eq!(on(&plain), (local.clone(), low));
        // Also after another agent had moved it, and after it was saved.
        let moved = run(&start, &agent(Some("away"), None));
        assert_eq!(on(&moved), (Some("away".to_string()), None));
        let moved = ConversationSettings::read(moved.written().as_deref());
        assert_eq!(on(&run(&moved, &agent(None, None))), (local.clone(), low));
        let mut back = moved.clone();
        back.keep(ConversationChoice::Agent(None));
        assert_eq!(back, start);
        // An effort that was chosen for one model does not go to another.
        let mut by_hand = moved;
        by_hand.keep(ConversationChoice::provider(&providers[1]));
        by_hand.keep(ConversationChoice::Agent(None));
        assert_eq!(on(&by_hand), (Some("away".to_string()), None));

        // What a flag asked for counts as well.
        let asked = ConversationSettings::default();
        let asked = asked.asked_for(local.clone(), SamplingParams::default());
        assert_eq!(run(&asked, &agent(None, None)).provider(), Some("local"));
        let moved = run(&asked, &agent(Some("away"), None));
        assert_eq!(run(&moved, &agent(None, None)).provider(), Some("local"));
    }

    #[test]
    fn an_agent_is_never_begun_on_another_provider_than_its_own() {
        let providers = [provider("local", true, ProviderLocation::ThisMachine)];
        let begins = |name: &str| {
            let agent = agent(Some(name), None);
            ConversationSettings::default().running_as(&agent, &providers)
        };
        let name = "gone".to_string();
        assert_eq!(begins("gone"), Err(NotChosen::NoProvider { name }));
        let own = begins("local/other").expect("a further model can be added");
        let to_add = own.opens_on(&Finds::new(&providers));
        assert!(matches!(to_add, OpensOn::ToAdd { .. }), "{to_add:?}");

        // It can't be had after all: the person is asked, also in a chat in
        // which nothing was said and about one on this machine.
        let finds = Finds::new(&providers);
        let finds = finds.with_every_model_listed().in_an_empty_chat();
        assert!(matches!(own.opens_on(&finds), OpensOn::AskFirst { .. }));
    }

    /// `claude-haiku-4-5` was a further model, and is what `claude` answers with
    /// by now.
    #[test]
    fn a_further_model_that_became_its_providers_own_is_there() {
        let mut claude = provider("claude", false, hosted());
        claude.model = "claude-haiku-4-5".to_string();
        let other = provider("claude/m", false, hosted());
        let local = provider("local", true, ProviderLocation::ThisMachine);
        let providers = [local, other.clone(), claude.clone()];
        let kept = r#"{"provider":"claude/claude-haiku-4-5",
            "provider_hosted_at":"api.example.com","temperature":0.2}"#;
        let own = ConversationSettings::read(Some(kept));
        for finds in [
            Finds::new(&providers),
            Finds::new(&providers).with_every_model_listed(),
        ] {
            let opens_on = own.opens_on(&finds);
            assert_eq!(opens_on, OpensOn::Chosen("claude".to_string()));
            assert_eq!(finds.answering(&opens_on), Some(claude.clone()));
        }
        // They agreed to it by the name it had.
        assert!(own.agreed_to(&claude));
        assert!(!own.agreed_to(&other));
        claude.location = ProviderLocation::Hosted {
            host: "elsewhere.example.com".to_string(),
        };
        assert!(!own.agreed_to(&claude));

        let list = own.over(&list());
        let on = list.get(DEFAULT_PROVIDER).expect("it is listed");
        assert_eq!(on.shown, "claude");
        assert_eq!(on.source, SettingSource::Conversation);
        let temperature = list.get("providers.claude.temperature");
        assert_eq!(temperature.expect("it is listed").shown, "0.2");
    }

    #[test]
    fn a_conversation_that_starts_on_a_provider_keeps_it() {
        let far = provider("far", false, hosted());
        let low = Some(ReasoningEffort::Low);
        let started = ConversationSettings::default().starting_on(&far, low);
        assert_eq!(
            started.written().as_deref(),
            Some(
                r#"{"provider":"far","provider_hosted_at":"api.example.com","reasoning_effort":"low"}"#
            )
        );
        assert!(started.agreed_to(&far));

        // What the person chose before stays, and what stood in is agreed to.
        let gone = ConversationSettings::read(Some(
            r#"{"provider":"gone","reasoning_effort":"high","temperature":0.2}"#,
        ));
        let agreed = gone.starting_on(&far, low);
        assert_eq!(agreed.provider(), Some("far"));
        assert_eq!(
            agreed.sampling().reasoning_effort,
            Some(ReasoningEffort::High)
        );
        assert_eq!(agreed.sampling().temperature, Some(0.2));
    }
}
