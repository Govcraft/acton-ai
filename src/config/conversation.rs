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
use super::models::provider_of;
use super::tool::ConversationOn;
use crate::llm::{ReasoningEffort, SamplingParams};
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
            Self::Closed => f.write_str("the chat has closed"),
        }
    }
}

impl std::error::Error for NotChosen {}

/// Which provider answers in a conversation that is opened again.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpensOn {
    /// This one, which the conversation chose or the front end asked for.
    Chosen(String),
    /// The configuration's default. The conversation chose none.
    #[default]
    Default,
    /// The configuration's default, because the provider the conversation
    /// was on is gone. The person should be told.
    DefaultInstead {
        /// The provider that is gone.
        gone: String,
    },
    /// None yet. The provider the conversation was on is gone, the
    /// conversation never left this machine or the person's own network,
    /// and the default would send it elsewhere. Send nothing until the
    /// person has named a provider.
    AskFirst {
        /// The provider that is gone.
        gone: String,
        /// Where the default provider would send the conversation.
        host: String,
    },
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
    /// on and keeps nothing of its own, so that it follows the
    /// configuration when it is next opened.
    ///
    /// Answers whether [`written`](Self::written) is another text now.
    pub fn follow(&mut self, choice: ConversationChoice) -> bool {
        let before = self.kept.clone();
        match choice {
            ConversationChoice::Provider(provider) => {
                self.kept.provider = None;
                self.kept.provider_hosted_at = None;
                self.asked_provider = provider.map(|provider| provider.name);
            }
            ConversationChoice::Effort(level) => {
                self.kept.reasoning_effort = None;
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
            }
            ConversationChoice::Effort(level) => {
                self.asked.reasoning_effort = None;
                self.kept.reasoning_effort = level;
            }
            ConversationChoice::Temperature(value) => {
                self.asked.temperature = None;
                self.kept.temperature = value;
            }
        }
        self.kept != before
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
        let sampling = self.sampling();
        let effort = sampling.reasoning_effort.map(|level| level.to_string());
        ConversationOn::provider(self.provider().unwrap_or(default))
            .effort(effort.as_deref())
            .temperature(sampling.temperature)
    }

    /// The provider that answers when this conversation is opened in a
    /// runtime that has `providers`, as
    /// [`ActonAI::providers`](crate::facade::ActonAI::providers) lists
    /// them.
    #[must_use]
    pub fn opens_on(&self, providers: &[ProviderInfo]) -> OpensOn {
        if let Some(asked) = &self.asked_provider {
            return OpensOn::Chosen(asked.clone());
        }
        let Some(own) = &self.kept.provider else {
            return OpensOn::Default;
        };
        if providers.iter().any(|provider| &provider.name == own) {
            return OpensOn::Chosen(own.clone());
        }
        let default = providers.iter().find(|provider| provider.is_default);
        let elsewhere = match default.map(|provider| &provider.location) {
            Some(ProviderLocation::ThisMachine | ProviderLocation::PrivateNetwork { .. }) => None,
            Some(ProviderLocation::Hosted { host }) => Some(host.clone()),
            // Nobody can say that it stays here.
            Some(ProviderLocation::Unknown) | None => Some("a hosted service".to_string()),
        };
        let gone = own.clone();
        match (elsewhere, &self.kept.provider_hosted_at) {
            (Some(host), None) => OpensOn::AskFirst { gone, host },
            _ => OpensOn::DefaultInstead { gone },
        }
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
        if self.kept.provider.as_ref() != Some(&provider.name) {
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
                Some(DEFAULT_PROVIDER) => self
                    .provider()
                    .filter(|name| *name == on)
                    .map(|name| (name.into(), name.to_string(), self.asked_provider.is_some())),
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
        let entry = list.get(DEFAULT_PROVIDER)?;
        self.provider()
            .filter(|name| entry.kind.takes(&(*name).into()).is_ok())
            .or(entry.value.as_ref().and_then(toml::Value::as_str))
            .map(str::to_string)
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

    #[test]
    fn a_conversation_that_never_left_is_not_sent_away_on_a_default() {
        let stayed = ConversationSettings::read(Some(r#"{"provider":"gone"}"#));
        let left = ConversationSettings::read(Some(
            r#"{"provider":"gone","provider_hosted_at":"api.example.com"}"#,
        ));
        let gone = || "gone".to_string();
        let away = [provider("claude", true, hosted())];
        assert_eq!(
            stayed.opens_on(&away),
            OpensOn::AskFirst {
                gone: gone(),
                host: "api.example.com".to_string()
            }
        );
        assert_eq!(
            left.opens_on(&away),
            OpensOn::DefaultInstead { gone: gone() }
        );
        // Nobody knows where the application's own client sends it.
        let unknown = [provider("own", true, ProviderLocation::Unknown)];
        assert!(matches!(
            stayed.opens_on(&unknown),
            OpensOn::AskFirst { .. }
        ));

        let near = [
            provider("local", true, ProviderLocation::ThisMachine),
            provider("gone", false, hosted()),
        ];
        assert_eq!(
            stayed.opens_on(&near[..1]),
            OpensOn::DefaultInstead { gone: gone() }
        );
        assert_eq!(stayed.opens_on(&near), OpensOn::Chosen(gone()));
        assert_eq!(
            ConversationSettings::default().opens_on(&near),
            OpensOn::Default
        );
        let named = stayed.asked_for(Some("local".to_string()), SamplingParams::default());
        assert_eq!(
            named.opens_on(&away),
            OpensOn::Chosen("local".to_string()),
            "the front end named one"
        );
    }
}
