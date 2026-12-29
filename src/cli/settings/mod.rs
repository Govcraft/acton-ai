//! The settings a person can look at and change, in a chat and outside one.
//!
//! Three questions get an answer here that the configuration file alone
//! does not give:
//!
//! - **What is in effect, and why?** Every setting is listed with its value
//!   and where the value came from: a flag, the environment, the file, or a
//!   default. See [`sheet`].
//! - **What may it be changed to?** Each setting knows its valid values. A
//!   change is checked against them, and against what a launch would
//!   refuse, before anything is touched. See [`Sheet::propose`].
//! - **When does a change count?** A few settings can change under a
//!   running chat. Most are read once, when a chat starts. Each says which,
//!   and a change to the second kind is saved for the next chat and never
//!   reported as if it had happened.
//!
//! A change that loosens what holds the model back (approval, the sandbox,
//! the spending cap) carries a [`Loosening`]: the words to show and the
//! word a person has to type. Nothing here can be reached by the model. The
//! chat sends a change from a key press and the command from its
//! arguments, and no tool leads to either. What the model may propose goes
//! through the library's own tool, which [`tool`] starts.
//!
//! In a chat the settings belong to one actor, the [`keeper`]. It holds the
//! sheet, is the only writer of the file while the chat runs, and passes
//! each change on, as a message, to the actor that owns what changed.

mod catalog;
pub(crate) mod keeper;
mod propose;
pub(crate) mod tool;

pub(crate) use crate::config::conversation::ConversationSettings;
pub(crate) use catalog::{sheet, tilde, Flags, Launch, Ready, Relist, Running};
pub(crate) use propose::Proposal;

use std::path::PathBuf;

use crate::config::ApprovalMode;
use crate::llm::ReasoningEffort;

/// One of the settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Id {
    Provider,
    Model,
    Effort,
    Temperature,
    AnswerLimit,
    Price,
    ApiKey,
    SignIn,
    Approval,
    Sandbox,
    SpendCap,
    ProviderCap,
    TokenCap,
    SignInCap,
    Unpriced,
    Workspace,
    Window,
    Summaries,
    Session,
    AgentsMd,
    ToolRounds,
    RepeatedRounds,
    RecordsLimit,
    KeepChanges,
    ChangesLimit,
    Suggestions,
    Notify,
    DateLine,
    Releases,
}

/// The heading a setting is listed under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Group {
    Model,
    Safety,
    Context,
    Chat,
}

impl Group {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Model => "Model",
            Self::Safety => "Safety",
            Self::Context => "Context",
            Self::Chat => "Chat",
        }
    }
}

/// Where a value came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Source {
    /// A flag of this invocation, as it is typed.
    Flag(&'static str),
    /// `--set` or `--unset` on this invocation.
    Override,
    /// An environment variable, by name.
    Environment(String),
    /// The configuration file.
    File,
    /// Nothing set it.
    Default,
    /// Nothing set it, and what applies has a better name than "default".
    Because(String),
    /// Changed in this chat, and not saved.
    ThisChat,
    /// Changed in a chat of this session and remembered with it.
    ThisSession,
}

impl Source {
    /// The few words the list shows.
    pub(crate) fn shown(&self) -> String {
        match self {
            Self::Flag(flag) => format!("{flag} flag"),
            Self::Override => "--set flag".to_string(),
            Self::Environment(variable) => format!("${variable}"),
            Self::File => "config file".to_string(),
            Self::Default => "default".to_string(),
            Self::Because(why) => why.clone(),
            Self::ThisChat => "this chat".to_string(),
            Self::ThisSession => "this session".to_string(),
        }
    }
}

/// When a change to a setting counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum When {
    /// A running chat can take the new value.
    AtOnce,
    /// The value is read when a chat starts.
    NextChat,
}

/// One value a setting can take.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Choice {
    /// What is typed to choose it, and what the file holds.
    pub(crate) value: String,
    /// What it means, where the word alone does not say.
    pub(crate) note: String,
}

impl Choice {
    fn new(value: &str, note: &str) -> Self {
        Self {
            value: value.to_string(),
            note: note.to_string(),
        }
    }
}

/// What values a setting takes.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Kind {
    /// One of these.
    Choice(Vec<Choice>),
    /// A whole number in this range.
    Whole { least: u64, most: u64 },
    /// A number in this range.
    Decimal { least: f64, most: f64 },
    /// An amount in dollars, above zero.
    Dollars,
    /// Two amounts in dollars: what a million tokens of input and of output
    /// cost.
    Price,
    /// A word or a name.
    Text,
    /// Not changed here, and why.
    Fixed(String),
}

/// One setting as it stands.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Entry {
    pub(crate) id: Id,
    pub(crate) group: Group,
    /// What the list calls it.
    pub(crate) name: &'static str,
    /// What is typed to name it: one word, no spaces.
    pub(crate) word: &'static str,
    /// One sentence on what it does.
    pub(crate) about: &'static str,
    /// Its key in the configuration file, when it has one.
    pub(crate) key: Option<Vec<String>>,
    /// The value in effect, as it would be typed. `None` when nothing sets
    /// it and the default has no spelling of its own.
    pub(crate) value: Option<String>,
    /// The value in effect, as the list shows it.
    pub(crate) shown: String,
    pub(crate) source: Source,
    pub(crate) kind: Kind,
    pub(crate) when: When,
    /// Whether `default` is a value: the key can be taken out of the file.
    pub(crate) resets: bool,
    /// A value saved for the next chat that this chat is not running with.
    pub(crate) next: Option<String>,
}

impl Entry {
    /// Whether this setting can be changed here at all.
    pub(crate) fn changes(&self) -> bool {
        !matches!(self.kind, Kind::Fixed(_))
    }

    /// The key as the file spells it.
    pub(crate) fn key_shown(&self) -> Option<String> {
        self.key.as_ref().map(|key| key.join("."))
    }
}

impl Id {
    /// Whether a change made in a chat without saving it is remembered
    /// with the chat's session, and is there again when the session is
    /// reopened. Never a setting that holds the model back: a loosened
    /// approval mode ends with its chat.
    pub(crate) fn remembered(self) -> bool {
        matches!(self, Self::Provider | Self::Effort | Self::Temperature)
    }
}

impl Sheet {
    /// The row of the setting kept under `key`.
    fn row(&self, key: &[String]) -> Option<&Entry> {
        self.entries
            .iter()
            .find(|entry| entry.key.as_deref() == Some(key))
    }

    fn with_key(&mut self, key: &[String]) -> Option<&mut Entry> {
        self.entries
            .iter_mut()
            .find(|entry| entry.key.as_deref() == Some(key))
    }

    /// Takes over from `fresh` which providers there are to move to.
    fn learn_providers(&mut self, fresh: Self) {
        self.learn(&fresh.context);
        self.context.providers = fresh.context.providers;
        let row = self.entries.iter_mut().find(|row| row.id == Id::Provider);
        let now = fresh.entries.into_iter().find(|row| row.id == Id::Provider);
        if let (Some(row), Some(now)) = (row, now) {
            row.kind = now.kind;
        }
    }

    /// Takes over from `fresh` what the file and the run say of prices
    /// and caps, which later changes are checked against.
    fn learn(&mut self, fresh: &propose::Context) {
        let context = &mut self.context;
        context.no_price.clone_from(&fresh.no_price);
        context.token_capped.clone_from(&fresh.token_capped);
        context.on_sign_in.clone_from(&fresh.on_sign_in);
        context.saved_sign_in_cap = fresh.saved_sign_in_cap;
        context.allow_unpriced = fresh.allow_unpriced;
        context.capped_elsewhere = fresh.capped_elsewhere;
        context.saved_provider_cap = fresh.saved_provider_cap;
        context.saved_cap = fresh.saved_cap;
        context.saved_token_cap = fresh.saved_token_cap;
        context.saved_price = fresh.saved_price;
        context.saved_approval.clone_from(&fresh.saved_approval);
    }
}

/// How long a change is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Keep {
    /// Not in the configuration file. A setting a session remembers is
    /// kept with the session, and any other until this chat ends.
    ThisChat,
    /// In the configuration file.
    Saved,
}

/// What a change does to the chat it is made in.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Live {
    Approval(ApprovalMode),
    /// The provider, by name, that answers from the next message.
    Provider(String),
    Effort(Option<ReasoningEffort>),
    Temperature(Option<f64>),
    /// A cap, which the runtime's accountant takes from the saved
    /// configuration by itself. The chat has nothing more to do.
    Caps,
    /// A context window, the summaries or the tool rounds, which the
    /// runtime's limits keeper takes from the saved configuration by
    /// itself, for the turns that start afterwards.
    Limits,
}

/// Every setting, and the file a saved change goes to.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Sheet {
    pub(crate) entries: Vec<Entry>,
    /// The file a saved change is written to.
    pub(crate) file: PathBuf,
    /// Whether that file exists yet.
    pub(crate) file_exists: bool,
    /// Whether this is the sheet of a chat that is running. Outside one,
    /// nothing takes effect "at once": there is nothing for it to take
    /// effect in.
    pub(crate) in_chat: bool,
    /// The provider that answers in the place of the one the chat is on, by
    /// name. Whoever shows the sheet knows it from the chat.
    pub(crate) stand_in: Option<String>,
    /// What the checks need to know about the configuration.
    pub(crate) context: propose::Context,
}

impl Sheet {
    /// The setting a person named, by its word, its name or its key.
    pub(crate) fn find(&self, named: &str) -> Option<&Entry> {
        let wanted = named.trim().to_ascii_lowercase().replace(['_', ' '], "-");
        self.entries.iter().find(|entry| {
            entry.word == wanted
                || entry.name.replace(' ', "-").eq_ignore_ascii_case(&wanted)
                || entry
                    .key_shown()
                    .is_some_and(|key| key.eq_ignore_ascii_case(named.trim()))
        })
    }

    pub(crate) fn entry(&self, id: Id) -> Option<&Entry> {
        self.entries.iter().find(|entry| entry.id == id)
    }

    /// The words that name a setting, for a message that lists them.
    pub(crate) fn words(&self) -> Vec<&'static str> {
        self.entries
            .iter()
            .filter(|entry| entry.changes())
            .map(|entry| entry.word)
            .collect()
    }

    /// Records that `proposal` was carried out.
    pub(crate) fn accept(&mut self, proposal: &Proposal, keep: Keep) {
        self.file_exists |= keep == Keep::Saved;
        let in_chat = self.in_chat;
        let Some(entry) = self.entries.iter_mut().find(|e| e.id == proposal.id) else {
            return;
        };
        let source = match keep {
            Keep::Saved => Source::File,
            Keep::ThisChat if proposal.back_to_file => Source::File,
            // A session that drops its own value has none, like one that
            // never had one.
            Keep::ThisChat if proposal.id.remembered() && proposal.value.is_none() => {
                Source::Default
            }
            Keep::ThisChat if proposal.id.remembered() => Source::ThisSession,
            Keep::ThisChat => Source::ThisChat,
        };
        // A change the chat did not take is one for the next chat, even to
        // a setting a chat can usually take.
        if proposal.live.is_some() || !in_chat {
            entry.value.clone_from(&proposal.value);
            entry.shown.clone_from(&proposal.to);
            entry.source = if proposal.value.is_none() && keep == Keep::Saved {
                Source::Default
            } else {
                source
            };
            entry.next = None;
        } else {
            // The chat goes on with what it started with.
            entry.next = Some(proposal.to.clone());
        }
        match proposal.id {
            Id::SpendCap => {
                self.context.saved_cap = proposal.value.as_deref().and_then(|cap| cap.parse().ok());
            }
            Id::ProviderCap => {
                self.context.saved_provider_cap =
                    proposal.value.as_deref().and_then(|cap| cap.parse().ok());
            }
            Id::TokenCap => {
                self.context.saved_token_cap =
                    proposal.value.as_deref().and_then(|cap| cap.parse().ok());
                let provider = self.context.provider.clone();
                if proposal.value.is_some() {
                    self.context.token_capped.insert(provider);
                } else {
                    self.context.token_capped.remove(&provider);
                }
            }
            Id::SignInCap => {
                self.context.saved_sign_in_cap =
                    proposal.value.as_deref().and_then(|cap| cap.parse().ok());
            }
            Id::Unpriced => {
                self.context.allow_unpriced = proposal.value.as_deref() == Some("on");
            }
            Id::Price => {
                let provider = self.context.provider.clone();
                self.context.saved_price = proposal
                    .value
                    .as_deref()
                    .and_then(crate::config::list::price_from);
                if proposal.value.is_some() {
                    self.context.no_price.remove(&provider);
                } else {
                    self.context.no_price.insert(provider);
                }
            }
            Id::Approval if keep == Keep::Saved => {
                self.context.saved_approval.clone_from(&proposal.value);
            }
            Id::Sandbox => self.context.sandbox_saved = proposal.value.as_deref() != Some("off"),
            _ => {}
        }
    }
}
