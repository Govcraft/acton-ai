//! The actor that holds a runtime's configuration.
//!
//! One keeper is started with every runtime, before the actors that the
//! configuration shapes. It holds what the configuration said, with every
//! credential taken out, and the file it was read from when there was one.
//! Anything outside the runtime that wants to know what it runs on (a
//! settings screen, a command, a tool the model calls) asks the keeper
//! instead of reading a file that may not be the one in use.
//!
//! ```rust,ignore
//! let settings = runtime.settings().await?;
//! println!("from {:?}, revision {}", settings.file, settings.revision);
//! for setting in &settings.entries {
//!     println!("{} = {}", setting.key, setting.value);
//! }
//! ```
//!
//! A change goes to the keeper as a message too. [`ChangeSettings`] is
//! checked, written to the file when it is to be saved, applied to what
//! the keeper holds, and announced to the runtime as [`ConfigChanged`]:
//!
//! ```rust,ignore
//! let outcome = runtime
//!     .change_settings(ChangeSettings::saved(
//!         [SettingChange::set(["providers", "local", "temperature"], 0.2)],
//!         Caller::Person,
//!     ))
//!     .await?;
//! ```
//!
//! # One change at a time
//!
//! The keeper is the runtime's only writer of its configuration file.
//! Changes are taken in the order they arrive and the next waits while one
//! is being written or taken up by the runtime, so two saves are applied in
//! the order they were written in. The file is written by the writer that
//! keeps comments and layout. When the write fails, nothing changes: not the file, not what
//! the keeper holds, and no announcement is made. The asker hears why.
//!
//! # Who may change what
//!
//! A change says who asks: a [`Caller`]. A person may change any setting;
//! the front end that sends `Caller::Person` vouches that a person asked
//! for exactly this, and confirmed it where it loosens something.
//!
//! The model and the program are held to the keys they change, whether
//! they set one or take it out. Refused for them, with the reason: any
//! key under `sandbox`, `tool_policy`, `budget` or `audit`; the approval
//! mode; the limits on tool rounds; the default provider and a provider's
//! failover list, which decide where a conversation is sent; every key
//! the project-file rule judges by its value or does not know (a
//! provider's address and key source, MCP servers, telemetry and search
//! addresses); and a path that leaves the project's folder. What is left
//! is theirs: a temperature, a context size. A program may also set a
//! price, but not a lower one while a cap in dollars counts with it.
//!
//! A change that carries a table is checked key by key, as if each had
//! come alone. No caller sends a credential: a change that sets a key
//! named like one is refused. Name the environment variable that holds it
//! instead.
//!
//! # What a change does to a running program
//!
//! A value is held to what the list of settings says its setting takes,
//! whoever asks: see [`ListSettings`].
//!
//! The keeper holds the new value, hands it to the actors that use it, and
//! announces and answers the change when they have it. So the next question
//! goes by the new value. One size is known later: a context window that a
//! provider's server has to be asked about, which
//! [`LimitsChanged`](crate::facade::LimitsChanged) tells. Whether a value
//! is in force depends on the actor that uses it. The
//! [approval desk](crate::approval::desk) takes a changed approval mode for
//! the tool calls that come after it. In a chat, the provider changes at
//! once, through `/settings` and `/model`. The chat also applies a changed
//! effort or temperature itself, as values of its conversation. The cost
//! accountant takes the prices and the `[budget]` section, unless the
//! program set the caps itself:
//! see [`ActonAI::caps_follow_configuration`](crate::facade::ActonAI::caps_follow_configuration).
//! The limits keeper takes the context windows, the summaries policy, the
//! round limits, and each provider's reasoning effort and temperature:
//! see [`LimitsChanged`](crate::facade::LimitsChanged).
//! No other actor replaces its value yet, so every other setting is held
//! and announced only: a saved one is in force from the next start, and
//! one changed for the run alone is in force nowhere until its actor
//! listens.
//!
//! # When the file is changed from outside
//!
//! A person edits the file, or another program that runs on it saves a
//! setting. Where the runtime
//! [follows its file](crate::facade::ActonAIBuilder::follow_config_file),
//! the keeper looks at it every two seconds and compares it with the file
//! as it last saw it. Nobody knows who made the edit, so it takes only a
//! setting that an actor of the runtime follows, that this run has no
//! value of its own for, and that loosens nothing. It announces those as
//! [`ConfigChanged`] by [`Caller::File`], and all it found as
//! [`ConfigReloaded`]. A file it cannot use changes nothing, and is told
//! as [`ConfigFileInvalid`]. None of this counts as a person's agreement
//! to a project's own file.
//!
//! # No credential in what is held
//!
//! A person may write a value that holds a credential, such as an address
//! with a password. The file gets it as written. What the keeper holds,
//! lists and announces is scrubbed first, the same way as at the start.
//!
//! # What it holds, and what it does not
//!
//! The keeper holds the configuration as it was given to the builder:
//! [`from_config_file`](crate::facade::ActonAIBuilder::from_config_file),
//! [`from_config`](crate::facade::ActonAIBuilder::from_config) or
//! [`apply_config`](crate::facade::ActonAIBuilder::apply_config). A value
//! the program then set on the builder itself, such as another default
//! provider, is the program's and is not listed.
//!
//! It holds no key. An `api_key` written into the file is listed as
//! `[redacted]`, which says that one is set and nothing else; a password
//! inside an address, an MCP server's environment and telemetry headers are
//! treated the same way. A key therefore cannot leave in a message.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;
use tokio::sync::mpsc;

use super::list::{self, CompareWithFile, Facts, FileDifferences, ListSettings, SettingsList};
use super::loosening::{self, Loosens};
use super::models::{model_name, price_table, provider_of, ModelFileConfig};
use super::project_config::is_section;
use super::reload::{self, ConfigFileInvalid, ConfigReloaded, Following, Glance, HeldInFile};
use super::{ActonAIConfig, ApprovalMode};
use crate::config::config_file::{self, Edit, Saved};
use crate::config::records::ConfigRecords;
use crate::config::redact::{is_secret_name, Unprinted};
use crate::types::SettingsTicket;

/// Asks a runtime's configuration keeper for the settings it holds.
///
/// Answered with [`Settings`]. From outside the actor system use
/// [`ActonAI::settings`](crate::facade::ActonAI::settings), which sends
/// this.
#[acton_message]
pub struct ReadSettings;

impl Request for ReadSettings {
    type Response = Settings;
}

/// What a runtime's configuration said, as its keeper holds it.
#[acton_message]
#[non_exhaustive]
pub struct Settings {
    /// Goes up by one with every change the keeper applies. Two answers
    /// with the same revision hold the same settings.
    pub revision: u64,
    /// The file the configuration was read from, when it came from one.
    /// `None` for a configuration the program built itself.
    pub file: Option<PathBuf>,
    /// Every key the configuration set, in the order of their names.
    pub entries: Vec<Setting>,
}

impl Settings {
    /// The value of `key`, written as in a TOML file, when the
    /// configuration set it.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries
            .binary_search_by(|setting| setting.key.as_str().cmp(key))
            .ok()
            .map(|at| self.entries[at].value.as_str())
    }
}

/// One key of the configuration and its value.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Setting {
    /// The key as a path through the file's tables:
    /// `providers.local.temperature`.
    pub key: String,
    /// The value as a TOML file writes it: `0.2`, `"auto"`, `["a", "b"]`.
    /// A credential is `"[redacted]"`.
    pub value: String,
}

/// Asks a runtime's configuration keeper to change settings.
///
/// Answered with a [`SettingsOutcome`]. The changes are made together or
/// not at all. From outside the actor system use
/// [`ActonAI::change_settings`](crate::facade::ActonAI::change_settings).
#[acton_message]
pub struct ChangeSettings {
    /// What to change. Made together: all of them or none.
    pub changes: Vec<SettingChange>,
    /// Whether the change is written to the configuration file.
    pub keep: KeepSetting,
    /// Who asks for it.
    ///
    /// A change from [`Caller::Model`] is held to the few settings a
    /// model may touch, and within those it is carried out without a
    /// question. Whoever sends one has asked the person first. The
    /// [settings tool](super::tool) does that for any front end.
    pub by: Caller,
}

impl ChangeSettings {
    /// A change that is written to the configuration file.
    #[must_use]
    pub fn saved(changes: impl IntoIterator<Item = SettingChange>, by: Caller) -> Self {
        Self {
            changes: changes.into_iter().collect(),
            keep: KeepSetting::Saved,
            by,
        }
    }

    /// A change that lasts as long as the runtime and is written nowhere.
    #[must_use]
    pub fn for_this_run(changes: impl IntoIterator<Item = SettingChange>, by: Caller) -> Self {
        Self {
            changes: changes.into_iter().collect(),
            keep: KeepSetting::ThisRun,
            by,
        }
    }
}

impl Request for ChangeSettings {
    type Response = SettingsOutcome;
}

/// Goes ahead with a change the keeper is holding for a person's word.
///
/// Answered with a [`SettingsOutcome`]. The word is the one
/// [`SettingsOutcome::Held`] named, as the person typed it. A front end
/// sends this only for a word a person typed: never one a model, a tool
/// or a file supplied.
///
/// The ticket is for the change as it was judged. When the settings or
/// the file have changed since, the change is judged again and, where it
/// still loosens something, held again under a new ticket.
///
/// Printed with `{:?}` it shows its ticket and not what the person typed.
// Not `#[acton_message]`: that derives `Debug`, which would print the word.
#[derive(Clone)]
pub struct ConfirmChange {
    /// The ticket the keeper gave the held change.
    pub ticket: SettingsTicket,
    /// The word the person typed.
    pub word: String,
}

impl fmt::Debug for ConfirmChange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConfirmChange")
            .field("ticket", &self.ticket)
            .finish_non_exhaustive()
    }
}

impl Request for ConfirmChange {
    type Response = SettingsOutcome;
}

/// Drops a change the keeper is holding for a person's word. Nothing is
/// answered: a ticket that is not waiting is ignored.
#[acton_message]
pub struct WithdrawChange {
    /// The ticket the keeper gave the held change.
    pub ticket: SettingsTicket,
}

/// One key and what becomes of it.
#[derive(Debug, Clone, PartialEq)]
pub struct SettingChange {
    /// The key as a path through the file's tables, one part per table:
    /// `["providers", "local", "temperature"]`.
    pub key: Vec<String>,
    /// The new value, or `None` to take the key out so that its default
    /// applies again.
    pub value: Option<toml::Value>,
}

impl SettingChange {
    /// Gives `key` the value `value`.
    #[must_use]
    pub fn set<K: Into<String>>(
        key: impl IntoIterator<Item = K>,
        value: impl Into<toml::Value>,
    ) -> Self {
        Self {
            key: key.into_iter().map(Into::into).collect(),
            value: Some(value.into()),
        }
    }

    /// Takes `key` out, so that its default applies again.
    #[must_use]
    pub fn unset<K: Into<String>>(key: impl IntoIterator<Item = K>) -> Self {
        Self {
            key: key.into_iter().map(Into::into).collect(),
            value: None,
        }
    }

    /// What it does to the text. A table given to a section sets the keys
    /// it names, and leaves the others in the section as they are.
    pub(crate) fn edits(&self) -> Vec<Edit> {
        match &self.value {
            Some(toml::Value::Table(table)) if !table.is_empty() && is_section(&self.key) => table
                .iter()
                .flat_map(|(name, value)| {
                    let key = self.key.iter().chain([name]).cloned();
                    Self::set(key, value.clone()).edits()
                })
                .collect(),
            Some(value) => vec![Edit::set(self.key.iter().cloned(), value.clone())],
            None => vec![Edit::remove(self.key.iter().cloned())],
        }
    }
}

/// Whether a change is written to the configuration file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeepSetting {
    /// Written to the file, so it holds for every later run as well.
    Saved,
    /// Held by this runtime's keeper only, and gone when it stops.
    ThisRun,
}

/// Who asks for a change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Caller {
    /// A person, through a front end that vouches for it: a person asked
    /// for exactly this change. A front end never sends this for a change
    /// that a model or a file asked for. Where the change loosens
    /// something, the keeper holds it and answers
    /// [`SettingsOutcome::Held`]; it is made once the person's typed word
    /// arrives in a [`ConfirmChange`].
    Person,
    /// The model, through a tool.
    Model,
    /// The program that embeds the runtime, with no person asked.
    Program,
    /// The configuration file, edited while the runtime runs. The keeper
    /// says so in a [`ConfigChanged`]; a change that is sent to it as
    /// coming from the file is refused.
    File,
}

/// What became of a [`ChangeSettings`].
///
/// Printed with `{:?}`, a held change shows its ticket and neither the
/// word nor the sentences, so that no log line carries them.
// Not `#[acton_message]`: that derives `Debug`, which would print the word.
#[derive(Clone)]
#[non_exhaustive]
pub enum SettingsOutcome {
    /// The change is made, and written if it was to be saved.
    Changed {
        /// The keeper's revision with this change in it.
        revision: u64,
        /// Something the asker should know about how it was saved, such
        /// as a write made without a lock against another process.
        note: Option<String>,
    },
    /// Nothing was changed, and why.
    Refused {
        /// The reason, as a sentence a person can be shown.
        why: String,
    },
    /// Nothing was changed yet. The change takes away something that
    /// holds the model back, or sends a conversation, a key or the start
    /// of a program somewhere new, so the keeper holds it until a person
    /// types `word`. Show the person `means` and the word, and send what
    /// they type in a [`ConfirmChange`].
    ///
    /// This answer is for a person's eyes. It must never be returned to a
    /// model through a tool or put into a conversation: a model that reads
    /// the word could ask for it to be sent. Only [`Caller::Person`]
    /// receives it; the model and the program are refused such a change.
    Held {
        /// Names the held change in the [`ConfirmChange`] that follows.
        ticket: SettingsTicket,
        /// The word the person types to go ahead.
        word: String,
        /// What the change means, a sentence for each thing it loosens.
        means: Vec<String>,
    },
}

/// Settings changed: broadcast by the keeper once a change is made and the
/// runtime uses it, and after it is written when it was to be saved.
///
/// An actor that uses a value subscribes to this and replaces its copy.
/// The values are written as in a TOML file and hold no credential.
#[acton_message]
#[non_exhaustive]
pub struct ConfigChanged {
    /// The keeper's revision with this change in it.
    pub revision: u64,
    /// The keys that changed. A value of `None` means the key was taken
    /// out and its default applies again.
    pub changes: Vec<(String, Option<String>)>,
    /// Whether the change was written to the configuration file.
    pub keep: KeepSetting,
    /// Who asked for it.
    pub by: Caller,
}

/// What the builder hands the keeper it starts.
#[derive(Debug, Clone, Default)]
pub(crate) struct Kept {
    /// The configuration with its credentials taken out.
    pub(crate) shown: ActonAIConfig,
    pub(crate) file: Option<PathBuf>,
    /// Where a saved change is written when that is not the file the
    /// configuration was read from: the file to create when there was
    /// none.
    pub(crate) save_to: Option<PathBuf>,
    /// Whether `file` belongs to somebody else: it is read, and never
    /// written to.
    pub(crate) file_is_only_read: bool,
    /// Where locks and agreements are kept. The person's own places when
    /// unset.
    pub(crate) records: Option<ConfigRecords>,
    /// Whether the runtime's caps follow the configuration while it
    /// runs, which makes a change to one count at once.
    pub(crate) caps_live: bool,
    /// The providers that a cap in dollars counts which the program set
    /// and the configuration does not name.
    pub(crate) capped_by_program: BTreeSet<String>,
    /// The runtime's providers, and whether the program gave each one a
    /// price of its own. The program may have added some that the
    /// configuration does not name.
    pub(crate) providers: BTreeMap<String, bool>,
    /// Those of them that use the ChatGPT sign-in.
    pub(crate) on_sign_in: BTreeSet<String>,
    /// Which of the runtime's limits follow the configuration while it
    /// runs: windows, summaries, round limits.
    pub(crate) limits_live: crate::config::list::LimitsLive,
    /// Whether changes are refused where nobody named an approval mode.
    pub(crate) refuses_by_default: bool,
    /// The mode the runtime's approval desk starts under. `None` where it
    /// has no desk.
    pub(crate) desk_mode: Option<ApprovalMode>,
    /// How often the file is looked at for edits made from outside.
    /// `None` leaves them for the next start.
    pub(crate) look_every: Option<Duration>,
}

impl Kept {
    /// `config` as the keeper may hold it: without a credential.
    pub(crate) fn of(config: &ActonAIConfig, file: Option<PathBuf>) -> Self {
        Self {
            shown: crate::config::scrub::scrub_secrets(config.clone()),
            file,
            save_to: None,
            file_is_only_read: false,
            records: None,
            caps_live: false,
            capped_by_program: BTreeSet::new(),
            providers: BTreeMap::new(),
            on_sign_in: BTreeSet::new(),
            limits_live: crate::config::list::LimitsLive::default(),
            refuses_by_default: false,
            desk_mode: None,
            look_every: None,
        }
    }

    /// The keeper has all of `config`, of which the runtime uses a part.
    pub(crate) fn is_all_of(&mut self, config: &ActonAIConfig) {
        self.shown = crate::config::scrub::scrub_secrets(config.clone());
    }

    /// The runtime starts under the approval mode `mode`, which somebody
    /// named. Where that was not the configuration, it was the program.
    pub(crate) fn approval_is(&mut self, mode: ApprovalMode) {
        self.shown.cli.get_or_insert_with(Default::default).approval = Some(mode);
    }
}

/// The approval modes of the runtimes that joined, as far as a person needs
/// to know of them who sets one for all.
#[derive(Debug, Default)]
struct ModesBeside {
    /// The strictest that one of them was launched with. One that has stopped
    /// is still counted: then a person is asked once more than needed.
    strictest: Option<ApprovalMode>,
    /// Whether a person set one for all of them since, for this run.
    overruled: bool,
}

impl ModesBeside {
    /// A runtime that starts under `mode` joins.
    fn joined_by(&mut self, mode: ApprovalMode) {
        let stricter = |known: &ApprovalMode| known.strictness() >= mode.strictness();
        self.strictest = self.strictest.filter(stricter).or(Some(mode));
        self.overruled = false;
    }

    /// A person sets the mode of all of them.
    fn set(&mut self, keep: KeepSetting) {
        match keep {
            KeepSetting::ThisRun => self.overruled = true,
            KeepSetting::Saved => *self = Self::default(),
        }
    }

    /// The strictest that is in force in one of them.
    fn in_force(&self) -> Option<ApprovalMode> {
        self.strictest.filter(|_| !self.overruled)
    }
}

/// The keeper's state. One actor owns it; a change will arrive as a
/// message and be applied in a `mutate_on` handler.
#[acton_actor]
pub(crate) struct ConfigKeeper {
    revision: u64,
    file: Option<PathBuf>,
    /// The file the next start reads, which is looked at for edits.
    reads: Option<PathBuf>,
    /// The same, where a saved change may be written to it.
    save_to: Option<PathBuf>,
    records: Option<ConfigRecords>,
    /// What the configuration says now, as the text of a TOML file with
    /// no credential in it. A change is tried on this text first.
    text: String,
    /// The same as the runtime started with it.
    launched: String,
    entries: Vec<Setting>,
    /// Changes that arrived while one was being written or taken, oldest
    /// first.
    /// A change a person confirmed carries what it was judged against.
    waiting: VecDeque<Waiting>,
    /// A person's change that loosens something, until its word arrives.
    /// One at a time: a later one takes its place.
    held: Option<HeldChange>,
    /// The change being written to the file.
    writing: Option<Writing>,
    /// The keys changed for this run and not saved.
    this_run: BTreeSet<Vec<String>>,
    /// What each of them was before the first such change.
    before_this_run: BTreeMap<Vec<String>, Option<toml::Value>>,
    /// The keys the program started the runtime with at another value
    /// than the file's: a flag, an override, a section it took out.
    by_program: BTreeSet<Vec<String>>,
    /// Whether a change to a cap counts at once.
    caps_live: bool,
    /// The providers that a cap of the program's counts in dollars.
    capped_by_program: BTreeSet<String>,
    /// The runtime's providers that use the ChatGPT sign-in.
    on_sign_in: BTreeSet<String>,
    /// The runtime's providers, and whether the program priced each.
    providers: BTreeMap<String, bool>,
    /// Which limits follow a change at once.
    limits_live: crate::config::list::LimitsLive,
    /// Whether changes are refused where nobody named an approval mode.
    refuses_by_default: bool,
    /// What the runtimes that joined have as their approval mode.
    beside_modes: ModesBeside,
    /// The brokers of the other runtimes that have these settings.
    beside: Vec<BrokerRef>,
    /// What the keeper remembers of its file while it follows it.
    following: Option<Following>,
    /// The change that the actors that own a setting are taking.
    taking: Option<Taking>,
}

/// How long the actors that own a setting have to take a change. They do
/// it from memory. One that is stuck must not keep every later change
/// waiting.
const TAKE_LIMIT: Duration = Duration::from_secs(5);

/// A change that is made but not yet in use everywhere, and what is told
/// once it is.
#[derive(Debug)]
struct Taking {
    revision: u64,
    changed: ConfigChanged,
    then: Then,
}

/// What comes after the announcement of a change.
#[derive(Debug)]
enum Then {
    /// Whoever asked for it is answered.
    Answer {
        settled: Option<ConfigReloaded>,
        asker: OutboundEnvelope,
        outcome: SettingsOutcome,
    },
    /// It came from the file.
    Tell { read: FileRead, tell: bool },
}

/// Every actor that owns a setting has taken the change, or the time for
/// it is up.
#[acton_message]
struct Taken {
    revision: u64,
}

/// Open for as long as an actor has yet to take a change. Dropped with
/// the message that carries it, also when the actor it was for is gone.
#[derive(Debug, Clone)]
pub(crate) struct NotTaken {
    _open: mpsc::Sender<()>,
}

/// It is time to look at the file.
#[acton_message]
struct LookDue;

/// The file was looked at.
#[acton_message]
struct Looked(Glance);

/// What a changed file does to the run.
struct FromFile {
    /// What was taken, when something was.
    announced: Option<Announced>,
    read: FileRead,
    /// Whether the program is told of it. Not of a version that changed
    /// no setting, unless it ends what the program was told before.
    tell: bool,
}

/// The file was edited, and this is what it and the run say now.
///
/// Broadcast for every version that can be used, before the
/// [`ConfigReloaded`] for the program: also for one that changes nothing
/// for the run, such as an edit that is taken back. A list that shows
/// what the next start will have goes by this. Holds no credential.
#[acton_message]
pub(crate) struct FileRead {
    pub(crate) told: ConfigReloaded,
    /// The settings this version of the file changed, by the keys of the
    /// list. What `told` names besides these was said of an earlier one.
    pub(crate) edited: BTreeSet<Vec<String>>,
    /// The configuration the run holds.
    pub(crate) run: Arc<ActonAIConfig>,
    /// The configuration the file holds, also as it is written there.
    pub(crate) file: Arc<ActonAIConfig>,
    pub(crate) written: Arc<toml::Table>,
}

/// What a change was judged against: the keeper's own text by its
/// revision, and the file as it was read. A word given for a change
/// counts only while both are what they were.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Judged {
    revision: u64,
    /// The file's text, for a change that is to be saved. `None` when
    /// there is no file yet, or nothing is written.
    file: Option<String>,
}

impl fmt::Debug for SettingsOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Changed { revision, note } => f
                .debug_struct("Changed")
                .field("revision", revision)
                .field("note", note)
                .finish(),
            Self::Refused { why } => f.debug_struct("Refused").field("why", why).finish(),
            Self::Held { ticket, .. } => f
                .debug_struct("Held")
                .field("ticket", ticket)
                .finish_non_exhaustive(),
        }
    }
}

/// A change waiting for its turn.
#[derive(Debug)]
struct Waiting {
    change: ChangeSettings,
    asker: OutboundEnvelope,
    /// What it was judged against when a person gave its word.
    confirmed: Option<Judged>,
    /// The value the setting must still have when its turn comes.
    still: Option<Option<toml::Value>>,
    /// Whether it ends an earlier change for this run.
    ends: Ends,
}

impl Waiting {
    /// A request to end what was changed about `key` for this run.
    fn to_end(key: Vec<String>, by: Caller, ends: Ends, asker: OutboundEnvelope) -> Self {
        Self {
            change: ChangeSettings::for_this_run([SettingChange { key, value: None }], by),
            asker,
            confirmed: None,
            still: None,
            ends,
        }
    }
}

/// Whether a request ends an earlier change for this run. What the setting
/// goes back to is looked up when its turn comes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ends {
    /// It is a change of its own.
    No,
    /// It does, by the rules of any other change.
    ByTheRules,
    /// It does, with the chat it was for.
    WithItsChat,
}

/// Ends what was changed about a setting for this run.
///
/// The setting is again what it was before the first such change, and no
/// longer listed as [`ThisRun`](super::SettingSource::ThisRun). Where the
/// file was edited meanwhile, it is what the file says now, unless that is
/// looser than what was there before.
///
/// Answered like [`ChangeSettings`], under the same rules for who asks: to
/// go back can loosen something too, such as a cap that was lowered for
/// this run. A person's request is then answered with
/// [`SettingsOutcome::Held`] until their word arrives in a
/// [`ConfirmChange`], and one from the model or the program is refused.
/// Where nothing was changed for this run, the answer is
/// [`SettingsOutcome::Changed`] with the revision as it was.
///
/// From outside the actor system use
/// [`ActonAI::end_for_this_run`](crate::facade::ActonAI::end_for_this_run).
#[acton_message]
pub struct EndForThisRun {
    /// The setting, as the list of settings names it
    /// ([`SettingEntry::key`](super::SettingEntry::key)). A section ends
    /// every change for this run under it.
    pub key: Vec<String>,
    /// Who asks for it.
    pub by: Caller,
}

impl EndForThisRun {
    /// Ends the change to `key`.
    #[must_use]
    pub fn new<K: Into<String>>(key: impl IntoIterator<Item = K>, by: Caller) -> Self {
        Self {
            key: key.into_iter().map(Into::into).collect(),
            by,
        }
    }
}

impl Request for EndForThisRun {
    type Response = SettingsOutcome;
}

/// The same for a front end that kept a change to one chat and goes on with
/// another. It asks for no word: the person agreed to what the other chat
/// has when they set it, and leaving a chat is no change they asked for.
#[acton_message]
pub(crate) struct EndWithItsChat {
    pub(crate) key: Vec<String>,
}

impl Request for EndWithItsChat {
    type Response = SettingsOutcome;
}

/// Changes one setting, but only from the value a person was shown.
///
/// They agreed to go from `was` to the new value. From any other value it
/// is another change, and it is refused. Compared when the change's turn
/// comes, after every change ahead of it, so nothing fits in between.
/// Answered like [`ChangeSettings`].
#[acton_message]
pub(crate) struct ChangeIfStill {
    /// The one setting to change.
    pub(crate) change: SettingChange,
    /// The value the list gave for it. `None` when nothing set it.
    pub(crate) was: Option<toml::Value>,
    pub(crate) keep: KeepSetting,
    pub(crate) by: Caller,
}

impl Request for ChangeIfStill {
    type Response = SettingsOutcome;
}

/// A change waiting for a person's word.
#[derive(Debug)]
struct HeldChange {
    ticket: SettingsTicket,
    word: Unprinted<String>,
    change: ChangeSettings,
    judged: Judged,
    ends: Ends,
}

/// What ending a change for this run comes to.
struct Ending {
    /// What the setting goes back to.
    change: ChangeSettings,
    /// The keeper's text with that.
    after: String,
    judged: Judged,
}

/// A change on its way into the file.
#[derive(Debug)]
struct Writing {
    change: ChangeSettings,
    /// The keeper's text with the change made.
    after: String,
    asker: OutboundEnvelope,
}

/// The write of the change being saved is over.
#[acton_message]
struct Written {
    result: WriteResult,
}

#[derive(Debug, Clone)]
enum WriteResult {
    /// Written, with a note about how when there is one.
    Done(Option<String>),
    /// Not written, and why.
    Failed(String),
    /// Not written: it loosens something and has no word yet for what it
    /// was judged against.
    Hold { loosens: Loosens, judged: Judged },
}

/// What a change that passed its checks does next.
enum Checked {
    /// It is written to this file first.
    Write { file: PathBuf, after: String },
    /// It is applied as it is.
    Apply { after: String },
}

impl ConfigKeeper {
    /// Starts the keeper of `runtime` holding `kept`.
    pub(crate) async fn spawn(runtime: &mut ActorRuntime, kept: Kept) -> ActorHandle {
        let mut keeper = runtime.new_actor_with_name::<Self>("config_keeper".to_string());
        // A configuration that was read from TOML is written as TOML
        // again. Should one hold something TOML cannot say, the keeper
        // lists nothing rather than something wrong.
        let text = toml::to_string(&kept.shown).unwrap_or_default();
        keeper.model.entries = entries(&text);
        keeper.model.launched.clone_from(&text);
        keeper.model.text = text;
        keeper.model.reads = kept.save_to.clone().or_else(|| kept.file.clone());
        keeper.model.save_to = if kept.file_is_only_read {
            kept.save_to
        } else {
            keeper.model.reads.clone()
        };
        keeper.model.file = kept.file;
        keeper.model.records = kept.records;
        keeper.model.caps_live = kept.caps_live;
        keeper.model.capped_by_program = kept.capped_by_program;
        keeper.model.on_sign_in = kept.on_sign_in;
        keeper.model.providers = kept.providers;
        keeper.model.limits_live = kept.limits_live;
        keeper.model.refuses_by_default = kept.refuses_by_default;
        // What the program gave that the file does not say is the
        // program's, and is listed so. Compared once, here: a file that
        // is edited later differs for another reason.
        if let Some(path) = keeper.model.reads.clone() {
            let start = reload::look(&path, None).await;
            if let Some(Ok(text)) = start.text(&path) {
                let table = |text: &str| text.parse::<toml::Table>().unwrap_or_default();
                let (held, file) = (table(&keeper.model.text), table(&text));
                keeper.model.by_program = list::differences(&held, &file).into_iter().collect();
            }
            keeper.model.following = kept
                .look_every
                .map(|every| Following::from(&start, &keeper.model.text, every));
        }

        // Read through a mutating handler, so the answer includes every
        // change that was applied before it.
        keeper.mutate_on::<ReadSettings>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let settings = Settings {
                revision: actor.model.revision,
                file: actor.model.file.clone(),
                entries: actor.model.entries.clone(),
            };
            Reply::pending(async move { reply.send(settings).await })
        });
        keeper.mutate_on::<ReadConfig>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let now = ConfigNow {
                config: Arc::new(actor.model.in_force().expanded()),
                file: actor.model.file.clone(),
            };
            Reply::pending(async move { reply.send(now).await })
        });
        // The list is made from what the keeper holds now and the file as
        // it is read now. A read-only handler: the keeper goes on with
        // other reads while the file is fetched.
        keeper.act_on::<ListSettings>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let view = actor.model.view();
            Reply::pending(async move {
                let file = view.file().await;
                reply
                    .send(view.list(file.as_ref().and_then(|file| file.as_ref().ok())))
                    .await;
            })
        });
        keeper.act_on::<CompareWithFile>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let view = actor.model.view();
            Reply::pending(async move {
                let differences = match view.file().await {
                    None => FileDifferences {
                        keys: Vec::new(),
                        unreadable: None,
                    },
                    Some(Err(why)) => FileDifferences {
                        keys: Vec::new(),
                        unreadable: Some(why),
                    },
                    Some(Ok(file)) => FileDifferences {
                        keys: list::differences(&view.held(), &file),
                        unreadable: None,
                    },
                };
                reply.send(differences).await;
            })
        });
        keeper.act_on::<ModelSettings>(|actor, ctx| {
            let asker = ctx.reply_envelope();
            let ModelSettings { entry, model } = ctx.message().clone();
            let own = actor.model.of_model(&entry, &model).unwrap_or_default();
            let name = model_name(&entry, &model);
            Reply::pending(async move { asker.send(ModelSettingsAre { name, own }).await })
        });
        keeper.mutate_on_sync::<ModelTaken>(|actor, ctx| actor.model.take_model(ctx.message()));
        keeper.mutate_on::<Join>(|actor, ctx| {
            let Join { broker, kept } = ctx.message().clone();
            let asker = ctx.reply_envelope();
            join(actor, broker, &kept, asker)
        });
        keeper.mutate_on_sync::<Leave>(|actor, ctx| {
            let gone = &ctx.message().broker;
            actor.model.beside.retain(|broker| broker != gone);
        });
        keeper.mutate_on::<ChangeSettings>(|actor, ctx| {
            actor.model.waiting.push_back(Waiting {
                change: ctx.message().clone(),
                asker: ctx.reply_envelope(),
                confirmed: None,
                still: None,
                ends: Ends::No,
            });
            take_next(actor)
        });
        keeper.mutate_on::<ChangeIfStill>(|actor, ctx| {
            let asked = ctx.message().clone();
            actor.model.waiting.push_back(Waiting {
                change: ChangeSettings {
                    changes: vec![asked.change],
                    keep: asked.keep,
                    by: asked.by,
                },
                asker: ctx.reply_envelope(),
                confirmed: None,
                still: Some(asked.was),
                ends: Ends::No,
            });
            take_next(actor)
        });
        keeper.mutate_on::<EndForThisRun>(|actor, ctx| {
            let EndForThisRun { key, by } = ctx.message().clone();
            let asker = ctx.reply_envelope();
            actor
                .model
                .waiting
                .push_back(Waiting::to_end(key, by, Ends::ByTheRules, asker));
            take_next(actor)
        });
        keeper.mutate_on::<EndWithItsChat>(|actor, ctx| {
            let key = ctx.message().key.clone();
            let asker = ctx.reply_envelope();
            actor.model.waiting.push_back(Waiting::to_end(
                key,
                Caller::Program,
                Ends::WithItsChat,
                asker,
            ));
            take_next(actor)
        });
        keeper.mutate_on::<ConfirmChange>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let confirm = ctx.message();
            let refused = |why: &str| SettingsOutcome::Refused {
                why: why.to_string(),
            };
            match actor.model.held.take() {
                Some(held) if held.ticket == confirm.ticket => {
                    if held.word.as_str() != confirm.word.trim() {
                        let outcome = refused("That is not the word. Nothing was changed.");
                        return answer(reply, outcome);
                    }
                    actor.model.waiting.push_back(Waiting {
                        change: held.change,
                        asker: reply,
                        confirmed: Some(held.judged),
                        still: None,
                        ends: held.ends,
                    });
                    take_next(actor)
                }
                other => {
                    actor.model.held = other;
                    let outcome = refused("That change is no longer waiting. Nothing was changed.");
                    answer(reply, outcome)
                }
            }
        });
        keeper.mutate_on_sync::<WithdrawChange>(|actor, ctx| {
            let waiting = actor.model.held.as_ref().map(|held| &held.ticket);
            if waiting == Some(&ctx.message().ticket) {
                actor.model.held = None;
            }
        });
        keeper.mutate_on::<Written>(|actor, ctx| {
            let Some(writing) = actor.model.writing.take() else {
                return Reply::ready();
            };
            let done = match &ctx.message().result {
                WriteResult::Hold { loosens, judged } => hold(
                    actor,
                    writing.change,
                    writing.asker,
                    loosens.clone(),
                    judged.clone(),
                    Ends::No,
                ),
                WriteResult::Done(note) => {
                    actor.model.wrote(&writing.change);
                    let announced = actor.model.apply(&writing.change, writing.after);
                    made(actor, writing.asker, note.clone(), announced)
                }
                WriteResult::Failed(why) => answer(
                    writing.asker,
                    SettingsOutcome::Refused {
                        why: format!("{why} Nothing was changed."),
                    },
                ),
            };
            // Whatever waited behind this write is next.
            let next = take_next(actor);
            Reply::pending(async move {
                done.await;
                next.await;
            })
        });
        keeper.mutate_on::<Taken>(|actor, ctx| {
            let revision = ctx.message().revision;
            let Some(taking) = actor
                .model
                .taking
                .take_if(|taking| taking.revision == revision)
            else {
                return Reply::ready();
            };
            let told = tell(Listeners::of(actor), taking);
            // Whatever waited behind this change is next.
            let next = take_next(actor);
            Reply::pending(async move {
                told.await;
                next.await;
            })
        });
        // The next look is asked for when the last one has been weighed,
        // so a slow disk never has two of them.
        keeper.mutate_on_sync::<LookDue>(|actor, _| {
            let model = &actor.model;
            let (Some(following), Some(path)) = (&model.following, model.reads.clone()) else {
                return;
            };
            let known = following.stamp();
            let keeper = actor.handle().clone();
            actor.handle().tracker().spawn(async move {
                let glance = reload::look(&path, known).await;
                keeper.send(Looked(glance)).await;
            });
        });
        keeper.mutate_on::<Looked>(|actor, ctx| {
            let every = actor.model.following.as_ref().map(|one| one.every);
            if let Some(every) = every {
                let _ = actor.handle().send_after(LookDue, every);
            }
            let Some(news) = actor.model.weigh(&ctx.message().0) else {
                return Reply::ready();
            };
            let listeners = Listeners::of(actor);
            match news {
                Ok(FromFile {
                    announced: Some(announced),
                    read,
                    tell,
                }) => hand_over(actor, announced, |_| Then::Tell { read, tell }),
                Ok(FromFile { read, tell, .. }) => Reply::pending(async move {
                    tell_of_file(&listeners, read, tell).await;
                }),
                Err(invalid) => Reply::pending(async move { listeners.hear(invalid).await }),
            }
        });
        let every = keeper.model.following.as_ref().map(|one| one.every);
        let keeper = keeper.start().await;
        if let Some(every) = every {
            let _ = keeper.send_after(LookDue, every);
        }
        keeper
    }

    /// Adds a change this keeper wrote to what it knows of the file, so
    /// that it is not news. What someone else changed meanwhile still is.
    fn wrote(&mut self, change: &ChangeSettings) {
        let Some(following) = &mut self.following else {
            return;
        };
        let edits: Vec<Edit> = change
            .changes
            .iter()
            .flat_map(SettingChange::edits)
            .collect();
        let after = config_file::edited(&following.known, &edits).and_then(|text| scrubbed(&text));
        following.wrote(after.ok());
    }

    /// Weighs a look at the file. `None` where there is nothing to tell.
    fn weigh(&mut self, glance: &Glance) -> Option<Result<FromFile, ConfigFileInvalid>> {
        // The file is being written by this keeper. Whether the look came
        // before or after is not known, so it says nothing. While a change
        // is being taken, another waits, also one from the file.
        if self.writing.is_some() || self.taking.is_some() {
            return None;
        }
        let path = self.reads.clone()?;
        let told = self
            .following
            .as_mut()?
            .news(glance, &path)?
            .and_then(|text| self.follow(&text));
        match told {
            Ok(None) => None,
            Ok(Some(from_file)) => {
                tracing::info!(
                    file = %path.display(),
                    taken = from_file.read.told.taken.len(),
                    next_start = from_file.read.told.next_start.len(),
                    held = from_file.read.told.held.len(),
                    "the configuration file was changed from outside"
                );
                Some(Ok(from_file))
            }
            Err(why) => {
                tracing::warn!(%why, "the configuration file cannot be used, nothing changed");
                if let Some(following) = &mut self.following {
                    following.unusable = true;
                }
                Some(Err(ConfigFileInvalid { file: path, why }))
            }
        }
    }

    /// Takes from the file, which says `now`, what may change while the
    /// runtime runs and loosens nothing. The error says why the file
    /// cannot be used, and then nothing of it was.
    fn follow(&mut self, now: &str) -> Result<Option<FromFile>, String> {
        let Some(following) = &self.following else {
            return Ok(None);
        };
        let (known, outstanding) = (following.known.clone(), following.outstanding());
        let was_unusable = following.unusable;
        // A budget no runtime starts with is no version to follow.
        self.budget_holds(&known, now)?;
        let table = |text: &str| text.parse::<toml::Table>().unwrap_or_default();
        let (file, held) = (table(now), table(&self.text));
        let edited: BTreeSet<Vec<String>> = list::differences(&table(&known), &file)
            .into_iter()
            .map(as_listed)
            .collect();
        // What an earlier version left waiting is weighed again: it may
        // still wait, or be what the run has by now.
        let settings: BTreeSet<Vec<String>> = edited.union(&outstanding).cloned().collect();

        let (mut taken, mut next_start) = (Vec::new(), Vec::new());
        let mut loosens = Vec::new();
        let mut changes: Vec<SettingChange> = Vec::new();
        for key in settings {
            let own = |keys: &BTreeSet<Vec<String>>| keys.iter().any(|one| one.starts_with(&key));
            // The program gives its own value again at the next start.
            if own(&self.by_program) {
                continue;
            }
            let (has, wants) = (list::lookup(&held, &key), list::lookup(&file, &key));
            let is_so = match (has, wants) {
                (Some(has), Some(wants)) => list::same(has, wants),
                (None, None) => true,
                _ => false,
            };
            if is_so && self.awaits_start(&key) && outstanding.contains(&key) {
                next_start.push(key);
                continue;
            }
            if is_so {
                // Saved elsewhere at the value this run has already.
                self.this_run.retain(|one| !one.starts_with(&key));
                self.before_this_run.retain(|one, _| !one.starts_with(&key));
                continue;
            }
            if own(&self.this_run) || !self.follows(&key) {
                next_start.push(key);
                continue;
            }
            let moves = moves_under(&key, has, wants);
            let edits: Vec<Edit> = moves.iter().flat_map(SettingChange::edits).collect();
            let after = config_file::edited(&self.text, &edits)?;
            let keys: Vec<Vec<String>> = moves.iter().map(|one| one.key.clone()).collect();
            if let Some(found) = loosening::of(&self.text, &after, &keys, &self.capped_by_program) {
                loosens.push(HeldInFile {
                    value: wants.cloned(),
                    key,
                    means: found.means,
                });
            } else {
                taken.push(key);
                changes.extend(moves);
            }
        }

        let mut announced = None;
        if !changes.is_empty() {
            let change = ChangeSettings::saved(changes, Caller::File);
            self.fits_the_list(&change, &self.text, false)?;
            let edits: Vec<Edit> = change
                .changes
                .iter()
                .flat_map(SettingChange::edits)
                .collect();
            let after = scrubbed(&config_file::edited(&self.text, &edits)?)?;
            self.fits_the_list(&change, &after, true)?;
            // The file holds together, but without what was held back or
            // waits for the next start it may not.
            if self.budget_holds(&self.text, &after).is_ok() {
                announced = Some(self.apply(&change, after));
            } else {
                next_start.append(&mut taken);
            }
        }
        let waits: BTreeSet<Vec<String>> = next_start
            .iter()
            .chain(loosens.iter().map(|one| &one.key))
            .cloned()
            .collect();
        let tell = was_unusable
            || !taken.is_empty()
            || waits != outstanding
            || !waits.is_disjoint(&edited);
        if let Some(following) = &mut self.following {
            following.known = now.to_string();
            following.next_start.clone_from(&next_start);
            following.held.clone_from(&loosens);
            following.unusable = false;
        }
        let config = |text: &str| Arc::new(crate::config::from_str(text).unwrap_or_default());
        Ok(Some(FromFile {
            announced,
            tell,
            read: FileRead {
                edited,
                told: ConfigReloaded {
                    revision: self.revision,
                    taken,
                    next_start,
                    held: loosens,
                },
                run: config(&self.text),
                file: config(now),
                written: Arc::new(file),
            },
        }))
    }

    /// What is held of a further model in its own table, when it has one.
    fn of_model(&self, entry: &str, model: &str) -> Option<ModelFileConfig> {
        let mut held = crate::config::from_str(&self.text).ok()?;
        held.providers.remove(entry)?.models.remove(model)
    }

    /// Counts a model that was added while running among the runtime's
    /// providers, with a table of its own, so that its settings are listed
    /// and can be changed.
    ///
    /// An entry that only the program knows has no table to put it in, and
    /// its settings are not listed either.
    fn take_model(&mut self, taken: &ModelTaken) {
        let name = model_name(&taken.entry, &taken.model);
        self.providers.insert(name.clone(), false);
        if self.capped_by_program.contains(&taken.entry) {
            self.capped_by_program.insert(name.clone());
        }
        if taken.on_sign_in {
            self.on_sign_in.insert(name);
        }
        let own = self.of_model(&taken.entry, &taken.model);
        let key = ["providers", &taken.entry, "models", &taken.model];
        // It runs from here on, so it is part of what the runtime runs on
        // as much as of what is held.
        let table = own
            .as_ref()
            .and_then(|own| toml::Value::try_from(own).ok())
            .unwrap_or_else(|| toml::Value::Table(toml::Table::new()));
        let with = |text: &str, table: toml::Value| {
            let known = crate::config::from_str(text)
                .is_ok_and(|config| config.providers.contains_key(&taken.entry));
            known
                .then(|| config_file::edited(text, &[Edit::set(key, table)]))?
                .ok()
        };
        if own.is_none() {
            if let Some(text) = with(&self.text, table.clone()) {
                self.text = text;
            }
        }
        if let Some(text) = with(&self.launched, table) {
            self.launched = text;
        }
    }

    /// Takes in what the runtime that `kept` comes from has and this keeper
    /// does not know: its providers, so that their settings are listed and
    /// can be changed. For everything else, what this keeper holds stands. An
    /// error says why the two cannot go together, and then nothing changed.
    ///
    /// Its approval mode is not taken in, also where this keeper has none. It
    /// was meant for one runtime, and would reach the others from here.
    fn take_in(&mut self, kept: &Kept) -> Result<(), String> {
        let table = |text: &str| text.parse::<toml::Table>().unwrap_or_default();
        let theirs = table(&toml::to_string(&kept.shown).unwrap_or_default());
        let new = providers_lacking(&table(&self.text), &theirs);
        let edits: Vec<Edit> = new
            .iter()
            .map(|(key, value)| Edit::set(key.clone(), value.clone()))
            .collect();
        let with = |text: &str| {
            config_file::edited(text, &edits)
                .map_err(|why| format!("The two configurations do not go together: {why}."))
        };
        let (text, launched) = (with(&self.text)?, with(&self.launched)?);
        let writing = (self.writing.as_ref())
            .map(|writing| with(&writing.after))
            .transpose()?;

        let mut providers = self.providers.clone();
        for (name, priced) in &kept.providers {
            providers.entry(name.clone()).or_insert(*priced);
        }
        let on_sign_in: BTreeSet<String> =
            self.on_sign_in.union(&kept.on_sign_in).cloned().collect();
        if self.caps_live {
            // A cap in dollars may have been set since the books were asked
            // to count them.
            let read = |text: &str| {
                let config = crate::config::from_str(text).unwrap_or_default();
                let services = config.services();
                (config.expanded(), services)
            };
            let (held, services) = read(&self.text);
            let was = uncounted(&held, &services, &self.providers, &self.on_sign_in);
            let (both, services) = read(&text);
            let mut now = uncounted(&both, &services, &providers, &on_sign_in);
            now.retain(|name| !was.contains(name));
            if !now.is_empty() {
                return Err(without_a_price(&now, &services));
            }
        }

        self.providers = providers;
        self.on_sign_in = on_sign_in;
        self.entries = entries(&text);
        self.text = text;
        self.launched = launched;
        if let (Some(writing), Some(after)) = (&mut self.writing, writing) {
            writing.after = after;
        }
        self.capped_by_program
            .extend(kept.capped_by_program.iter().cloned());
        self.caps_live |= kept.caps_live;
        if let Some(mode) = kept.desk_mode {
            self.beside_modes.joined_by(mode);
        }
        self.limits_live = self.limits_live.or(kept.limits_live);
        if !new.is_empty() {
            self.revision += 1;
        }
        // What the file does not say like this is the program's, as it is
        // at the start. What it does say waits for no start any more.
        let file = self.following.as_ref().map(|one| table(&one.known));
        for (key, value) in &new {
            let mut leaves = Vec::new();
            leaves_of(key, value, &mut leaves);
            let held = table(&self.text);
            leaves.retain(|leaf| {
                let filed = file.as_ref().and_then(|file| list::lookup(file, leaf));
                match (filed, list::lookup(&held, leaf)) {
                    (Some(filed), Some(held)) => !list::same(filed, held),
                    _ => true,
                }
            });
            self.by_program.extend(leaves);
            if let Some(following) = &mut self.following {
                following.next_start.retain(|one| !one.starts_with(key));
            }
        }
        Ok(())
    }

    /// The configuration this runtime runs on: what it started with, and
    /// what it holds now of the settings that an actor
    /// [follows](Self::follows). A change to any other is held for the next
    /// start and is in force nowhere yet.
    fn in_force(&self) -> ActonAIConfig {
        let table = |text: &str| text.parse::<toml::Table>().unwrap_or_default();
        let (launched, held) = (table(&self.launched), table(&self.text));
        let edits: Vec<Edit> = list::differences(&launched, &held)
            .into_iter()
            .filter(|key| self.follows(&as_listed(key.clone())))
            .flat_map(|key| {
                let (was, is) = (list::lookup(&launched, &key), list::lookup(&held, &key));
                moves_under(&key, was, is)
            })
            .flat_map(|change| change.edits())
            .collect();
        config_file::edited(&self.launched, &edits)
            .ok()
            .and_then(|text| crate::config::from_str(&text).ok())
            .or_else(|| crate::config::from_str(&self.launched).ok())
            .unwrap_or_default()
    }

    /// Whether what is held of `key` is no more than saved for the next
    /// start: no actor takes it while this runtime runs, and it started
    /// with another value.
    fn awaits_start(&self, key: &[String]) -> bool {
        let table = |text: &str| text.parse::<toml::Table>().unwrap_or_default();
        let (launched, held) = (table(&self.launched), table(&self.text));
        !self.follows(key)
            && match (list::lookup(&launched, key), list::lookup(&held, key)) {
                (Some(was), Some(is)) => !list::same(was, is),
                (None, None) => false,
                _ => true,
            }
    }

    /// Whether an actor of this runtime takes a new value of `key` while
    /// it runs.
    fn follows(&self, key: &[String]) -> bool {
        let limits = self.limits_live;
        // A further model is a provider of the runtime, and its own table
        // is followed as an entry is.
        if let Some((name, [field])) = provider_of(key) {
            return match field.as_str() {
                // Only a price the program did not give, of a provider
                // that was there at the start.
                "pricing" => self.caps_live && self.providers.get(&name) == Some(&false),
                "context_window_tokens" => limits.windows && self.providers.contains_key(&name),
                "temperature" | "reasoning_effort" => {
                    limits.sampling && self.providers.contains_key(&name)
                }
                _ => false,
            };
        }
        let parts: Vec<&str> = key.iter().map(String::as_str).collect();
        match parts.as_slice() {
            ["cli", "approval"] => true,
            ["budget", "total_usd" | "chatgpt_tokens" | "warn_at_percent" | "allow_unpriced"]
            | ["budget", "providers" | "provider_tokens", _] => self.caps_live,
            ["context", "max_tokens" | "reserved_for_response"] => limits.windows,
            ["context", "auto_compact" | "compact_threshold" | "keep_recent_turns"] => {
                limits.summaries
            }
            ["defaults", "max_tool_rounds"] => limits.tool_rounds,
            ["defaults", "max_repeated_rounds"] => limits.repeated_rounds,
            _ => false,
        }
    }

    /// Checks `change` against what the keeper holds and says what it
    /// does next, or why it is refused.
    fn check(&self, change: &ChangeSettings) -> Result<Checked, String> {
        names_who_and_what(change)?;
        // Every check below is made on the keys a change really touches:
        // a table is as many changes as it has keys.
        let held: toml::Table = self.text.parse().unwrap_or_default();
        if let Some(named) = change
            .changes
            .iter()
            .flat_map(set_leaves)
            .find(|key| key.last().is_some_and(|name| is_secret_name(name)))
        {
            return Err(format!(
                "`{}` holds a credential, and a credential is never sent in a message. \
                 Name the environment variable that holds it instead, or write it to the \
                 file yourself.",
                super::written_key(&named)
            ));
        }
        self.is_theirs_to_change(change, &held)?;
        // Numbers and types first, against the list as it stands, so
        // that the refusal says what the setting takes and not what a
        // parser expected.
        self.fits_the_list(change, &self.text, false)?;
        price_is_whole(change, &held)?;
        let edits: Vec<Edit> = change
            .changes
            .iter()
            .flat_map(SettingChange::edits)
            .collect();
        let after = config_file::edited(&self.text, &edits)
            .map_err(|why| format!("The change does not fit the configuration: {why}."))?;
        self.loosens_only_for_a_person(change, &after, &held)?;
        // What is held, listed and announced holds no credential, also
        // when the new value does.
        let after = scrubbed(&after)?;
        self.fits_the_list(change, &after, true)?;
        self.budget_holds(&self.text, &after)?;
        match change.keep {
            KeepSetting::ThisRun => Ok(Checked::Apply { after }),
            KeepSetting::Saved => match &self.save_to {
                Some(file) => Ok(Checked::Write {
                    file: file.clone(),
                    after,
                }),
                None => Err(match &self.reads {
                    Some(file) => format!(
                        "The settings come from {}, which this program only reads. A setting \
                         can be changed for this run.",
                        file.display()
                    ),
                    None => "This runtime was not started from a configuration file, so there is \
                             nowhere to save a setting. It can be changed for this run."
                        .to_string(),
                }),
            },
        }
    }

    /// Refuses the model and the program a key that is a person's to change.
    fn is_theirs_to_change(
        &self,
        change: &ChangeSettings,
        held: &toml::Table,
    ) -> Result<(), String> {
        if change.by == Caller::Person {
            return Ok(());
        }
        let who = match change.by {
            Caller::Model => "the model",
            _ => "a program",
        };
        // A key under a model that is not there would add the model.
        let config = crate::config::from_str(&self.text).unwrap_or_default();
        let adds = |key: &[String]| {
            provider_of(key).is_some_and(|(name, _)| config.place(&name).is_none())
        };
        let theirs: Vec<String> = change
            .changes
            .iter()
            .flat_map(|one| touched(one, held))
            .filter(|key| match change.by {
                Caller::Model => !model_may_propose(key) || adds(key),
                _ => is_the_persons(key),
            })
            .map(|key| format!("`{}`", key.join(".")))
            .collect();
        if !theirs.is_empty() {
            return Err(format!(
                "This is for a person to change, not {who}: {}.",
                theirs.join(", ")
            ));
        }
        Ok(())
    }

    /// Refuses the model and the program a change that loosens something by
    /// its value. `after` is the keeper's text with the change made.
    fn loosens_only_for_a_person(
        &self,
        change: &ChangeSettings,
        after: &str,
        held: &toml::Table,
    ) -> Result<(), String> {
        if change.by == Caller::Person {
            return Ok(());
        }
        self.stays_inside(after, change.by)?;
        // What is left to a program can still loosen by its value.
        let keys: Vec<Vec<String>> = change
            .changes
            .iter()
            .flat_map(|one| touched(one, held))
            .collect();
        if let Some(loosens) = loosening::of(&self.text, after, &keys, &self.capped_by_program) {
            return Err(format!(
                "This is for a person to change, not a program. {}",
                loosens.means.join(" ")
            ));
        }
        Ok(())
    }

    /// Whether the setting `change` names has the value `was`, as the
    /// list gives it.
    fn is_still(&self, change: &ChangeSettings, was: Option<&toml::Value>) -> bool {
        let list = self.view().list(None);
        change.changes.iter().all(|one| {
            let now = list
                .entries
                .iter()
                .find(|entry| entry.key == one.key)
                .and_then(|entry| entry.value.as_ref());
            match (now, was) {
                (Some(now), Some(was)) => list::same(now, was),
                (None, None) => true,
                _ => false,
            }
        })
    }

    /// Refuses a value the list of settings says its setting does not
    /// take: a number out of its range, a word that is not one of the
    /// choices, the wrong type, or any value for a setting that is not
    /// changed here. For every caller, since the list is what a settings
    /// screen offers and the keeper must not take what it would not
    /// offer. The list is read as it would be with the change made, so
    /// that a provider added in the same change can be chosen. A key
    /// the list has no entry for is judged by the configuration's own
    /// parser alone, as before, and so is a key being taken out.
    ///
    /// `text` is the configuration the list is made from. With
    /// `whole` false only what does not depend on the rest of the
    /// change is judged: ranges and types.
    fn fits_the_list(
        &self,
        change: &ChangeSettings,
        text: &str,
        whole: bool,
    ) -> Result<(), String> {
        if change.changes.iter().all(|one| one.value.is_none()) {
            return Ok(());
        }
        let view = View {
            text: text.to_string(),
            ..self.view()
        };
        for entry in view.list(None).entries {
            let depends = matches!(
                entry.kind,
                list::SettingKind::Choice(_) | list::SettingKind::Fixed { .. }
            );
            if depends && !whole {
                continue;
            }
            // The last change to name the key is the one that stands.
            let Some(value) = change.changes.iter().rev().find_map(|one| {
                let value = value_set(one, &entry.key)?;
                // Only a price is a table.
                let price = matches!(entry.kind, list::SettingKind::Price);
                (price || !value.is_table()).then_some(value)
            }) else {
                continue;
            };
            let named = entry.key.join(".");
            match entry.kind.takes(value) {
                Ok(()) => {}
                Err(list::Untaken::Takes(what)) => {
                    return Err(format!(
                        "`{named}` takes {what}, and {value} is not. Nothing was changed."
                    ))
                }
                Err(list::Untaken::Fixed(why)) => {
                    return Err(format!("`{named}` is not changed here. {why}"))
                }
            }
        }
        Ok(())
    }

    /// Refuses a change from the model or the program that points a
    /// path out of the project's folder. The keys themselves were checked
    /// before; this is the part of the project-file rule that goes by a
    /// value. What the configuration already held is not counted.
    fn stays_inside(&self, after: &str, by: Caller) -> Result<(), String> {
        let folder = self.reads.as_deref().map_or_else(
            || PathBuf::from("."),
            crate::config::project_config::folder_of,
        );
        let before = crate::config::project_config::held_in(&self.text, &folder);
        let new: Vec<String> = crate::config::project_config::held_in(after, &folder)
            .into_iter()
            .filter(|held| !before.contains(held))
            .map(|held| format!("`{}` {}", held.key, held.does))
            .collect();
        if new.is_empty() {
            return Ok(());
        }
        let who = match by {
            Caller::Model => "the model",
            _ => "a program",
        };
        Err(format!(
            "This is for a person to change, not {who}: {}.",
            new.join("; ")
        ))
    }

    /// Refuses a change to the budget that no runtime would start with.
    fn budget_holds(&self, before: &str, after: &str) -> Result<(), String> {
        budget_holds(&self.providers, &self.on_sign_in, before, after)
    }

    /// What the list of settings is made from, for a task that reads the
    /// file off the keeper's state.
    fn view(&self) -> View {
        View {
            revision: self.revision,
            text: self.text.clone(),
            reads: self.reads.clone(),
            save_to: self.save_to.clone(),
            this_run: self.this_run.clone(),
            by_program: self.by_program.clone(),
            caps_live: self.caps_live,
            capped_by_program: self.capped_by_program.clone(),
            priced_by_program: self
                .providers
                .iter()
                .filter(|(_, priced)| **priced)
                .map(|(name, _)| name.clone())
                .collect(),
            on_sign_in: !self.on_sign_in.is_empty(),
            limits_live: self.limits_live,
            refuses_by_default: self.refuses_by_default,
        }
    }

    /// Counts `change` as made: the keeper holds `after` from now on.
    fn apply(&mut self, change: &ChangeSettings, after: String) -> Announced {
        let before: toml::Table = self.text.parse().unwrap_or_default();
        // An actor that owns a setting keeps it by the runtime's providers,
        // of which a further model is one.
        let read = |text: &str| crate::config::from_str(text).unwrap_or_default().expanded();
        let (was, now) = (read(&self.text), read(&after));
        self.entries = entries(&after);
        self.text = after;
        self.revision += 1;
        let touched: Vec<Vec<String>> = change
            .changes
            .iter()
            .flat_map(|one| touched(one, &before))
            .collect();
        let mut why = HeldFor::Other;
        if touched.iter().any(|key| *key == APPROVAL) {
            if change.by == Caller::Person && mode_in(&now).is_some() {
                self.beside_modes.set(change.keep);
                why = HeldFor::ModeSet { keep: change.keep };
            } else {
                self.beside_modes.overruled = false;
            }
        }
        let (not_taken, all_taken) = mpsc::channel(1);
        let held = ConfigHeld {
            revision: self.revision,
            before: Arc::new(was),
            after: Arc::new(now),
            why,
            not_taken: NotTaken { _open: not_taken },
        };
        // A value saved is the file's from now on. One kept to this run
        // is the run's own until it is saved or the run ends.
        for key in &touched {
            match change.keep {
                KeepSetting::ThisRun => {
                    if self.this_run.insert(key.clone()) {
                        let was = list::lookup(&before, key).cloned();
                        self.before_this_run.insert(key.clone(), was);
                    }
                }
                KeepSetting::Saved => {
                    self.by_program.remove(key);
                    self.this_run.remove(key);
                    self.before_this_run.remove(key);
                }
            }
        }
        let mut keys: Vec<String> = touched.iter().map(|key| key.join(".")).collect();
        keys.sort_unstable();
        keys.dedup();
        let changed = ConfigChanged {
            revision: self.revision,
            // Each value is read back from what is held, which was
            // scrubbed. A key that is no longer there was taken out.
            changes: keys
                .into_iter()
                .map(|key| {
                    let value = self
                        .entries
                        .binary_search_by(|setting| setting.key.as_str().cmp(&key))
                        .ok()
                        .map(|at| self.entries[at].value.clone());
                    (key, value)
                })
                .collect(),
            keep: change.keep,
            by: change.by,
        };
        Announced {
            held,
            all_taken,
            changed,
            // An edit says itself what waits after it.
            settled: (change.by != Caller::File).then(|| self.settle()).flatten(),
        }
    }

    /// What the setting that `change` names goes back to when what was
    /// changed about it for this run ends. `None` when nothing was. An error
    /// says why it cannot end.
    fn ending(&self, change: &ChangeSettings, ends: Ends) -> Result<Option<Ending>, String> {
        names_who_and_what(change)?;
        let under = as_listed(change.changes[0].key.clone());
        // Outer keys come before the ones in them, and an inner one that
        // was changed first is right about its own value.
        let mut changes: Vec<SettingChange> = self
            .before_this_run
            .iter()
            .filter(|(key, _)| key.starts_with(&under))
            .map(|(key, value)| SettingChange {
                key: key.clone(),
                value: value.clone(),
            })
            .collect();
        if changes.is_empty() {
            return Ok(None);
        }
        let with = |text: &str, changes: &[SettingChange]| {
            let edits: Vec<Edit> = changes.iter().flat_map(SettingChange::edits).collect();
            let after = config_file::edited(text, &edits)
                .map_err(|why| format!("The change cannot end on its own: {why}."))?;
            scrubbed(&after)
        };
        let mut after = with(&self.text, &changes)?;
        // An edit to the file waited for as long as the change stood.
        let following = self.following.as_ref();
        if let Some(following) = following {
            let file: toml::Table = following.known.parse().unwrap_or_default();
            let settings: BTreeSet<Vec<String>> = changes
                .iter()
                .map(|one| as_listed(one.key.clone()))
                .collect();
            for key in settings {
                if self.by_program.iter().any(|own| own.starts_with(&key)) {
                    continue;
                }
                let before: toml::Table = after.parse().unwrap_or_default();
                let value = list::lookup(&file, &key).cloned();
                let filed = SettingChange { key, value };
                let keys = touched(&filed, &before);
                let then = with(&after, std::slice::from_ref(&filed))
                    .ok()
                    .filter(|then| {
                        loosening::of(&after, then, &keys, &self.capped_by_program).is_none()
                    });
                if let Some(then) = then {
                    after = then;
                    changes.push(filed);
                }
            }
        }
        let change = ChangeSettings {
            changes,
            ..change.clone()
        };
        if ends == Ends::ByTheRules {
            let held: toml::Table = self.text.parse().unwrap_or_default();
            self.is_theirs_to_change(&change, &held)?;
            self.loosens_only_for_a_person(&change, &after, &held)?;
            self.budget_holds(&self.text, &after)?;
        }
        Ok(Some(Ending {
            change,
            after,
            judged: Judged {
                revision: self.revision,
                file: following.map(|following| following.known.clone()),
            },
        }))
    }

    /// Counts a change for this run as ended.
    fn end(&mut self, ending: Ending) -> Announced {
        let Ending { change, after, .. } = ending;
        let mut announced = self.apply(&change, after);
        // To go back is not to set a mode for all of the runtimes.
        if change.changes.iter().any(|one| one.key == APPROVAL) {
            announced.held.why = HeldFor::ModeEnded;
            self.beside_modes.overruled = false;
        }
        let ended = |key: &Vec<String>| {
            let mut settings = change.changes.iter();
            settings.any(|one| key.starts_with(&one.key))
        };
        self.this_run.retain(|key| !ended(key));
        self.before_this_run.retain(|key, _| !ended(key));
        announced
    }

    /// What `change` loosens of what the keeper holds, for a person to say
    /// yes to.
    fn loosens(&self, change: &ChangeSettings, after: &str) -> Option<Loosens> {
        if change.by != Caller::Person {
            return None;
        }
        let held: toml::Table = self.text.parse().unwrap_or_default();
        let touches = change.changes.iter().flat_map(|one| touched(one, &held));
        let keys: Vec<Vec<String>> = touches.collect();
        let before = self.with_the_strictest_mode(after, &keys);
        loosening::of(&before, after, &keys, &self.capped_by_program)
    }

    /// The text that a person's change of `keys` to `after` is judged
    /// against. A mode they set is the one of every runtime from then on, so
    /// it is judged against the strictest of them.
    fn with_the_strictest_mode(&self, after: &str, keys: &[Vec<String>]) -> Cow<'_, str> {
        let read = |text: &str| mode_in(&crate::config::from_str(text).unwrap_or_default());
        let stricter = self.beside_modes.in_force().filter(|beside| {
            let shared = read(&self.text).unwrap_or(ApprovalMode::Auto);
            beside.strictness() > shared.strictness()
        });
        match stricter {
            Some(mode) if keys.iter().any(|key| *key == APPROVAL) && read(after).is_some() => {
                let named = Edit::set(APPROVAL, mode.as_str());
                config_file::edited(&self.text, &[named])
                    .map_or(Cow::Borrowed(self.text.as_str()), Cow::Owned)
            }
            _ => Cow::Borrowed(&self.text),
        }
    }

    /// Lets go of what waited from an edit to the file and is in force by
    /// now, and says what is left when there was any.
    fn settle(&mut self) -> Option<ConfigReloaded> {
        let still: BTreeSet<Vec<String>> = self
            .following
            .iter()
            .flat_map(|following| &following.next_start)
            .filter(|key| self.awaits_start(key))
            .cloned()
            .collect();
        let following = self.following.as_mut()?;
        let table = |text: &str| text.parse::<toml::Table>().unwrap_or_default();
        let (file, run) = (table(&following.known), table(&self.text));
        let waits = |key: &Vec<String>| match (list::lookup(&file, key), list::lookup(&run, key)) {
            (Some(wants), Some(has)) => !list::same(wants, has),
            (None, None) => false,
            _ => true,
        };
        let before = following.next_start.len() + following.held.len();
        following
            .next_start
            .retain(|key| still.contains(key) || waits(key));
        following.held.retain(|one| waits(&one.key));
        (following.next_start.len() + following.held.len() < before).then(|| ConfigReloaded {
            revision: self.revision,
            taken: Vec::new(),
            next_start: following.next_start.clone(),
            held: following.held.clone(),
        })
    }
}

/// Refuses a change that names no setting, or the file as who asks.
fn names_who_and_what(change: &ChangeSettings) -> Result<(), String> {
    let named = |one: &SettingChange| !one.key.is_empty();
    if change.changes.is_empty() || !change.changes.iter().all(named) {
        return Err("No setting was named.".to_string());
    }
    if change.by == Caller::File {
        return Err(
            "Only the configuration file itself changes a setting as the file. \
             Name who asks for this."
                .to_string(),
        );
    }
    Ok(())
}

/// Refuses a change that leaves a `[budget]` section no runtime would
/// start with: one that sets no cap or a cap that is no amount, or a cap
/// in dollars over a provider it cannot see, which has no prices and no
/// cap in tokens that counts it. The program's part counts: `running` names the providers
/// it has, with whether it gave each a price, and `on_sign_in` those that
/// use the sign-in. A budget that was already so is not held against a
/// change to something else.
fn budget_holds(
    running: &BTreeMap<String, bool>,
    on_sign_in: &BTreeSet<String>,
    before: &str,
    after_text: &str,
) -> Result<(), String> {
    let read = |text: &str| {
        let config = crate::config::from_str(text).unwrap_or_default();
        let services = config.services();
        (config.expanded(), services)
    };
    let ((before, services_before), (after, services)) = (read(before), read(after_text));
    if let Some(Err(error)) = after
        .budget
        .as_ref()
        .filter(|_| before.budget != after.budget)
        .map(crate::config::BudgetFileConfig::to_budget)
    {
        let sets_a_cap = |budget: &crate::config::BudgetFileConfig| {
            budget.total_usd.is_some()
                || budget.chatgpt_tokens.is_some()
                || !budget.providers.is_empty()
                || !budget.provider_tokens.is_empty()
        };
        let had_one = before.budget.as_ref().is_some_and(sets_a_cap);
        if had_one && !after.budget.as_ref().is_some_and(sets_a_cap) {
            return Err(without_its_last_cap(after_text));
        }
        return Err(format!("The budget would not be one: {error}."));
    }
    let was = uncounted(&before, &services_before, running, on_sign_in);
    let new: Vec<String> = uncounted(&after, &services, running, on_sign_in)
        .into_iter()
        .filter(|name| !was.contains(name))
        .collect();
    if new.is_empty() {
        return Ok(());
    }
    Err(without_a_price(&new, &services))
}

/// The providers whose use the caps of `config` in dollars would not see: it
/// has no price for them and no cap in tokens. `running` holds those that the
/// program has, and whether it gave each a price.
fn uncounted(
    config: &ActonAIConfig,
    services: &BTreeMap<String, String>,
    running: &BTreeMap<String, bool>,
    on_sign_in: &BTreeSet<String>,
) -> Vec<String> {
    let Some(budget) = config.budget.as_ref() else {
        return Vec::new();
    };
    let in_dollars = budget.total_usd.is_some() || !budget.providers.is_empty();
    if !in_dollars || budget.allow_unpriced == Some(true) {
        return Vec::new();
    }
    let signed_in = |name: &str| {
        on_sign_in.contains(name)
            || config
                .providers
                .get(name)
                .is_some_and(|provider| provider.uses_chatgpt_plan())
    };
    let mut names: Vec<String> = config
        .providers
        .keys()
        .chain(running.keys())
        .filter(|name| {
            let priced = running.get(*name) == Some(&true)
                || config
                    .providers
                    .get(*name)
                    .is_some_and(|provider| provider.pricing.is_some());
            !priced
                && !budget.provider_tokens.contains_key(name.as_str())
                && !services
                    .get(*name)
                    .is_some_and(|entry| budget.provider_tokens.contains_key(entry))
                && !(budget.chatgpt_tokens.is_some() && signed_in(name))
        })
        .cloned()
        .collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// Why a cap in dollars does not go with the providers `new`, which have no
/// price.
fn without_a_price(new: &[String], services: &BTreeMap<String, String>) -> String {
    let them = if new.len() == 1 { "it" } else { "them" };
    format!(
        "A cap in dollars is counted with prices, and {} would have none and no cap in \
         tokens, so what is used there would not be counted. Give {them} prices under \
         {}, cap {them} in tokens under [budget.provider_tokens], or with \
         chatgpt_tokens for a ChatGPT plan, or set allow_unpriced under [budget].",
        new.join(" and "),
        match new {
            [one] => price_table(services.get(one).unwrap_or(one), one),
            _ => "[providers.NAME.pricing]".to_string(),
        },
    )
}

/// Why the last cap stays in a `[budget]` section that holds something else.
fn without_its_last_cap(text: &str) -> String {
    let table = text.parse::<toml::Table>().unwrap_or_default();
    let left = table.get("budget").and_then(toml::Value::as_table);
    let left: Vec<String> = left
        .into_iter()
        .flat_map(toml::Table::keys)
        .map(|key| format!("`{key}`"))
        .collect();
    format!(
        "That is the last cap, and [budget] also has {}. Nothing starts with a [budget] \
         section that has no cap. Set another cap first, or delete the whole [budget] section \
         from the configuration file.",
        left.join(" and ")
    )
}

/// What a change that was made is announced with.
struct Announced {
    held: ConfigHeld,
    /// Closes when every actor that owns a setting has taken it.
    all_taken: mpsc::Receiver<()>,
    changed: ConfigChanged,
    /// What still waits of the edits to the file, when the change settled
    /// one of them.
    settled: Option<ConfigReloaded>,
}

/// The configuration the keeper holds after a change, and the one it
/// held before, for the actors of the runtime that own a setting. Sent
/// to them through the broker before [`ConfigChanged`]. Neither holds a
/// credential.
///
/// An actor that owns a value subscribes to this, compares the part of
/// the two that is its own, and takes the new one when it differs. It
/// asks the keeper nothing. The change is announced and answered once every
/// one of them has let go of its `not_taken`: a handler that still has
/// something to send for the change keeps a clone until it is sent.
#[acton_message]
pub(crate) struct ConfigHeld {
    pub(crate) revision: u64,
    pub(crate) before: Arc<ActonAIConfig>,
    pub(crate) after: Arc<ActonAIConfig>,
    pub(crate) why: HeldFor,
    pub(crate) not_taken: NotTaken,
}

/// The key of the approval mode.
const APPROVAL: [&str; 2] = ["cli", "approval"];

/// The approval mode `config` names.
pub(crate) fn mode_in(config: &ActonAIConfig) -> Option<ApprovalMode> {
    config.cli.as_ref().and_then(|cli| cli.approval)
}

/// Why a [`ConfigHeld`] is sent. An actor whose own value may be stricter
/// than the shared one needs to know whether a person decided on the change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeldFor {
    /// A person set the approval mode, maybe to the one it was.
    ModeSet { keep: KeepSetting },
    /// The runtime that hears it goes by these settings from now on.
    Join,
    /// The approval mode that was set for this run ended, maybe for the
    /// same one.
    ModeEnded,
    /// Anything else, which may be a mode that the program set or that an
    /// edit to the file brought.
    Other,
}

/// Has a runtime that works beside the keeper's own go by its settings from
/// now on: it hears of every change, and its providers are listed with the
/// others.
///
/// Answered once the runtime runs on the settings in force. Until then it
/// ran on the ones it was launched with, so ask before anything is sent.
#[acton_message]
pub(crate) struct Join {
    /// The runtime's broker, whose subscribers own its settings.
    pub(crate) broker: BrokerRef,
    /// What it was launched with.
    pub(crate) kept: Arc<Kept>,
}

/// Answers a [`Join`].
#[acton_message]
pub(crate) struct Joined {
    /// Why the runtime can't. Nothing changed then.
    pub(crate) refused: Option<String>,
}

impl Request for Join {
    type Response = Joined;
}

/// The runtime with this broker is shutting down and hears of no change any
/// more.
#[acton_message]
pub(crate) struct Leave {
    pub(crate) broker: BrokerRef,
}

/// The brokers of all runtimes that have the keeper's settings.
struct Listeners(Vec<BrokerRef>);

impl Listeners {
    fn of(actor: &ManagedActor<Started, ConfigKeeper>) -> Self {
        let own = std::iter::once(actor.broker());
        Self(own.chain(&actor.model.beside).cloned().collect())
    }

    /// Broadcasts `news` in each of them. One that was dropped without a
    /// shutdown has nobody left to hear it.
    async fn hear(&self, news: impl ActonMessage + Clone + 'static) {
        for broker in &self.0 {
            crate::tell::while_running(broker, BrokerRequest::new(news.clone())).await;
        }
    }
}

/// Asks the keeper for the configuration in force, for a record of what a
/// turn ran under. Holds no credential.
#[acton_message]
pub(crate) struct ReadConfig;

impl Request for ReadConfig {
    type Response = ConfigNow;
}

/// The configuration in force, with each further model as a provider of its
/// own, and the file it was read from.
#[acton_message]
pub(crate) struct ConfigNow {
    pub(crate) config: Arc<ActonAIConfig>,
    pub(crate) file: Option<PathBuf>,
}

/// Asks what the configuration holds of one further model of a provider.
#[acton_message]
pub(crate) struct ModelSettings {
    pub(crate) entry: String,
    pub(crate) model: String,
}

/// Answers a [`ModelSettings`]: the model's own table, empty when it has
/// none.
#[acton_message]
pub(crate) struct ModelSettingsAre {
    /// The model's name as a provider.
    pub(crate) name: String,
    pub(crate) own: ModelFileConfig,
}

/// Tells the keeper that a further model runs that was not there at the
/// start.
#[acton_message]
pub(crate) struct ModelTaken {
    pub(crate) entry: String,
    pub(crate) model: String,
    /// Whether it uses the ChatGPT sign-in.
    pub(crate) on_sign_in: bool,
}

/// The keeper's state as one answer about the settings needs it.
struct View {
    revision: u64,
    text: String,
    reads: Option<PathBuf>,
    save_to: Option<PathBuf>,
    this_run: BTreeSet<Vec<String>>,
    by_program: BTreeSet<Vec<String>>,
    caps_live: bool,
    /// The providers that a cap of the program's counts in dollars.
    capped_by_program: BTreeSet<String>,
    /// The providers whose price the program set on the builder.
    priced_by_program: BTreeSet<String>,
    /// Whether a provider of the runtime uses the ChatGPT sign-in.
    on_sign_in: bool,
    limits_live: crate::config::list::LimitsLive,
    /// Whether changes are refused where nobody named an approval mode.
    refuses_by_default: bool,
}

/// What the file at `path` says, with its credentials taken out. `None`
/// when there is no file; an error when it cannot be read as a
/// configuration.
async fn read_file(path: Option<&std::path::Path>) -> Option<Result<toml::Table, String>> {
    let path = path?;
    let text = reload::look(path, None).await.text(path)?;
    Some(text.map(|text| text.parse().unwrap_or_default()))
}

/// The setting `key` belongs to, as the list of settings names it: a
/// price is one setting with several keys.
fn as_listed(mut key: Vec<String>) -> Vec<String> {
    if let Some((_, [pricing, inner @ ..])) = provider_of(&key) {
        if pricing == "pricing" {
            let own = key.len() - inner.len();
            key.truncate(own);
        }
    }
    key
}

/// The changes, value by value, that take the setting `key` from what the
/// run `has` to what the file `wants`.
fn moves_under(
    key: &[String],
    has: Option<&toml::Value>,
    wants: Option<&toml::Value>,
) -> Vec<SettingChange> {
    let Some(wants) = wants else {
        return vec![SettingChange::unset(key.iter().cloned())];
    };
    let mut keys = Vec::new();
    leaves_of(key, wants, &mut keys);
    if let Some(has) = has {
        leaves_of(key, has, &mut keys);
    }
    keys.sort_unstable();
    keys.dedup();
    let at = |from: Option<&toml::Value>, leaf: &[String]| {
        let mut at = from?;
        for name in &leaf[key.len()..] {
            at = at.as_table()?.get(name)?;
        }
        Some(at.clone())
    };
    keys.into_iter()
        .filter_map(|leaf| {
            let (old, value) = (at(has, &leaf), at(Some(wants), &leaf));
            (old != value).then_some(SettingChange { key: leaf, value })
        })
        .collect()
}

impl View {
    fn held(&self) -> toml::Table {
        self.text.parse().unwrap_or_default()
    }

    async fn file(&self) -> Option<Result<toml::Table, String>> {
        read_file(self.reads.as_deref()).await
    }

    fn list(&self, file: Option<&toml::Table>) -> SettingsList {
        let held = self.held();
        let config = crate::config::from_str(&self.text).unwrap_or_default();
        let is_set = |name: &str| std::env::var(name).is_ok_and(|value| !value.is_empty());
        SettingsList {
            revision: self.revision,
            file_exists: self.save_to.as_deref().is_some_and(std::path::Path::exists),
            file: self.save_to.clone(),
            only_read: self.reads.clone().filter(|_| self.save_to.is_none()),
            entries: list::listed(&Facts {
                config: &config,
                held: &held,
                file,
                this_run: &self.this_run,
                by_program: &self.by_program,
                caps_live: self.caps_live,
                capped_by_program: &self.capped_by_program,
                priced_by_program: &self.priced_by_program,
                on_sign_in: self.on_sign_in,
                limits_live: self.limits_live,
                refuses_by_default: self.refuses_by_default,
                is_set: &is_set,
            }),
        }
    }
}

/// `text` as the keeper may hold it: read as a configuration, its
/// credentials taken out, and written as TOML again.
fn scrubbed(text: &str) -> Result<String, String> {
    let config = crate::config::from_str(text)
        .map_err(|why| format!("The change does not fit the configuration: {why}."))?;
    toml::to_string(&crate::config::scrub::scrub_secrets(config))
        .map_err(|why| format!("The changed configuration could not be written down: {why}."))
}

/// The keys under `key` that `value` holds: one for each value that is
/// not a table, and the key itself for an empty table.
fn leaves_of(key: &[String], value: &toml::Value, found: &mut Vec<Vec<String>>) {
    match value {
        toml::Value::Table(table) if !table.is_empty() => {
            for (name, inner) in table {
                let mut under = key.to_vec();
                under.push(name.clone());
                leaves_of(&under, inner, found);
            }
        }
        _ => found.push(key.to_vec()),
    }
}

/// The value `change` gives `key`, when it gives one: its own, or one
/// inside the table it sets.
fn value_set<'a>(change: &'a SettingChange, key: &[String]) -> Option<&'a toml::Value> {
    let under = key.strip_prefix(change.key.as_slice())?;
    let mut at = change.value.as_ref()?;
    for name in under {
        at = at.as_table()?.get(name)?;
    }
    Some(at)
}

/// Refuses one half of a provider's price where the other is not held: a
/// provider with only one of them has no price at all, and a zero for the
/// other would count what it costs as nothing.
fn price_is_whole(change: &ChangeSettings, held: &toml::Table) -> Result<(), String> {
    let set: Vec<Vec<String>> = change.changes.iter().flat_map(set_leaves).collect();
    for key in &set {
        let Some((name, [pricing, field])) = provider_of(key) else {
            continue;
        };
        let other = match field.as_str() {
            list::INPUT_PRICE => list::OUTPUT_PRICE,
            list::OUTPUT_PRICE => list::INPUT_PRICE,
            _ => continue,
        };
        let mut beside = key.clone();
        beside.pop();
        beside.push(other.to_string());
        let other = beside;
        if pricing == "pricing" && !set.contains(&other) && list::lookup(held, &other).is_none() {
            return Err(format!(
                "{} has no price yet, and a price has two parts. Give both at once: what a \
                 million tokens of input cost, and what a million tokens of output cost.",
                super::loosening_words::told(&name)
            ));
        }
    }
    Ok(())
}

/// The keys a change gives a value to.
fn set_leaves(change: &SettingChange) -> Vec<Vec<String>> {
    let mut found = Vec::new();
    if let Some(value) = &change.value {
        leaves_of(&change.key, value, &mut found);
    }
    found
}

/// Every key a change touches: the ones it gives a value to, and the
/// ones `held` has under its key, which it replaces or takes out. The
/// key itself is always among them, except for a section that is given a
/// table: only the keys in that table change.
fn touched(change: &SettingChange, held: &toml::Table) -> Vec<Vec<String>> {
    let mut found = set_leaves(change);
    if matches!(&change.value, Some(toml::Value::Table(table)) if !table.is_empty())
        && is_section(&change.key)
    {
        return found;
    }
    let mut at: Option<&toml::Value> = None;
    let mut table = Some(held);
    for name in &change.key {
        at = table.and_then(|table| table.get(name));
        table = at.and_then(toml::Value::as_table);
    }
    if let Some(there) = at {
        leaves_of(&change.key, there, &mut found);
    }
    found.push(change.key.clone());
    found.sort_unstable();
    found.dedup();
    found
}

/// The keys a model may ask to have changed, and no others: how hard it
/// thinks and how freely it samples, for a provider that is configured.
///
/// The list is short on purpose and grows key by key. Everything else is
/// refused for [`Caller::Model`], whatever the tool that asked looks
/// like: what holds the model back, what decides where a conversation is
/// sent, what its work costs and how it is counted. A front end that
/// lets a model propose a change puts the proposal to a person first;
/// this list is what stands when it does not.
pub(crate) fn model_may_propose(key: &[String]) -> bool {
    let of_a_provider = matches!(
        provider_of(key),
        Some((_, [field])) if matches!(field.as_str(), "reasoning_effort" | "temperature")
    );
    of_a_provider && !is_the_persons(key) && !measures_the_model(key)
}

/// Whether `key` decides how the model's own work is counted or what is
/// kept of it. No value of such a key loosens a rule, so a program may
/// change it. The model may not: lower prices stretch a cap in dollars,
/// counting turned off stops the count, and the records are what a
/// person reads afterwards to see what it did. The kept files are what
/// the person undoes it with.
fn measures_the_model(key: &[String]) -> bool {
    if matches!(provider_of(key), Some((_, [field, ..])) if field == "pricing") {
        return true;
    }
    let parts: Vec<&str> = key.iter().map(String::as_str).collect();
    matches!(
        parts.as_slice(),
        ["defaults", "usage_tracking"]
            | ["cli", "record" | "record_chat" | "record_chat_max_mb"]
            | ["cli", "keep_changes" | "keep_changes_max_mb"]
            | ["persistence", "db_path" | "memory_path"]
    )
}

/// Whether `key` is one that only a person changes, set or taken out.
///
/// The sections that hold the model back are closed whole, and so is
/// what decides where a conversation is sent. Beyond those, the rule for
/// a project's own file is asked: a key it judges by its value or does
/// not know at all is the person's. A section's own name, such as
/// `providers.local`, is not a key the rule lists; it is the person's
/// only when what is under it is, which the keys under it say.
fn is_the_persons(key: &[String]) -> bool {
    use crate::config::project_config::{class_of, looser_of, Class, Looser};

    // Whatever a person has to give a word for, nobody else changes. A
    // price is judged by its value: see `ConfigKeeper::check`.
    if !is_section(key) && !matches!(looser_of(key), Looser::Never | Looser::Cheaper) {
        return true;
    }

    let parts: Vec<&str> = key.iter().map(String::as_str).collect();
    match parts.as_slice() {
        ["sandbox" | "tool_policy" | "budget" | "audit", ..]
        | ["cli", "approval"]
        | ["defaults", "max_tool_rounds" | "max_repeated_rounds"]
        | ["default_provider"]
        | ["providers", _, "failover"] => return true,
        _ => {}
    }
    match class_of(key) {
        Some(Class::Judged) => true,
        Some(Class::Free | Class::Inside(_)) => false,
        // Not a key of the configuration. It is one of its sections when
        // some key the rule knows lies under it, and then the keys under
        // it are checked one by one. Anything else is unknown.
        None => !crate::config::project_config::CLASSES
            .iter()
            .any(|(pattern, _, _)| {
                let wanted: Vec<&str> = pattern.split('.').collect();
                wanted.len() > parts.len()
                    && wanted
                        .iter()
                        .zip(&parts)
                        .all(|(wanted, given)| *wanted == "*" || wanted == given)
            }),
    }
}

/// The refusal of a change agreed to from a value the setting has left.
pub(crate) const OUT_OF_DATE: &str = "The setting changed while the person was being asked, \
                                      so what they agreed to is out of date. Nothing changed. \
                                      Look the settings up again before you propose anything.";

/// How often a save starts over because the file changed between being
/// judged and being locked.
const MOVED_TRIES: u8 = 3;

type Doing = std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'static>>;

/// Takes the oldest waiting change, unless one is being written or taken.
/// A change that is refused is answered at once and the one behind it is
/// taken in the same turn.
fn take_next(actor: &mut ManagedActor<Started, ConfigKeeper>) -> Doing {
    let mut done: Vec<Doing> = Vec::new();
    while actor.model.writing.is_none() && actor.model.taking.is_none() {
        let Some(Waiting {
            change,
            asker,
            confirmed,
            still,
            ends,
        }) = actor.model.waiting.pop_front()
        else {
            break;
        };
        if ends != Ends::No {
            done.push(match actor.model.ending(&change, ends) {
                Err(why) => answer(asker, SettingsOutcome::Refused { why }),
                Ok(None) => {
                    let revision = actor.model.revision;
                    let note = None;
                    answer(asker, SettingsOutcome::Changed { revision, note })
                }
                Ok(Some(ending)) => {
                    let has_its_word = confirmed.as_ref() == Some(&ending.judged);
                    let loosens = actor.model.loosens(&ending.change, &ending.after);
                    if let Some(loosens) = loosens.filter(|_| !has_its_word) {
                        // It is looked up again once the word is there.
                        hold(actor, change, asker, loosens, ending.judged, ends)
                    } else {
                        let announced = actor.model.end(ending);
                        made(actor, asker, None, announced)
                    }
                }
            });
            continue;
        }
        if still.is_some_and(|was| !actor.model.is_still(&change, was.as_ref())) {
            let why = OUT_OF_DATE.to_string();
            done.push(answer(asker, SettingsOutcome::Refused { why }));
            continue;
        }
        // A person's change is judged for what it loosens, against what
        // the keeper holds. One that is saved is judged against the file
        // too, off the mailbox, with the write.
        let judge = |after: &str| actor.model.loosens(&change, after);
        match actor.model.check(&change) {
            Err(why) => done.push(answer(asker, SettingsOutcome::Refused { why })),
            Ok(Checked::Apply { after }) => {
                let judged = Judged {
                    revision: actor.model.revision,
                    file: None,
                };
                if let Some(loosens) = judge(&after).filter(|_| confirmed.as_ref() != Some(&judged))
                {
                    done.push(hold(actor, change, asker, loosens, judged, ends));
                    continue;
                }
                let announced = actor.model.apply(&change, after);
                done.push(made(actor, asker, None, announced));
            }
            Ok(Checked::Write { file, after }) => {
                let edits: Vec<Edit> = change
                    .changes
                    .iter()
                    .flat_map(SettingChange::edits)
                    .collect();
                let records = actor.model.records.clone().unwrap_or_default();
                let in_force = judge(&after);
                let person = change.by == Caller::Person;
                let changes = change.changes.clone();
                let capped = actor.model.capped_by_program.clone();
                let revision = actor.model.revision;
                actor.model.writing = Some(Writing {
                    change,
                    after,
                    asker,
                });
                // The write waits its turn behind another process for a
                // few seconds at most. It runs off the mailbox, tied to
                // the keeper's stop, and comes back as a message, so the
                // keeper goes on answering reads meanwhile.
                let keeper = actor.handle().clone();
                actor.handle().tracker().spawn(async move {
                    let mut tries = 0;
                    let result = loop {
                        // What the file holds is what every later run
                        // starts with, whatever this one is on: a saved
                        // change is judged against it as well.
                        let text = tokio::fs::read_to_string(&file).await.ok();
                        let in_file = text.as_deref().filter(|_| person).and_then(|text| {
                            let after = config_file::edited(text, &edits).ok()?;
                            let held: toml::Table = text.parse().ok()?;
                            let keys: Vec<Vec<String>> =
                                changes.iter().flat_map(|one| touched(one, &held)).collect();
                            loosening::of(text, &after, &keys, &capped)
                        });
                        let judged = Judged {
                            revision,
                            file: text,
                        };
                        if let Some(loosens) = Loosens::both(in_force.clone(), in_file)
                            .filter(|_| confirmed.as_ref() != Some(&judged))
                        {
                            break WriteResult::Hold { loosens, judged };
                        }
                        // Written only if the file, read again under its
                        // lock, is the text that was judged. Otherwise
                        // someone changed it in between, and it is judged
                        // again as it is now.
                        let read = Some(judged.file.as_deref());
                        match config_file::apply_to(&records, &file, &edits, read).await {
                            Ok(Saved::Done(note)) => break WriteResult::Done(note),
                            Ok(Saved::Moved) if tries < MOVED_TRIES => tries += 1,
                            Ok(Saved::Moved) => {
                                break WriteResult::Failed(format!(
                                    "{} kept changing while this was being saved.",
                                    file.display()
                                ))
                            }
                            Err(error) => break WriteResult::Failed(error.to_string()),
                        }
                    };
                    keeper.send(Written { result }).await;
                });
            }
        }
    }
    Box::pin(async move {
        for one in done {
            one.await;
        }
    })
}

/// Holds a person's change until its word arrives, and tells them the
/// word and what the change means. A change held before is dropped: the
/// person moved on.
fn hold(
    actor: &mut ManagedActor<Started, ConfigKeeper>,
    change: ChangeSettings,
    asker: OutboundEnvelope,
    loosens: Loosens,
    judged: Judged,
    ends: Ends,
) -> Doing {
    let ticket = SettingsTicket::new();
    actor.model.held = Some(HeldChange {
        ticket: ticket.clone(),
        word: loosens.word.clone().into(),
        change,
        judged,
        ends,
    });
    let outcome = SettingsOutcome::Held {
        ticket,
        word: loosens.word,
        means: loosens.means,
    };
    answer(asker, outcome)
}

/// Answers a change that was not made.
fn answer(asker: OutboundEnvelope, outcome: SettingsOutcome) -> Doing {
    Box::pin(async move { asker.send(outcome).await })
}

/// Answers a change that was made, once it is in use.
fn made(
    actor: &mut ManagedActor<Started, ConfigKeeper>,
    asker: OutboundEnvelope,
    note: Option<String>,
    announced: Announced,
) -> Doing {
    let outcome = SettingsOutcome::Changed {
        revision: announced.changed.revision,
        note,
    };
    hand_over(actor, announced, |settled| Then::Answer {
        settled,
        asker,
        outcome,
    })
}

/// Hands a change to the actors that own a setting. The rest is told when
/// they have all taken it, so that whoever hears of the change can count
/// on it: the next question goes by the new value. They are waited for off
/// the mailbox, and that they are done comes back as a message.
fn hand_over(
    actor: &mut ManagedActor<Started, ConfigKeeper>,
    announced: Announced,
    then: impl FnOnce(Option<ConfigReloaded>) -> Then,
) -> Doing {
    let Announced {
        held,
        all_taken,
        changed,
        settled,
    } = announced;
    let revision = held.revision;
    actor.model.taking = Some(Taking {
        revision,
        changed,
        then: then(settled),
    });
    let keeper = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        until_taken(all_taken, revision).await;
        keeper.send(Taken { revision }).await;
    });
    let listeners = Listeners::of(actor);
    Box::pin(async move { listeners.hear(held).await })
}

/// Waits until every actor that owns a setting has let go of its
/// [`NotTaken`], for as long as they have.
async fn until_taken(mut all_taken: mpsc::Receiver<()>, revision: u64) {
    // Nothing is ever sent: it ends when the last one lets go.
    if tokio::time::timeout(TAKE_LIMIT, all_taken.recv())
        .await
        .is_err()
    {
        tracing::warn!(
            revision,
            "a part of the runtime has not taken a changed setting in time"
        );
    }
}

/// Has the runtime that `broker` belongs to go by the keeper's settings.
///
/// What was changed since its configuration was read reaches it as one
/// change, before any later one, and it is answered once that is in use.
fn join(
    actor: &mut ManagedActor<Started, ConfigKeeper>,
    broker: BrokerRef,
    kept: &Kept,
    asker: OutboundEnvelope,
) -> Doing {
    if let Err(why) = actor.model.take_in(kept) {
        let refused = Some(why);
        return Box::pin(async move { asker.send(Joined { refused }).await });
    }
    let before = kept.shown.clone().expanded();
    let after = actor.model.in_force().expanded();
    let revision = actor.model.revision;
    let (not_taken, all_taken) = mpsc::channel(1);
    let held = ConfigHeld {
        revision,
        before: Arc::new(before),
        after: Arc::new(after),
        why: HeldFor::Join,
        not_taken: NotTaken { _open: not_taken },
    };
    actor.model.beside.push(broker.clone());
    actor.handle().tracker().spawn(async move {
        until_taken(all_taken, revision).await;
        asker.send(Joined { refused: None }).await;
    });
    Box::pin(async move { broker.broadcast(held).await })
}

/// The providers that `theirs` has and `held` does not, each with the key it
/// goes under: a whole entry, or a further model of one that both have.
fn providers_lacking(held: &toml::Table, theirs: &toml::Table) -> Vec<(Vec<String>, toml::Value)> {
    fn at<'a>(table: &'a toml::Table, name: &str) -> Option<&'a toml::Table> {
        table.get(name)?.as_table()
    }
    let mut lacking = Vec::new();
    for (entry, table) in at(theirs, "providers").into_iter().flatten() {
        let key = ["providers", entry].map(String::from).to_vec();
        let Some(known) = at(held, "providers").and_then(|held| held.get(entry)) else {
            lacking.push((key, table.clone()));
            continue;
        };
        let models = |entry: &toml::Value| {
            let models = entry.as_table().and_then(|entry| at(entry, "models"));
            models.cloned().unwrap_or_default()
        };
        let known = models(known);
        for (model, own) in models(table) {
            if !known.contains_key(&model) {
                let under = ["models".to_string(), model];
                lacking.push((key.iter().cloned().chain(under).collect(), own));
            }
        }
    }
    lacking
}

/// Announces a change that is in use, and answers whoever asked for it.
fn tell(listeners: Listeners, taking: Taking) -> Doing {
    let Taking { changed, then, .. } = taking;
    Box::pin(async move {
        // Announced before it is answered: whoever asked can then flush
        // the broker and know every listener has heard of the change.
        listeners.hear(changed).await;
        match then {
            Then::Answer {
                settled,
                asker,
                outcome,
            } => {
                if let Some(settled) = settled {
                    listeners.hear(settled).await;
                }
                asker.send(outcome).await;
            }
            Then::Tell { read, tell } => tell_of_file(&listeners, read, tell).await,
        }
    })
}

/// Tells what an edited file says, and the program as well where `tell`.
async fn tell_of_file(listeners: &Listeners, read: FileRead, tell: bool) {
    let told = read.told.clone();
    listeners.hear(read).await;
    if tell {
        listeners.hear(told).await;
    }
}

/// Every key the configuration written as `text` sets, flattened to
/// paths and sorted by them.
fn entries(text: &str) -> Vec<Setting> {
    let Ok(table) = text.parse::<toml::Table>() else {
        return Vec::new();
    };
    let mut found = Vec::new();
    flatten("", &table, &mut found);
    found.sort_by(|a, b| a.key.cmp(&b.key));
    found
}

/// The top-level maps a configuration writes out even when the file never
/// named them.
fn is_always_there(name: &str) -> bool {
    matches!(name, "providers" | "mcp_servers")
}

fn flatten(under: &str, table: &toml::Table, found: &mut Vec<Setting>) {
    for (name, value) in table {
        let key = if under.is_empty() {
            name.clone()
        } else {
            format!("{under}.{name}")
        };
        match value {
            toml::Value::Table(inner) if !inner.is_empty() => flatten(&key, inner, found),
            // The two maps every configuration has, named or not, say
            // nothing when empty.
            toml::Value::Table(_) if under.is_empty() && is_always_there(name) => {}
            // Any other section that is there and empty still says
            // something: `[sandbox]` with nothing under it turns the
            // sandbox's defaults on.
            toml::Value::Table(_) => found.push(Setting {
                key,
                value: "{}".to_string(),
            }),
            other => found.push(Setting {
                key,
                value: other.to_string(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::list::SettingSource;
    use super::*;
    use crate::actor_host::ActorHost;

    const FILE: &str = r#"
default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://someone:hunter2@127.0.0.1:8080/v1"
temperature = 0.2

[providers.claude]
type = "anthropic"
model = "claude-opus-5-6"
api_key = "sk-ant-not-a-real-key"

[budget]
total_usd = 5.0

[tool_policy]
deny = ["bash"]
"#;

    /// The places a credential can hide that are not named for one.
    const ELSEWHERE: &str = r#"
[web_search]
provider = "searxng"
base_url = "https://searcher:hunter3@search.example.com"

[persistence]
db_path = "sessions/chat.db"

[mcp_servers.docs]
url = "https://mcp.example.com/sse"

[mcp_servers.docs.events.changes]
name = "changes"
mode = "webhook"
arguments = { api_key = "hunter4", topic = "docs" }
webhook = { url = "https://hook:hunter5@hooks.example.com/in", listen = "127.0.0.1:9000" }
"#;

    async fn asked(kept: Kept) -> Settings {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let keeper = ConfigKeeper::spawn(&mut runtime, kept).await;
        let settings = keeper.ask(ReadSettings).await.expect("the keeper answers");
        runtime.shutdown_all().await.expect("a clean shutdown");
        settings
    }

    #[tokio::test]
    async fn the_keeper_lists_what_the_configuration_said() {
        let config = crate::config::from_str(FILE).expect("a configuration");
        let file = PathBuf::from("/somewhere/acton-ai.toml");
        let settings = asked(Kept::of(&config, Some(file.clone()))).await;

        assert_eq!(settings.revision, 0);
        assert_eq!(settings.file, Some(file));
        assert_eq!(settings.get("default_provider"), Some("\"local\""));
        assert_eq!(settings.get("providers.local.temperature"), Some("0.2"));
        assert_eq!(settings.get("budget.total_usd"), Some("5.0"));
        assert_eq!(settings.get("tool_policy.deny"), Some("[\"bash\"]"));
        assert_eq!(settings.get("providers.local.top_p"), None, "not set");
        let keys: Vec<&str> = settings
            .entries
            .iter()
            .map(|one| one.key.as_str())
            .collect();
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        assert_eq!(keys, sorted, "`get` searches a sorted list");
    }

    #[tokio::test]
    async fn the_keeper_holds_no_credential() {
        let config =
            crate::config::from_str(&format!("{FILE}{ELSEWHERE}")).expect("a configuration");
        let settings = asked(Kept::of(&config, None)).await;

        let all = format!("{settings:?}");
        assert!(!all.contains("sk-ant-not-a-real-key"), "{all}");
        assert!(!all.contains("hunter2"), "{all}");
        // Nor the ones in an address or a free-form value elsewhere.
        for secret in ["hunter3", "hunter4", "hunter5"] {
            assert!(!all.contains(secret), "{secret} in {all}");
        }
        // What is no credential stays as it was written.
        assert_eq!(
            settings.get("persistence.db_path"),
            Some("\"sessions/chat.db\"")
        );
        assert_eq!(
            settings.get("mcp_servers.docs.events.changes.arguments.topic"),
            Some("\"docs\"")
        );
        assert!(
            settings
                .get("web_search.base_url")
                .is_some_and(|address| address.contains("search.example.com")),
            "{all}"
        );
        // That a key is set is still said.
        assert_eq!(
            settings.get("providers.claude.api_key"),
            Some("\"[redacted]\"")
        );
        assert_eq!(settings.file, None);
    }

    /// A runtime answers for the file it was launched from, and a program
    /// that loaded the file itself can say which it was.
    #[tokio::test]
    async fn a_runtime_says_which_file_it_runs_on() {
        let folder = tempfile::tempdir().expect("a folder");
        let path = folder.path().join("team.toml");
        let text = FILE
            .replace("8080", "1")
            .replace("total_usd = 5.0", "total_usd = 5.0\nallow_unpriced = true");
        std::fs::write(&path, text).expect("written");

        let runtime = crate::facade::ActonAI::builder()
            .app_name("settings-read")
            .from_config_file(&path)
            .expect("a configuration")
            .launch()
            .await
            .expect("the runtime starts");
        let settings = runtime.settings().await.expect("settings");
        runtime.shutdown().await.expect("a clean shutdown");

        assert_eq!(settings.file.as_deref(), Some(path.as_path()));
        assert_eq!(settings.get("providers.local.model"), Some("\"gemma\""));
        assert!(!format!("{settings:?}").contains("sk-ant-not-a-real-key"));

        let config = crate::config::from_path(&path).expect("a configuration");
        let runtime = crate::facade::ActonAI::builder()
            .app_name("settings-read-applied")
            .config_file(&path)
            .apply_config(config)
            .expect("a configuration")
            .launch()
            .await
            .expect("the runtime starts");
        let settings = runtime.settings().await.expect("settings");
        runtime.shutdown().await.expect("a clean shutdown");
        assert_eq!(settings.file.as_deref(), Some(path.as_path()));

        // One that starts on the file of another program says so too.
        let runtime = crate::facade::ActonAI::builder()
            .app_name("settings-only-read")
            .config_file_is_only_read()
            .from_config_file(&path)
            .expect("a configuration")
            .launch()
            .await
            .expect("the runtime starts");
        let list = runtime.list_settings().await.expect("a list");
        assert_eq!((list.file, list.only_read), (None, Some(path)));
        let key = ["providers", "local", "temperature"];
        let warmer = SettingChange::set(key, 0.9);
        let change = ChangeSettings::for_this_run([warmer], Caller::Person);
        runtime.change_settings(change).await.expect("answered");
        let ended = runtime.end_for_this_run(key, Caller::Person).await;
        let ended = ended.expect("answered");
        assert!(matches!(
            ended,
            SettingsOutcome::Changed { revision: 2, .. }
        ));
        let settings = runtime.settings().await.expect("settings");
        assert_eq!(settings.get(&key.join(".")), Some("0.2"));
        runtime.shutdown().await.expect("a clean shutdown");
    }

    const COMMENTED: &str = r#"# The team's settings. Ask before changing.
default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"
temperature = 0.7   # warm on purpose
"#;

    /// A keeper on a file in `folder`, with its locks kept there too.
    async fn keeper_on(
        runtime: &mut ActorRuntime,
        folder: &std::path::Path,
        text: &str,
    ) -> (ActorHandle, PathBuf) {
        let file = folder.join("acton-ai.toml");
        std::fs::write(&file, text).expect("written");
        let config = crate::config::from_str(text).expect("a configuration");
        let kept = Kept {
            records: Some(ConfigRecords::kept_in(&folder.join("records"))),
            ..Kept::of(&config, Some(file.clone()))
        };
        (ConfigKeeper::spawn(runtime, kept).await, file)
    }

    /// Asks for a change that loosens something and types its word, as
    /// a person at a front end would.
    async fn with_its_word(keeper: &ActorHandle, change: ChangeSettings) -> SettingsOutcome {
        let held = keeper.ask(change).await.expect("answered");
        let SettingsOutcome::Held { ticket, word, .. } = held else {
            panic!("a change that loosens is held: {held:?}");
        };
        keeper
            .ask(ConfirmChange { ticket, word })
            .await
            .expect("answered")
    }

    /// Every change the listener has heard announced so far.
    async fn heard(runtime: &ActorRuntime, listener: &ActorHandle) -> Vec<ConfigChanged> {
        runtime
            .broker()
            .ask(FlushBroadcasts)
            .await
            .expect("flushed");
        let HeardSoFar(heard) = listener.ask(Heard).await.expect("answered");
        heard
    }

    fn looser(keep: KeepSetting) -> ChangeSettings {
        ChangeSettings {
            changes: vec![SettingChange::set(["cli", "approval"], "auto")],
            keep,
            by: Caller::Person,
        }
    }

    /// A person's change that loosens something is not made when it is
    /// asked for. The keeper names a word and what the change means,
    /// changes nothing, and makes the change when the word arrives with
    /// its ticket. Another word, another ticket or a withdrawn change
    /// makes nothing.
    #[tokio::test]
    async fn a_change_that_loosens_waits_for_the_persons_word() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let listener = listener(&mut runtime).await;
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), COMMENTED).await;

        let held = keeper
            .ask(looser(KeepSetting::Saved))
            .await
            .expect("answered");
        let SettingsOutcome::Held {
            ticket,
            word,
            means,
        } = held
        else {
            panic!("approving everything is held: {held:?}");
        };
        assert_eq!(word, "auto");
        assert!(
            means[0].contains("tools run without asking you first"),
            "{means:?}"
        );
        assert_eq!(std::fs::read_to_string(&file).expect("read"), COMMENTED);
        let settings = keeper.ask(ReadSettings).await.expect("answered");
        assert_eq!(settings.revision, 0);
        assert!(heard(&runtime, &listener).await.is_empty());

        // Not the word.
        let wrong = keeper
            .ask(ConfirmChange {
                ticket: ticket.clone(),
                word: "yes".to_string(),
            })
            .await
            .expect("answered");
        assert!(
            matches!(&wrong, SettingsOutcome::Refused { why } if why.contains("not the word")),
            "{wrong:?}"
        );
        // And the ticket is spent with it.
        let spent = keeper
            .ask(ConfirmChange {
                ticket,
                word: word.clone(),
            })
            .await
            .expect("answered");
        assert!(
            matches!(&spent, SettingsOutcome::Refused { why } if why.contains("no longer waiting")),
            "{spent:?}"
        );
        assert_eq!(std::fs::read_to_string(&file).expect("read"), COMMENTED);

        // Withdrawn, it cannot be confirmed.
        let held = keeper
            .ask(looser(KeepSetting::Saved))
            .await
            .expect("answered");
        let SettingsOutcome::Held { ticket, word, .. } = held else {
            panic!("held again: {held:?}");
        };
        keeper
            .send(WithdrawChange {
                ticket: ticket.clone(),
            })
            .await;
        let gone = keeper
            .ask(ConfirmChange { ticket, word })
            .await
            .expect("answered");
        assert!(matches!(gone, SettingsOutcome::Refused { .. }), "{gone:?}");

        // With its word it is made, written and announced.
        let made = with_its_word(&keeper, looser(KeepSetting::Saved)).await;
        assert!(matches!(made, SettingsOutcome::Changed { .. }), "{made:?}");
        let written = std::fs::read_to_string(&file).expect("read");
        assert!(written.contains("approval = \"auto\""), "{written}");
        assert_eq!(heard(&runtime, &listener).await.len(), 1);

        // What holds the model back more needs no word.
        let stricter = ChangeSettings::saved(
            [SettingChange::set(["cli", "approval"], "deny")],
            Caller::Person,
        );
        let outcome = keeper.ask(stricter).await.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A saved change replaces what the file holds, which every later
    /// run starts with. This run was started on `auto` over a file that
    /// refuses everything: saving `ask` holds this run back more and
    /// loosens the file, so it waits for its word.
    #[tokio::test]
    async fn a_saved_change_is_judged_against_the_file_too() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let on_auto = format!("{COMMENTED}\n[cli]\napproval = \"auto\"\n");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), &on_auto).await;
        let strict = format!("{COMMENTED}\n[cli]\napproval = \"deny\"\n");
        std::fs::write(&file, &strict).expect("written");
        let ask = |keep| ChangeSettings {
            changes: vec![SettingChange::set(["cli", "approval"], "ask")],
            keep,
            by: Caller::Person,
        };

        let held = keeper.ask(ask(KeepSetting::Saved)).await.expect("answered");
        assert!(
            matches!(&held, SettingsOutcome::Held { word, .. } if word == "ask"),
            "{held:?}"
        );
        assert_eq!(std::fs::read_to_string(&file).expect("read"), strict);

        // For this run alone it only holds back more.
        let here = keeper
            .ask(ask(KeepSetting::ThisRun))
            .await
            .expect("answered");
        assert!(matches!(here, SettingsOutcome::Changed { .. }), "{here:?}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A word is given for a change as it was judged. When the file has
    /// changed since, the word does not carry over: the change is judged
    /// again and held under a new ticket.
    #[tokio::test]
    async fn a_word_counts_only_for_what_the_change_was_judged_against() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), COMMENTED).await;

        let held = keeper
            .ask(looser(KeepSetting::Saved))
            .await
            .expect("answered");
        let SettingsOutcome::Held { ticket, word, .. } = held else {
            panic!("held: {held:?}");
        };
        // Someone edits the file while the question is up.
        let edited = format!("{COMMENTED}\n# edited meanwhile\n");
        std::fs::write(&file, &edited).expect("written");
        let again = keeper
            .ask(ConfirmChange {
                ticket: ticket.clone(),
                word: word.clone(),
            })
            .await
            .expect("answered");
        let SettingsOutcome::Held { ticket: fresh, .. } = &again else {
            panic!("judged again and held: {again:?}");
        };
        assert_ne!(*fresh, ticket);
        assert_eq!(std::fs::read_to_string(&file).expect("read"), edited);

        // The same when the keeper's own settings moved on in between.
        let held = keeper
            .ask(looser(KeepSetting::ThisRun))
            .await
            .expect("answered");
        let SettingsOutcome::Held { ticket, word, .. } = held else {
            panic!("held: {held:?}");
        };
        let outcome = keeper.ask(cooler(Caller::Model)).await.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        let again = keeper
            .ask(ConfirmChange { ticket, word })
            .await
            .expect("answered");
        assert!(matches!(again, SettingsOutcome::Held { .. }), "{again:?}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    const LISTED: &str = r#"default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"
temperature = 0.7

[providers.claude]
type = "anthropic"
model = "claude-opus-5-6"
api_key = "sk-ant-not-a-real-key"

[cli]
approval = "ask"

[budget.provider_tokens]
local = 1000
"#;

    async fn listed(keeper: &ActorHandle) -> SettingsList {
        keeper.ask(ListSettings).await.expect("answered")
    }

    fn entry<'a>(list: &'a SettingsList, key: &str) -> &'a list::SettingEntry {
        list.get(key)
            .unwrap_or_else(|| panic!("{key} is listed: {list:?}"))
    }

    /// The list gives a settings screen each setting with a name, the
    /// value in force, the values it takes and the provider it belongs
    /// to, and no credential.
    #[tokio::test]
    async fn the_list_says_what_a_settings_screen_needs() {
        use list::{SettingKind, SettingSource, SettingWhen};

        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), LISTED).await;
        let list = listed(&keeper).await;

        assert_eq!(list.revision, 0);
        assert_eq!(list.file.as_deref(), Some(file.as_path()));
        assert!(list.file_exists);

        let provider = entry(&list, "default_provider");
        assert_eq!(provider.value, Some("local".into()));
        assert_eq!(provider.source, SettingSource::File);
        assert_eq!(provider.when, SettingWhen::AtOnce);
        assert!(provider.loosens, "a move to a hosted provider is held");
        let SettingKind::Choice(choices) = &provider.kind else {
            panic!("the providers are a choice: {provider:?}");
        };
        let offered: Vec<(&str, &str)> = choices
            .iter()
            .map(|choice| (choice.label.as_str(), choice.note.as_str()))
            .collect();
        assert_eq!(offered, [("claude", "claude-opus-5-6"), ("local", "gemma")]);

        let warm = entry(&list, "providers.local.temperature");
        assert_eq!(warm.value, Some(0.7.into()));
        assert_eq!(warm.shown, "0.7");
        assert_eq!(warm.source, SettingSource::File);
        assert!(!warm.loosens);
        let of = warm.provider.as_ref().expect("a provider's own");
        assert_eq!((of.name.as_str(), of.in_force), ("local", true));

        let other = entry(&list, "providers.claude.temperature");
        assert_eq!(other.value, None);
        assert_eq!(other.shown, "the provider's own");
        assert_eq!(other.source, SettingSource::Default);
        assert!(!other.provider.as_ref().expect("a provider's own").in_force);
        assert!(matches!(
            &entry(&list, "providers.claude.reasoning_effort").kind,
            SettingKind::Choice(levels)
                if levels.first().is_some_and(|level| level.label == "low")
                    && levels.last().is_some_and(|level| level.label == "max")
        ));

        // A key is said to be set, and where from. It is not in the list.
        let key = entry(&list, "providers.claude.api_key");
        assert_eq!((key.shown.as_str(), &key.value), ("set", &None));
        assert_eq!(key.source, SettingSource::File);
        assert!(matches!(key.kind, SettingKind::Fixed { .. }));
        let all = format!("{list:?}");
        assert!(!all.contains("sk-ant-not-a-real-key"), "{all}");
        assert!(!all.contains("redacted"), "{all}");

        let cap = entry(&list, "budget.provider_tokens.local");
        assert_eq!(cap.value, Some(1000.into()));
        assert_eq!(cap.shown, "1,000 tokens");
        assert_eq!(cap.kind, SettingKind::Tokens);
        assert!(cap.loosens);
        assert_eq!(entry(&list, "budget.provider_tokens.claude").value, None);

        // Every setting has one entry, and what a choice offers is what a
        // change takes.
        let mut keys: Vec<&Vec<String>> = list.entries.iter().map(|entry| &entry.key).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), list.entries.len());
        let effort = entry(&list, "providers.local.reasoning_effort");
        let SettingKind::Choice(levels) = &effort.kind else {
            panic!("the levels are a choice: {effort:?}");
        };
        let low = levels
            .iter()
            .find(|level| level.label == "low")
            .expect("offered");
        let change = ChangeSettings::for_this_run(
            [SettingChange::set(effort.key.clone(), low.value.clone())],
            Caller::Program,
        );
        let outcome = keeper.ask(change).await.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        let list = listed(&keeper).await;
        assert_eq!(
            entry(&list, "providers.local.reasoning_effort").shown,
            "low"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// With no flag anywhere, the list still says where each value came
    /// from: the file, a change kept to this run, the program that
    /// started the runtime, or nothing at all. And it says what the next
    /// start will have when that is something else.
    #[tokio::test]
    async fn the_list_names_where_each_value_came_from() {
        use list::SettingSource;

        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _file) = keeper_on(&mut runtime, folder.path(), LISTED).await;
        let warm = ["providers", "local", "temperature"];

        let change = ChangeSettings::for_this_run([SettingChange::set(warm, 0.2)], Caller::Program);
        keeper.ask(change).await.expect("answered");
        let list = listed(&keeper).await;
        let now = entry(&list, "providers.local.temperature");
        assert_eq!(now.source, SettingSource::ThisRun);
        assert_eq!(now.value, Some(0.2.into()));
        let next = now.next.as_ref().expect("the file still says 0.7");
        assert_eq!(next.value, Some(0.7.into()));
        assert_eq!(next.shown, "0.7");
        assert_eq!(next.source, SettingSource::File);

        // A value the file never had goes back to its default.
        let effort = ["providers", "local", "reasoning_effort"];
        let change =
            ChangeSettings::for_this_run([SettingChange::set(effort, "high")], Caller::Program);
        keeper.ask(change).await.expect("answered");
        let list = listed(&keeper).await;
        let now = entry(&list, "providers.local.reasoning_effort");
        assert_eq!(now.source, SettingSource::ThisRun);
        let next = now.next.as_ref().expect("the file names no effort");
        assert_eq!(next.value, None);
        assert_eq!(next.shown, "the model's own");
        assert_eq!(next.source, SettingSource::Default);

        // Saved, it is the file's, and nothing else is coming.
        let change = ChangeSettings::saved([SettingChange::set(warm, 0.3)], Caller::Program);
        keeper.ask(change).await.expect("answered");
        let list = listed(&keeper).await;
        let now = entry(&list, "providers.local.temperature");
        assert_eq!(now.source, SettingSource::File);
        assert_eq!(now.value, Some(0.3.into()));
        assert_eq!(now.next, None);

        // A runtime that was handed a configuration and no file.
        let config = crate::config::from_str(LISTED).expect("a configuration");
        let alone = ConfigKeeper::spawn(&mut runtime, Kept::of(&config, None)).await;
        let list = listed(&alone).await;
        assert_eq!(list.file, None);
        assert!(!list.file_exists);
        let now = entry(&list, "providers.local.temperature");
        assert_eq!(now.source, SettingSource::Host);
        assert_eq!(now.next, None);
        assert_eq!(
            entry(&list, "providers.local.max_tokens").source,
            SettingSource::Default
        );

        // One provider and no default named: it answers because it is
        // the only one.
        let config = crate::config::from_str(SMALL).expect("a configuration");
        let single = ConfigKeeper::spawn(&mut runtime, Kept::of(&config, None)).await;
        let list = listed(&single).await;
        let provider = entry(&list, "default_provider");
        assert_eq!(provider.value, Some("local".into()));
        assert_eq!(
            provider.source,
            SettingSource::Because("the only one".to_string())
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    const SMALL: &str = r#"[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"
"#;

    /// A program may start the runtime on a configuration it changed: a
    /// section taken out, a provider of its own added. What it added is
    /// listed as the program's, and a saved change writes its own key
    /// and nothing the program added.
    #[tokio::test]
    async fn what_the_program_added_is_listed_as_its_own_and_never_written() {
        use list::SettingSource;

        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let file = folder.path().join("acton-ai.toml");
        std::fs::write(&file, LISTED).expect("written");

        let mut config = crate::config::from_str(LISTED).expect("a configuration");
        config.cli = None;
        let added = crate::config::from_str(
            r#"[providers.plan]
type = "openai-compatible"
model = "gpt-plan"
base_url = "http://127.0.0.1:2/v1"
temperature = 1.0
"#,
        )
        .expect("a configuration");
        config.providers.extend(added.providers);
        if let Some(local) = config.providers.get_mut("local") {
            local.temperature = Some(1.5);
        }
        let kept = Kept {
            records: Some(ConfigRecords::kept_in(&folder.path().join("records"))),
            ..Kept::of(&config, Some(file.clone()))
        };
        let keeper = ConfigKeeper::spawn(&mut runtime, kept).await;

        let list = listed(&keeper).await;
        let model = entry(&list, "providers.plan.model");
        assert_eq!(model.source, SettingSource::Host);
        assert_eq!(model.next, None, "the program adds it again");
        // A value the program started with over the file's is its own,
        // and it gives it again at the next start.
        let warm = entry(&list, "providers.local.temperature");
        assert_eq!(warm.value, Some(1.5.into()));
        assert_eq!(warm.source, SettingSource::Host);
        assert_eq!(warm.next, None);
        // What the program took out is still coming from the file.
        let approval = entry(&list, "cli.approval");
        assert_eq!(approval.source, SettingSource::Default);
        let next = approval.next.as_ref().expect("the file says ask");
        assert_eq!(next.value, Some("ask".into()));
        assert_eq!(next.source, SettingSource::File);

        let outcome = keeper.ask(cooler(Caller::Person)).await.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        let written = std::fs::read_to_string(&file).expect("read");
        assert_eq!(
            written,
            LISTED.replace("temperature = 0.7", "temperature = 0.2")
        );

        // Saved, the value is the file's.
        let list = listed(&keeper).await;
        assert_eq!(
            entry(&list, "providers.local.temperature").source,
            SettingSource::File
        );

        // A setting of the provider the file does not hold cannot be
        // saved: the file would name a provider with no type or model.
        // It is refused and the file stays as it was.
        let change = ChangeSettings::saved(
            [SettingChange::set(
                ["providers", "plan", "temperature"],
                0.5,
            )],
            Caller::Person,
        );
        let outcome = keeper.ask(change).await.expect("answered");
        let written = std::fs::read_to_string(&file).expect("read");
        assert!(
            matches!(outcome, SettingsOutcome::Refused { .. }),
            "{outcome:?}"
        );
        assert_eq!(
            written,
            LISTED.replace("temperature = 0.7", "temperature = 0.2")
        );
        assert!(!written.contains("gpt-plan"), "{outcome:?}\n{written}");
        assert!(!written.contains("127.0.0.1:2"), "{outcome:?}\n{written}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The file is compared with what is in force when a front end asks.
    #[tokio::test]
    async fn the_file_is_compared_with_what_is_in_force_when_asked() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), LISTED).await;
        let compared = || async { keeper.ask(CompareWithFile).await.expect("answered") };

        let same = compared().await;
        assert_eq!((same.keys.len(), &same.unreadable), (0, &None), "{same:?}");

        // Someone edits the file in an editor.
        let edited = LISTED.replace("temperature = 0.7", "temperature = 0.9\nmax_tokens = 512");
        std::fs::write(&file, edited).expect("written");
        let differs = compared().await;
        let keys: Vec<String> = differs.keys.iter().map(|key| key.join(".")).collect();
        assert_eq!(
            keys,
            ["providers.local.max_tokens", "providers.local.temperature"]
        );
        let list = listed(&keeper).await;
        let next = entry(&list, "providers.local.temperature")
            .next
            .as_ref()
            .expect("the file moved on");
        assert_eq!(next.value, Some(0.9.into()));

        std::fs::write(&file, "default_provider = [").expect("written");
        let broken = compared().await;
        assert!(broken.keys.is_empty(), "{broken:?}");
        let why = broken.unreadable.expect("said why");
        assert!(why.contains("acton-ai.toml"), "{why}");
        assert!(!why.contains("sk-ant"), "{why}");
        // The list is still made, from what is in force.
        let list = listed(&keeper).await;
        assert_eq!(
            entry(&list, "providers.local.temperature").value,
            Some(0.7.into())
        );

        std::fs::remove_file(&file).expect("removed");
        let gone = compared().await;
        assert_eq!((gone.keys.len(), &gone.unreadable), (0, &None), "{gone:?}");
        assert!(!listed(&keeper).await.file_exists);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A budget the next start would refuse is refused when it is asked
    /// for: a cap in dollars over a provider with no prices, and a
    /// `[budget]` section left with no cap in it.
    #[tokio::test]
    async fn a_budget_no_runtime_would_start_with_is_refused() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), LISTED).await;
        let asked = |change: SettingChange| ChangeSettings::saved([change], Caller::Person);

        // No provider in this file has prices; `local` has a token cap.
        let blind = keeper
            .ask(asked(SettingChange::set(["budget", "total_usd"], 5.0)))
            .await
            .expect("answered");
        let SettingsOutcome::Refused { why } = blind else {
            panic!("a cap that cannot see claude is refused: {blind:?}");
        };
        assert!(why.contains("claude would have none"), "{why}");
        assert!(!why.contains("local"), "{why}");

        // The only cap there is, taken out of a section that stays.
        let empty = keeper
            .ask(asked(SettingChange::unset([
                "budget",
                "provider_tokens",
                "local",
            ])))
            .await
            .expect("answered");
        let SettingsOutcome::Held { ticket, word, .. } = empty else {
            panic!("taking a cap away is held first: {empty:?}");
        };
        let confirmed = keeper
            .ask(ConfirmChange { ticket, word })
            .await
            .expect("answered");
        assert!(
            matches!(confirmed, SettingsOutcome::Changed { .. }),
            "with the cap gone the section is gone too: {confirmed:?}"
        );
        let written = std::fs::read_to_string(&file).expect("read");
        assert!(!written.contains("budget"), "{written}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The last cap can't go while the section holds something else, and the
    /// refusal says what is there and what to do about it.
    #[tokio::test]
    async fn the_last_cap_of_a_section_with_other_keys_says_what_to_do() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let text = LISTED.replace(
            "[budget.provider_tokens]",
            "[budget]\nwarn_at_percent = 50\n\n[budget.provider_tokens]",
        );
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), &text).await;
        let change = SettingChange::unset(["budget", "provider_tokens", "local"]);
        let refused = keeper
            .ask(ChangeSettings::saved([change], Caller::Person))
            .await
            .expect("answered");
        let SettingsOutcome::Refused { why } = refused else {
            panic!("no runtime starts with what is left: {refused:?}");
        };
        assert_eq!(
            why,
            "That is the last cap, and [budget] also has `warn_at_percent`. Nothing starts \
             with a [budget] section that has no cap. Set another cap first, or delete the \
             whole [budget] section from the configuration file."
        );
        assert_eq!(std::fs::read_to_string(&file).expect("read"), text);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A ChatGPT plan takes no temperature, so the list says so and a value
    /// that would break the next start is refused.
    #[tokio::test]
    async fn a_plan_takes_no_temperature() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let text = format!("{LISTED}\n[providers.plan]\ntype = \"chatgpt\"\nmodel = \"m\"\n");
        let (keeper, _) = keeper_on(&mut runtime, folder.path(), &text).await;
        let list = listed(&keeper).await;
        assert!(matches!(
            entry(&list, "providers.plan.temperature").kind,
            list::SettingKind::Fixed { .. }
        ));
        let change = SettingChange::set(["providers", "plan", "temperature"], 0.3);
        let refused = keeper
            .ask(ChangeSettings::saved([change], Caller::Person))
            .await
            .expect("answered");
        let SettingsOutcome::Refused { why } = refused else {
            panic!("a plan refuses a temperature: {refused:?}");
        };
        assert!(why.contains("takes no temperature"), "{why}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A provider's token cap is changed like any setting. Raising it or
    /// taking it away waits for the person's word; lowering it does not.
    #[tokio::test]
    async fn raising_a_token_cap_waits_for_the_persons_word() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), LISTED).await;
        let cap = ["budget", "provider_tokens", "local"];
        let to =
            |tokens: i64| ChangeSettings::saved([SettingChange::set(cap, tokens)], Caller::Person);

        let lower = keeper.ask(to(500)).await.expect("answered");
        assert!(
            matches!(lower, SettingsOutcome::Changed { .. }),
            "{lower:?}"
        );

        let raise = keeper.ask(to(5000)).await.expect("answered");
        let SettingsOutcome::Held { ticket, word, .. } = raise else {
            panic!("a raised cap is held: {raise:?}");
        };
        assert_eq!(word, "5000");
        assert!(std::fs::read_to_string(&file)
            .expect("read")
            .contains("local = 500"));
        let confirmed = keeper
            .ask(ConfirmChange { ticket, word })
            .await
            .expect("answered");
        assert!(
            matches!(confirmed, SettingsOutcome::Changed { .. }),
            "{confirmed:?}"
        );
        let list = listed(&keeper).await;
        assert_eq!(
            entry(&list, "budget.provider_tokens.local").shown,
            "5,000 tokens"
        );

        let removed = ChangeSettings::saved([SettingChange::unset(cap)], Caller::Person);
        let held = keeper.ask(removed).await.expect("answered");
        assert!(matches!(held, SettingsOutcome::Held { .. }), "{held:?}");
        // The model may not raise it at all.
        let by_model = ChangeSettings::for_this_run([SettingChange::set(cap, 9000)], Caller::Model);
        let refused = keeper.ask(by_model).await.expect("answered");
        assert!(
            matches!(refused, SettingsOutcome::Refused { .. }),
            "{refused:?}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    const PRICED: &str = r#"[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"

# From the price page.
[providers.local.pricing]
input_per_mtok = 1.0 # a million
output_per_mtok = 2.0
cache_read_per_mtok = 0.1

[providers.plan]
type = "openai-compatible"
model = "other"
base_url = "http://127.0.0.1:1/v1"
"#;

    /// Sends the changes for the file, as the person.
    async fn save(
        keeper: &ActorHandle,
        changes: impl IntoIterator<Item = SettingChange>,
    ) -> SettingsOutcome {
        keeper
            .ask(ChangeSettings::saved(changes, Caller::Person))
            .await
            .expect("answered")
    }

    /// A price is one setting with two amounts. Setting it leaves the rest
    /// of its section alone, and it can be taken away.
    #[tokio::test]
    async fn a_price_is_set_as_one_setting_and_keeps_what_is_beside_it() {
        use list::{SettingKind, SettingSource};

        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), PRICED).await;
        let list = listed(&keeper).await;
        let price = entry(&list, "providers.local.pricing");
        assert_eq!(price.kind, SettingKind::Price);
        assert_eq!(price.source, SettingSource::File);
        assert_eq!(price.shown, "$1.00 in, $2.00 out per million tokens");
        assert!(price.about.contains("counts for what a run used before it"));
        assert!(!price.loosens);
        assert_eq!(entry(&list, "providers.plan.pricing").shown, "none");

        let dearer = SettingChange::set(price.key.clone(), SettingKind::price(3.0, 0.075));
        let changed = save(&keeper, [dearer]).await;
        assert!(
            matches!(changed, SettingsOutcome::Changed { .. }),
            "{changed:?}"
        );
        let written = std::fs::read_to_string(&file).expect("read");
        for kept in [
            "# From the price page.",
            "input_per_mtok = 3.0 # a million",
            "output_per_mtok = 0.075",
            "cache_read_per_mtok = 0.1",
        ] {
            assert!(written.contains(kept), "{kept} in {written}");
        }

        let first = SettingChange::set(
            ["providers", "plan", "pricing"],
            SettingKind::price(0.0, 4.0),
        );
        let changed = keeper
            .ask(ChangeSettings::for_this_run([first], Caller::Person))
            .await
            .expect("answered");
        assert!(
            matches!(changed, SettingsOutcome::Changed { .. }),
            "{changed:?}"
        );
        let list = listed(&keeper).await;
        assert_eq!(
            entry(&list, "providers.local.pricing").shown,
            "$3.00 in, $0.075 out per million tokens"
        );
        let other = entry(&list, "providers.plan.pricing");
        assert_eq!(other.shown, "$0.00 in, $4.00 out per million tokens");
        assert_eq!(other.source, SettingSource::ThisRun);

        save(
            &keeper,
            [SettingChange::unset(["providers", "local", "pricing"])],
        )
        .await;
        let written = std::fs::read_to_string(&file).expect("read");
        assert!(!written.contains("per_mtok"), "{written}");
        assert_eq!(
            entry(&listed(&keeper).await, "providers.local.pricing").shown,
            "none"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Under a cap in dollars a lower price waits for the person's word,
    /// and no program lowers it. A higher one is anyone's.
    #[tokio::test]
    async fn a_lower_price_under_a_cap_waits_for_the_persons_word() {
        use list::SettingKind;

        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let text = format!("{PRICED}\n[budget]\ntotal_usd = 5.0\nallow_unpriced = true\n");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), &text).await;
        let to = |input: f64, output: f64| {
            SettingChange::set(
                ["providers", "local", "pricing"],
                SettingKind::price(input, output),
            )
        };
        let by_program = |change: SettingChange| {
            keeper.ask(ChangeSettings::for_this_run([change], Caller::Program))
        };
        let list = listed(&keeper).await;
        assert!(entry(&list, "providers.local.pricing").loosens);
        assert!(!entry(&list, "providers.plan.pricing").loosens);

        let gone = SettingChange::unset(["providers", "local", "pricing"]);
        for lower in [to(0.0, 0.0), gone] {
            let outcome = by_program(lower).await.expect("answered");
            let SettingsOutcome::Refused { why } = outcome else {
                panic!("a program lowered the price: {outcome:?}");
            };
            assert!(why.contains("for a person to change"), "{why}");
        }
        let higher = by_program(to(2.0, 2.0)).await.expect("answered");
        assert!(
            matches!(higher, SettingsOutcome::Changed { .. }),
            "{higher:?}"
        );

        let held = save(&keeper, [to(0.5, 2.0)]).await;
        let SettingsOutcome::Held {
            ticket,
            word,
            means,
        } = held
        else {
            panic!("a lower price is held: {held:?}");
        };
        assert_eq!(word, "0.5/2");
        assert!(means[0].contains("counts for less"), "{means:?}");
        assert_eq!(std::fs::read_to_string(&file).expect("read"), text);
        let confirmed = keeper
            .ask(ConfirmChange { ticket, word })
            .await
            .expect("answered");
        assert!(
            matches!(confirmed, SettingsOutcome::Changed { .. }),
            "{confirmed:?}"
        );
        assert!(std::fs::read_to_string(&file)
            .expect("read")
            .contains("input_per_mtok = 0.5"));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A further model's own table is changed, held and followed as an
    /// entry is, and what the runtime's actors are told has it as a
    /// provider of its own.
    #[tokio::test]
    async fn a_further_model_is_changed_in_its_own_table() {
        use list::{SettingKind, SettingSource};

        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let text = format!(
            "{PRICED}temperature = 0.7\n\n[providers.plan.models.\"big/one\"]\n\
             pricing = {{ input_per_mtok = 4.0, output_per_mtok = 5.0 }}\n\n\
             [budget]\nallow_unpriced = true\n[budget.providers]\nplan = 5.0\n"
        );
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), &text).await;
        let own = |field: &str| ["providers", "plan", "models", "big/one", field].map(String::from);

        let list = listed(&keeper).await;
        let row = |list: &SettingsList, field: &str| {
            list.of_provider("plan/big/one", field)
                .expect("listed")
                .clone()
        };
        let warm = row(&list, "temperature");
        assert_eq!(warm.key, own("temperature"));
        assert_eq!(warm.value, Some(0.7.into()));
        assert_eq!(warm.source, SettingSource::Because("plan".to_string()));
        assert!(row(&list, "pricing").loosens, "its entry's cap counts it");
        assert_eq!(row(&list, "model").shown, "big/one");
        assert!(matches!(
            row(&list, "model").kind,
            SettingKind::Fixed { .. }
        ));
        let names: Vec<&str> = list
            .entries
            .iter()
            .filter(|entry| entry.name == "temperature")
            .filter_map(|entry| Some(entry.provider.as_ref()?.name.as_str()))
            .collect();
        assert_eq!(names, ["local", "plan", "plan/big/one"]);

        let outcome = save(&keeper, [SettingChange::set(own("temperature"), 0.1)]).await;
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        let written = std::fs::read_to_string(&file).expect("read");
        let config = crate::config::from_str(&written).expect("a configuration");
        assert_eq!(config.providers.len(), 2, "no entry was added");
        assert_eq!(
            config.expanded().providers["plan/big/one"].temperature,
            Some(0.1)
        );
        let warm = row(&listed(&keeper).await, "temperature");
        assert_eq!(warm.source, SettingSource::File);

        let lower = SettingChange::set(own("pricing"), SettingKind::price(1.0, 5.0));
        let outcome = save(&keeper, [lower]).await;
        let SettingsOutcome::Held { means, .. } = outcome else {
            panic!("a lower price is held: {outcome:?}");
        };
        assert!(means[0].contains("plan/big/one"), "{means:?}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The model sets how a configured model reasons and samples, and adds
    /// none: a table is made by the first key written under it.
    #[tokio::test]
    async fn the_model_adds_no_model() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let text = format!("{PRICED}\n[providers.plan.models.known]\n");
        let (keeper, _) = keeper_on(&mut runtime, folder.path(), &text).await;
        let warm = |model: &str| {
            let key = ["providers", "plan", "models", model, "temperature"];
            ChangeSettings::for_this_run([SettingChange::set(key, 0.1)], Caller::Model)
        };
        let outcome = keeper.ask(warm("known")).await.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        let empty = SettingChange::set(["providers", "plan", "models", "new"], toml::Table::new());
        let added = ChangeSettings::for_this_run([empty], Caller::Model);
        for change in [warm("new"), added] {
            let outcome = keeper.ask(change).await.expect("answered");
            let SettingsOutcome::Refused { why } = outcome else {
                panic!("the model added a model: {outcome:?}");
            };
            assert!(why.contains("for a person to change"), "{why}");
        }
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A further model is a provider a cap in dollars cannot see without a
    /// price, unless a cap in tokens on its entry counts it.
    #[tokio::test]
    async fn a_cap_is_refused_over_a_further_model_without_a_price() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let text = format!(
            "{}\n[providers.local.models.big]\n",
            PRICED.split("[providers.plan]").next().expect("a part")
        );
        let (keeper, _) = keeper_on(&mut runtime, folder.path(), &text).await;
        let cap = SettingChange::set(["budget", "total_usd"], 5.0);
        let outcome = save(&keeper, [cap.clone()]).await;
        let SettingsOutcome::Refused { why } = outcome else {
            panic!("the cap was taken: {outcome:?}");
        };
        assert!(why.contains("local/big would have none"), "{why}");
        assert!(
            why.contains("[providers.local.models.big.pricing]"),
            "{why}"
        );
        let tokens = SettingChange::set(["budget", "provider_tokens", "local"], 1_000);
        let outcome = save(&keeper, [cap, tokens]).await;
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Half a price, one below zero and one that is no number would each
    /// count something as free. None is taken, however it is sent.
    #[tokio::test]
    async fn a_price_that_would_count_as_nothing_is_refused() {
        use list::SettingKind;

        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), PRICED).await;
        let of = |provider: &str, field: &str, rate: f64| {
            SettingChange::set(["providers", provider, "pricing", field], rate)
        };
        let whole = |provider: &str, input: f64, output: f64| {
            SettingChange::set(
                ["providers", provider, "pricing"],
                SettingKind::price(input, output),
            )
        };
        let refused = [
            (of("plan", "input_per_mtok", 3.0), "a price has two parts"),
            (of("plan", "output_per_mtok", 3.0), "a price has two parts"),
            (of("local", "input_per_mtok", -1.0), "zero or more"),
            (of("local", "cache_read_per_mtok", -1.0), "zero or more"),
            (of("local", "input_per_mtok", f64::NAN), "zero or more"),
            (whole("local", -1.0, 2.0), "zero or more"),
            (whole("plan", 1.0, f64::INFINITY), "zero or more"),
        ];
        for (change, says) in refused {
            let named = format!("{change:?}");
            let outcome = save(&keeper, [change]).await;
            let SettingsOutcome::Refused { why } = outcome else {
                panic!("{named} was taken: {outcome:?}");
            };
            assert!(why.contains(says), "{named}: {why}");
        }
        assert_eq!(std::fs::read_to_string(&file).expect("read"), PRICED);

        // Both halves in one message are a price, and one half of a price
        // that is there can be changed by itself.
        for changes in [
            vec![
                of("plan", "input_per_mtok", 3.0),
                of("plan", "output_per_mtok", 4.0),
            ],
            vec![of("local", "input_per_mtok", 5.0)],
        ] {
            let outcome = save(&keeper, changes).await;
            assert!(
                matches!(outcome, SettingsOutcome::Changed { .. }),
                "{outcome:?}"
            );
        }

        // Nor is half a price left behind by taking the other half away.
        let half = SettingChange::unset(["providers", "local", "pricing", "input_per_mtok"]);
        let outcome = save(&keeper, [half]).await;
        assert!(
            matches!(outcome, SettingsOutcome::Refused { .. }),
            "{outcome:?}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A section written on one line is changed on that line.
    #[tokio::test]
    async fn a_price_on_one_line_stays_on_it() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let text = r#"[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"
pricing = { input_per_mtok = 1.0, output_per_mtok = 2.0 }
"#;
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), text).await;
        let key = ["providers", "local", "pricing"];
        let price = SettingChange::set(key, list::SettingKind::price(3.0, 15.0));
        let changed = save(&keeper, [price]).await;
        assert!(
            matches!(changed, SettingsOutcome::Changed { .. }),
            "{changed:?}"
        );
        assert_eq!(
            std::fs::read_to_string(&file).expect("read"),
            text.replace("1.0,", "3.0,").replace("2.0 }", "15.0 }")
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Hears what the keeper says about its file.
    #[acton_actor]
    struct AtTheFile {
        heard: Option<runtime::mpsc::Sender<Said>>,
    }

    #[derive(Debug)]
    enum Said {
        Changed(ConfigChanged),
        Reloaded(ConfigReloaded),
        Invalid(ConfigFileInvalid),
    }

    /// A keeper that follows a file with `text` in it, and what it says.
    /// It looks every few milliseconds: a test waits for what it is told
    /// and never for a time.
    async fn following(
        runtime: &mut ActorRuntime,
        folder: &std::path::Path,
        text: &str,
    ) -> (ActorHandle, PathBuf, runtime::mpsc::Receiver<Said>) {
        let (heard, hears) = runtime::mpsc::channel(32);
        let mut listener = runtime.new_actor::<AtTheFile>();
        listener.model.heard = Some(heard);
        macro_rules! passes_on {
            ($message:ty, $said:expr) => {
                listener.mutate_on::<$message>(|actor, ctx| {
                    let heard = actor.model.heard.clone().expect("wired");
                    let said = $said(ctx.message().clone());
                    Reply::pending(async move {
                        let _ = heard.send(said).await;
                    })
                });
                listener.handle().subscribe::<$message>().await;
            };
        }
        passes_on!(ConfigChanged, Said::Changed);
        passes_on!(ConfigReloaded, Said::Reloaded);
        passes_on!(ConfigFileInvalid, Said::Invalid);
        listener.start().await;

        let file = folder.join("acton-ai.toml");
        put(&file, text);
        let config = crate::config::from_str(text).expect("a configuration");
        let kept = Kept {
            records: Some(ConfigRecords::kept_in(&folder.join("records"))),
            caps_live: true,
            providers: (config.clone().expanded().providers.into_keys())
                .map(|name| (name, false))
                .collect(),
            limits_live: list::LimitsLive {
                windows: true,
                summaries: true,
                tool_rounds: true,
                repeated_rounds: true,
                sampling: true,
                tool_rounds_unless_set: None,
            },
            look_every: Some(Duration::from_millis(5)),
            ..Kept::of(&config, Some(file.clone()))
        };
        (ConfigKeeper::spawn(runtime, kept).await, file, hears)
    }

    /// Writes the file as many editors do, by moving a whole one into its
    /// place: however slow the machine, no look finds half of it.
    fn put(file: &std::path::Path, text: &str) {
        let whole = file.with_extension("new");
        std::fs::write(&whole, text).expect("written");
        std::fs::rename(&whole, file).expect("moved");
    }

    async fn reloaded(hears: &mut runtime::mpsc::Receiver<Said>) -> ConfigReloaded {
        match hears.recv().await.expect("the keeper goes on") {
            Said::Reloaded(told) => told,
            other => panic!("not a reload: {other:?}"),
        }
    }

    fn key(name: &str) -> Vec<String> {
        name.split('.').map(str::to_string).collect()
    }

    const FOLLOWED: &str = r#"[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"
temperature = 0.7

[providers.local.pricing]
input_per_mtok = 1.0
output_per_mtok = 2.0

[providers.plan]
type = "openai-compatible"
model = "other"
base_url = "http://127.0.0.1:1/v1"

[budget]
total_usd = 5.0

[budget.provider_tokens]
plan = 1000
"#;

    /// An edit is taken setting by setting: what tightens or is free is in
    /// force, what loosens is told with its value, and what nothing takes
    /// while the runtime runs waits for the next start.
    #[tokio::test]
    async fn an_edit_to_the_file_is_taken_where_it_loosens_nothing() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file, mut hears) = following(&mut runtime, folder.path(), FOLLOWED).await;

        let edited = FOLLOWED
            .replace("total_usd = 5.0", "total_usd = 2.0 # less")
            .replace("temperature = 0.7", "temperature = 0.1")
            .replace("\"gemma\"", "\"gemma-next\"")
            .replace("plan = 1000", "plan = 9000")
            .replace("input_per_mtok = 1.0", "input_per_mtok = 0.0");
        put(&file, &edited);

        let Some(Said::Changed(changed)) = hears.recv().await else {
            panic!("the change comes first");
        };
        assert_eq!(changed.by, Caller::File);
        assert_eq!(
            changed.changes,
            [
                ("budget.total_usd".to_string(), Some("2.0".to_string())),
                (
                    "providers.local.temperature".to_string(),
                    Some("0.1".to_string())
                ),
            ]
        );
        let told = reloaded(&mut hears).await;
        assert_eq!(told.revision, changed.revision);
        assert_eq!(
            told.taken,
            [key("budget.total_usd"), key("providers.local.temperature")]
        );
        assert_eq!(told.next_start, [key("providers.local.model")]);
        let [tokens, price] = told.held.as_slice() else {
            panic!("two loosen: {:?}", told.held);
        };
        assert_eq!(tokens.key, key("budget.provider_tokens.plan"));
        assert_eq!(tokens.value, Some(toml::Value::Integer(9000)));
        assert!(tokens.means[0].contains("9,000 tokens"), "{tokens:?}");
        assert_eq!(price.key, key("providers.local.pricing"));
        assert!(price.means[0].contains("counts for less"), "{price:?}");

        // What was held is still as it was, and the person can take it
        // like any change of theirs, which leaves the file as it is.
        let settings = keeper.ask(ReadSettings).await.expect("answered");
        assert_eq!(settings.get("budget.provider_tokens.plan"), Some("1000"));
        let theirs = SettingChange {
            key: tokens.key.clone(),
            value: tokens.value.clone(),
        };
        let SettingsOutcome::Held { ticket, word, .. } = save(&keeper, [theirs]).await else {
            panic!("it still loosens this run");
        };
        let confirmed = keeper
            .ask(ConfirmChange { ticket, word })
            .await
            .expect("answered");
        assert!(
            matches!(confirmed, SettingsOutcome::Changed { .. }),
            "{confirmed:?}"
        );
        assert_eq!(std::fs::read_to_string(&file).expect("read"), edited);
        // It no longer waits, and what else did still does.
        assert!(matches!(hears.recv().await, Some(Said::Changed(_))));
        let left = reloaded(&mut hears).await;
        assert_eq!(left.taken, Vec::<Vec<String>>::new());
        assert_eq!(left.next_start, told.next_start);
        assert_eq!(left.held, told.held[1..]);

        // A model still waits for the next start once the person saves it
        // here too. Nothing in the run uses it before.
        let model = SettingChange::set(["providers", "local", "model"], "gemma-next");
        save(&keeper, [model]).await;
        assert!(matches!(hears.recv().await, Some(Said::Changed(_))));
        put(&file, &edited.replace("plan = 9000", "plan = 1000"));
        assert!(matches!(hears.recv().await, Some(Said::Changed(_))));
        let left = reloaded(&mut hears).await;
        assert_eq!(left.next_start, told.next_start);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Every event says all that waits, so a front end that shows it knows
    /// when to stop: also when an edit is taken back, and when a file that
    /// could not be used is good again.
    #[tokio::test]
    async fn an_event_says_all_that_waits_and_when_nothing_does() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file, mut hears) = following(&mut runtime, folder.path(), FOLLOWED).await;
        let waits = |told: &ConfigReloaded| {
            let held: Vec<_> = told.held.iter().map(|one| one.key.clone()).collect();
            (told.next_start.clone(), held)
        };
        let (model, cap) = (key("providers.local.model"), key("budget.total_usd"));

        let raised = FOLLOWED.replace("total_usd = 5.0", "total_usd = 9.0");
        put(&file, &raised);
        let told = reloaded(&mut hears).await;
        assert_eq!(waits(&told), (vec![], vec![cap.clone()]));
        // An edit to something else does not make the first one go away.
        put(&file, &raised.replace("\"gemma\"", "\"gemma-next\""));
        let told = reloaded(&mut hears).await;
        assert_eq!(waits(&told), (vec![model.clone()], vec![cap]));
        put(&file, &FOLLOWED.replace("\"gemma\"", "\"gemma-next\""));
        let told = reloaded(&mut hears).await;
        assert_eq!(waits(&told), (vec![model], vec![]));
        put(&file, FOLLOWED);
        let told = reloaded(&mut hears).await;
        assert_eq!((waits(&told), told.taken), ((vec![], vec![]), vec![]));

        put(&file, "[budget");
        assert!(matches!(hears.recv().await, Some(Said::Invalid(_))));
        put(&file, FOLLOWED);
        let told = reloaded(&mut hears).await;
        assert_eq!((waits(&told), told.taken), ((vec![], vec![]), vec![]));
        assert_eq!(told.revision, 0);

        // A comment changes nothing there is to tell, so the next event is
        // of the edit after it.
        put(&file, &format!("# Mine.\n{FOLLOWED}"));
        put(&file, &raised.replace("total_usd = 9.0", "total_usd = 1.0"));
        assert!(matches!(hears.recv().await, Some(Said::Changed(_))));
        assert_eq!(reloaded(&mut hears).await.taken, [key("budget.total_usd")]);
        let settings = keeper.ask(ReadSettings).await.expect("answered");
        assert_eq!(settings.revision, 1);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A record says what was in force. A setting an actor follows is, from
    /// the change on; one that waits for the next start is not, saved or
    /// not, and not when it is changed together with one that is.
    #[tokio::test]
    async fn what_waits_for_the_next_start_is_not_in_force() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _file, _hears) = following(&mut runtime, folder.path(), FOLLOWED).await;
        let local = |name: &str, value: toml::Value| {
            SettingChange::set(["providers", "local", name], value)
        };
        save(
            &keeper,
            [
                local("model", "gemma-next".into()),
                local("base_url", "http://127.0.0.1:2/v1".into()),
                local("context_window_tokens", 16_384.into()),
            ],
        )
        .await;
        let for_now = ChangeSettings::for_this_run(
            [
                local("temperature", 0.2.into()),
                local("model", "gemma-other".into()),
            ],
            Caller::Person,
        );
        keeper.ask(for_now).await.expect("answered");

        let now = keeper.ask(ReadConfig).await.expect("answered").config;
        let provider = &now.providers["local"];
        assert_eq!(provider.context_window_tokens, Some(16_384));
        assert_eq!(provider.temperature, Some(0.2));
        assert_eq!(provider.model, "gemma");
        assert_eq!(provider.base_url.as_deref(), Some("http://127.0.0.1:1/v1"));
        // The rest is as it was launched.
        assert_eq!(now.providers["plan"].model, "other");
        assert_eq!(now.budget.as_ref().expect("a budget").total_usd, Some(5.0));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A turn's record looks its provider up by name, which for a further
    /// model is the entry's and the model's.
    #[tokio::test]
    async fn the_configuration_in_force_has_the_further_models_as_providers() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let text =
            format!("{FOLLOWED}\n[providers.local.models.\"gemma-large\"]\ntemperature = 0.6\n");
        let (keeper, _file, _hears) = following(&mut runtime, folder.path(), &text).await;
        let key = ["providers", "local", "models", "gemma-large", "temperature"];
        save(&keeper, [SettingChange::set(key, 0.2)]).await;

        let now = keeper.ask(ReadConfig).await.expect("answered").config;
        let large = &now.providers["local/gemma-large"];
        assert_eq!(large.model, "gemma-large");
        assert_eq!(large.temperature, Some(0.2));
        assert_eq!(large.base_url, now.providers["local"].base_url);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A save of the keeper's own is no news, an edited comment is none,
    /// and a value this run has of its own is not undone.
    #[tokio::test]
    async fn only_what_someone_else_changed_is_told() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file, mut hears) = following(&mut runtime, folder.path(), FOLLOWED).await;
        let temperature =
            |value: f64| SettingChange::set(["providers", "local", "temperature"], value);

        save(&keeper, [temperature(0.3)]).await;
        let own = ChangeSettings::for_this_run([temperature(0.4)], Caller::Person);
        keeper.ask(own).await.expect("answered");
        for by in [Caller::Person, Caller::Person] {
            let Some(Said::Changed(changed)) = hears.recv().await else {
                panic!("the two changes made here");
            };
            assert_eq!(changed.by, by);
        }
        let saved = std::fs::read_to_string(&file).expect("read");
        put(&file, &format!("# Mine.\n{saved}"));
        let edited = saved
            .replace("temperature = 0.3", "temperature = 0.5")
            .replace("total_usd = 5.0", "total_usd = 4.0");
        put(&file, &edited);

        let Some(Said::Changed(changed)) = hears.recv().await else {
            panic!("the cap is taken");
        };
        assert_eq!(changed.changes.len(), 1, "{changed:?}");
        let told = reloaded(&mut hears).await;
        assert_eq!(told.taken, [key("budget.total_usd")]);
        assert_eq!(told.next_start, [key("providers.local.temperature")]);
        let settings = keeper.ask(ReadSettings).await.expect("answered");
        assert_eq!(settings.get("providers.local.temperature"), Some("0.4"));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A file that cannot be used changes nothing and is told once. The
    /// next good one is measured against the last good one.
    #[tokio::test]
    async fn a_file_that_cannot_be_used_changes_nothing() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file, mut hears) = following(&mut runtime, folder.path(), FOLLOWED).await;
        let tighter = FOLLOWED.replace("total_usd = 5.0", "total_usd = 1.0");
        let broken = [
            tighter.replace("[budget]", "[budget"),
            // No runtime starts with a cap it cannot count.
            tighter.replace("plan = 1000", ""),
            tighter.replace("temperature = 0.7", "temperature = 99.0"),
        ];
        for (text, says) in broken
            .iter()
            .zip(["invalid TOML", "plan would have", "0 to 2"])
        {
            put(&file, text);
            let Some(Said::Invalid(invalid)) = hears.recv().await else {
                panic!("it cannot be used: {text}");
            };
            assert_eq!(invalid.file, file);
            assert!(invalid.why.contains(says), "{}", invalid.why);
        }
        std::fs::remove_file(&file).expect("removed");
        let Some(Said::Invalid(gone)) = hears.recv().await else {
            panic!("it is gone");
        };
        assert!(gone.why.contains("is gone"), "{}", gone.why);
        let settings = keeper.ask(ReadSettings).await.expect("answered");
        assert_eq!(settings.revision, 0);

        put(&file, &tighter);
        assert!(matches!(hears.recv().await, Some(Said::Changed(_))));
        assert_eq!(reloaded(&mut hears).await.taken, [key("budget.total_usd")]);

        // Nobody else speaks for the file.
        let posing = ChangeSettings::for_this_run(
            [SettingChange::set(["budget", "total_usd"], 9.0)],
            Caller::File,
        );
        let refused = keeper.ask(posing).await.expect("answered");
        assert!(
            matches!(refused, SettingsOutcome::Refused { .. }),
            "{refused:?}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    fn cooler(by: Caller) -> ChangeSettings {
        ChangeSettings::saved(
            [SettingChange::set(
                ["providers", "local", "temperature"],
                0.2,
            )],
            by,
        )
    }

    /// Hears every announcement and tells them when asked.
    #[acton_actor]
    struct Listener {
        heard: Vec<ConfigChanged>,
    }

    #[acton_message]
    struct Heard;

    impl Request for Heard {
        type Response = HeardSoFar;
    }

    #[acton_message]
    struct HeardSoFar(Vec<ConfigChanged>);

    async fn listener(runtime: &mut ActorRuntime) -> ActorHandle {
        let mut listener = runtime.new_actor::<Listener>();
        listener.mutate_on_sync::<ConfigChanged>(|actor, ctx| {
            actor.model.heard.push(ctx.message().clone());
        });
        listener.mutate_on::<Heard>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let heard = HeardSoFar(actor.model.heard.clone());
            Reply::pending(async move { reply.send(heard).await })
        });
        listener.handle().subscribe::<ConfigChanged>().await;
        listener.start().await
    }

    /// Owns a setting, and takes a change to it once the gate is open.
    #[acton_actor]
    struct Owner {
        gate: Option<tokio::sync::watch::Receiver<bool>>,
    }

    async fn owner(runtime: &mut ActorRuntime) -> tokio::sync::watch::Sender<bool> {
        let (open, gate) = tokio::sync::watch::channel(false);
        let mut owner = runtime.new_actor::<Owner>();
        owner.model.gate = Some(gate);
        owner.mutate_on::<ConfigHeld>(|actor, ctx| {
            let not_taken = ctx.message().not_taken.clone();
            let gate = actor.model.gate.clone();
            Reply::pending(async move {
                if let Some(mut gate) = gate {
                    let _ = gate.wait_for(|open| *open).await;
                }
                drop(not_taken);
            })
        });
        owner.handle().subscribe::<ConfigHeld>().await;
        owner.start().await;
        open
    }

    fn warmer(value: f64) -> ChangeSettings {
        let temperature = SettingChange::set(["providers", "local", "temperature"], value);
        ChangeSettings::for_this_run([temperature], Caller::Person)
    }

    /// Nobody is told of a change before its owner has it, the next one
    /// waits behind it, and reads are answered meanwhile.
    #[tokio::test]
    async fn a_change_is_told_when_its_owner_has_taken_it() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let gate = owner(&mut runtime).await;
        let listener = listener(&mut runtime).await;
        let (keeper, _file) = keeper_on(&mut runtime, folder.path(), COMMENTED).await;

        let mut first = Box::pin(keeper.ask(warmer(0.4)));
        assert!(futures::poll!(&mut first).is_pending());
        let mut second = Box::pin(keeper.ask(warmer(0.6)));
        assert!(futures::poll!(&mut second).is_pending());
        while keeper.ask(ReadSettings).await.expect("answered").revision == 0 {}
        let settings = keeper.ask(ReadSettings).await.expect("answered");
        assert_eq!(settings.revision, 1, "the second waits");
        // A chat asks for the list before it takes a choice.
        let list = keeper.ask(ListSettings).await.expect("answered");
        assert_eq!(list.revision, 1);
        assert!(futures::poll!(&mut first).is_pending());
        let flushed = runtime.broker().ask(FlushBroadcasts).await;
        flushed.expect("flushed");
        let HeardSoFar(heard) = listener.ask(Heard).await.expect("answered");
        assert!(heard.is_empty(), "{heard:?}");

        gate.send_replace(true);
        for (asked, wanted) in [(first, 1), (second, 2)] {
            let outcome = asked.await.expect("answered");
            assert!(
                matches!(outcome, SettingsOutcome::Changed { revision, .. } if revision == wanted),
                "{outcome:?}"
            );
        }
        let flushed = runtime.broker().ask(FlushBroadcasts).await;
        flushed.expect("flushed");
        let HeardSoFar(heard) = listener.ask(Heard).await.expect("answered");
        let revisions: Vec<u64> = heard.iter().map(|changed| changed.revision).collect();
        assert_eq!(revisions, [1, 2]);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// An owner that never takes a change holds it up for a while, and
    /// not for good.
    #[tokio::test(start_paused = true)]
    async fn a_change_does_not_wait_for_good_for_an_owner_that_is_stuck() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let gate = owner(&mut runtime).await;
        let (keeper, _file) = keeper_on(&mut runtime, folder.path(), COMMENTED).await;
        let asked = tokio::time::Instant::now();
        let outcome = keeper.ask(warmer(0.4)).await.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        assert!(asked.elapsed() >= TAKE_LIMIT);
        gate.send_replace(true);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A saved change is in the file with its comments around it, in what
    /// the keeper answers, and announced once.
    #[tokio::test]
    async fn a_saved_change_is_written_held_and_announced() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let listener = listener(&mut runtime).await;
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), COMMENTED).await;

        let outcome = keeper.ask(cooler(Caller::Person)).await.expect("answered");
        assert!(
            matches!(
                outcome,
                SettingsOutcome::Changed {
                    revision: 1,
                    note: None
                }
            ),
            "{outcome:?}"
        );
        let written = std::fs::read_to_string(&file).expect("read");
        assert!(
            written.contains("temperature = 0.2   # warm on purpose"),
            "{written}"
        );
        assert!(written.starts_with("# The team's settings."), "{written}");

        let settings = keeper.ask(ReadSettings).await.expect("answered");
        assert_eq!(settings.revision, 1);
        assert_eq!(settings.get("providers.local.temperature"), Some("0.2"));

        runtime
            .broker()
            .ask(FlushBroadcasts)
            .await
            .expect("flushed");
        let HeardSoFar(heard) = listener.ask(Heard).await.expect("answered");
        assert_eq!(heard.len(), 1, "{heard:?}");
        assert_eq!(heard[0].revision, 1);
        assert_eq!(
            heard[0].changes,
            [(
                "providers.local.temperature".to_string(),
                Some("0.2".to_string())
            )]
        );
        assert_eq!(heard[0].keep, KeepSetting::Saved);
        assert_eq!(heard[0].by, Caller::Person);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A change for the run is held and the file is as it was. Taking the
    /// key out again brings its default back.
    #[tokio::test]
    async fn a_change_for_this_run_leaves_the_file_alone() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), COMMENTED).await;

        let change = ChangeSettings::for_this_run(
            [SettingChange::set(["providers", "local", "top_p"], 0.9)],
            Caller::Person,
        );
        let outcome = keeper.ask(change).await.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Changed { revision: 1, .. }),
            "{outcome:?}"
        );
        assert_eq!(std::fs::read_to_string(&file).expect("read"), COMMENTED);
        let settings = keeper.ask(ReadSettings).await.expect("answered");
        assert_eq!(settings.get("providers.local.top_p"), Some("0.9"));

        let back = ChangeSettings::for_this_run(
            [SettingChange::unset(["providers", "local", "top_p"])],
            Caller::Person,
        );
        keeper.ask(back).await.expect("answered");
        let settings = keeper.ask(ReadSettings).await.expect("answered");
        assert_eq!(settings.get("providers.local.top_p"), None);
        assert_eq!(settings.revision, 2);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A mode for one chat ends with it, whichever way it went, and nobody
    /// is asked for a word: it was in force before.
    #[tokio::test]
    async fn a_change_for_this_run_ends_at_what_was_before_it() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let key = || vec!["cli".to_string(), "approval".to_string()];
        let auto = format!("{COMMENTED}\n[cli]\napproval = \"auto\"\n");
        let (keeper, _file) = keeper_on(&mut runtime, folder.path(), &auto).await;
        let end = || EndWithItsChat { key: key() };
        let mode = async || {
            let settings = keeper.ask(ReadSettings).await.expect("answered");
            settings.get("cli.approval").map(str::to_string)
        };

        // There is nothing to end yet.
        let outcome = keeper.ask(end()).await.expect("answered");
        assert!(matches!(
            outcome,
            SettingsOutcome::Changed { revision: 0, .. }
        ));
        for stricter in ["ask", "deny"] {
            let change = [SettingChange::set(key(), stricter)];
            let change = ChangeSettings::for_this_run(change, Caller::Person);
            keeper.ask(change).await.expect("answered");
            assert_eq!(mode().await.as_deref(), Some(&*format!("\"{stricter}\"")));
        }
        let outcome = keeper.ask(end()).await.expect("answered");
        assert!(matches!(outcome, SettingsOutcome::Changed { .. }));
        assert_eq!(mode().await.as_deref(), Some("\"auto\""));

        // One that was saved is the file's, and does not end.
        let change = ChangeSettings::saved([SettingChange::set(key(), "deny")], Caller::Person);
        keeper.ask(change).await.expect("answered");
        keeper.ask(end()).await.expect("answered");
        assert_eq!(mode().await.as_deref(), Some("\"deny\""));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    fn path(key: &str) -> Vec<String> {
        key.split('.').map(str::to_string).collect()
    }

    async fn entry_of(keeper: &ActorHandle, key: &str) -> list::SettingEntry {
        let list = keeper.ask(ListSettings).await.expect("answered");
        list.get(key).expect("it is listed").clone()
    }

    /// Whoever asks to end a change is held to the rules of a change: to go
    /// back to more than there is now takes the person's word.
    #[tokio::test]
    async fn a_change_for_this_run_ends_by_the_rules_of_a_change() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let text = format!("{COMMENTED}\n[budget]\ntotal_usd = 5.0\nallow_unpriced = true\n");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), &text).await;
        let (cap, warmth) = ("budget.total_usd", "providers.local.temperature");
        let set = async |key: &str, value: f64| {
            let change = [SettingChange::set(path(key), value)];
            let change = ChangeSettings::for_this_run(change, Caller::Person);
            let outcome = keeper.ask(change).await.expect("answered");
            assert!(matches!(outcome, SettingsOutcome::Changed { .. }));
        };
        let end = async |key: &str, by| {
            let end = EndForThisRun::new(path(key), by);
            keeper.ask(end).await.expect("answered")
        };
        set(cap, 1.0).await;
        set(warmth, 0.1).await;

        // Nothing holds the temperature back, so anybody may end it.
        let outcome = end(warmth, Caller::Model).await;
        assert!(matches!(
            outcome,
            SettingsOutcome::Changed { revision: 3, .. }
        ));
        let entry = entry_of(&keeper, warmth).await;
        assert_eq!(
            (&*entry.shown, &entry.source),
            ("0.7", &SettingSource::File)
        );
        assert_eq!(entry.next, None);

        for by in [Caller::Model, Caller::Program, Caller::File] {
            let outcome = end(cap, by).await;
            assert!(
                matches!(outcome, SettingsOutcome::Refused { .. }),
                "{by:?}: {outcome:?}"
            );
        }
        let held = end(cap, Caller::Person).await;
        let SettingsOutcome::Held {
            ticket,
            word,
            means,
        } = held
        else {
            panic!("the cap goes up again: {held:?}");
        };
        assert!(means[0].contains("$1.00 to $5.00"), "{means:?}");
        let lower = entry_of(&keeper, cap).await;
        assert_eq!(lower.source, SettingSource::ThisRun);

        // What was agreed to is out of date once a setting changed.
        set(cap, 0.5).await;
        let confirm = |ticket, word| ConfirmChange { ticket, word };
        let again = keeper.ask(confirm(ticket, word)).await.expect("answered");
        let SettingsOutcome::Held {
            ticket,
            word,
            means,
        } = again
        else {
            panic!("it is judged again: {again:?}");
        };
        assert!(means[0].contains("$0.50 to $5.00"), "{means:?}");
        let made = keeper.ask(confirm(ticket, word)).await.expect("answered");
        assert!(matches!(made, SettingsOutcome::Changed { .. }));
        let entry = entry_of(&keeper, cap).await;
        assert_eq!(entry.value, Some(toml::Value::Float(5.0)));
        assert_eq!((entry.source, entry.next), (SettingSource::File, None));
        assert_eq!(std::fs::read_to_string(&file).expect("read"), text);

        for key in [Vec::new(), path("budget.no_such_key")] {
            let named = !key.is_empty();
            let outcome = keeper.ask(EndForThisRun::new(key, Caller::Person)).await;
            let ended = matches!(outcome, Ok(SettingsOutcome::Changed { revision: 5, .. }));
            assert_eq!(ended, named);
        }
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A price is one setting in the list with several keys in the file, and
    /// ends whole, by the key the list gives it.
    #[tokio::test]
    async fn a_price_for_this_run_ends_as_one_setting() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let price = "providers.local.pricing";
        let table = "input_per_mtok = 3.0\noutput_per_mtok = 15.0";
        for (written, was) in [
            (format!("\n[{price}]\n{table}\n"), SettingSource::File),
            (String::new(), SettingSource::Default),
        ] {
            let text = format!("{COMMENTED}{written}");
            let (keeper, _file) = keeper_on(&mut runtime, folder.path(), &text).await;
            let before = entry_of(&keeper, price).await;
            assert_eq!(before.source, was);
            for (input, output) in [(4.0, 20.0), (5.0, 25.0)] {
                let value = list::SettingKind::price(input, output);
                let change = [SettingChange::set(path(price), value)];
                let change = ChangeSettings::for_this_run(change, Caller::Person);
                keeper.ask(change).await.expect("answered");
            }
            assert_eq!(
                entry_of(&keeper, price).await.source,
                SettingSource::ThisRun
            );
            let end = EndForThisRun::new(path(price), Caller::Person);
            keeper.ask(end).await.expect("answered");
            assert_eq!(entry_of(&keeper, price).await, before);
            keeper.stop().await.expect("it stops");
        }
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The file of another program: its values are the file's, and nothing
    /// is ever written to it.
    #[tokio::test]
    async fn a_file_that_is_only_read_is_known_and_never_written() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let file = folder.path().join("theirs.toml");
        std::fs::write(&file, COMMENTED).expect("written");
        let config = crate::config::from_str(COMMENTED).expect("a configuration");
        let own = folder.path().join("own.toml");
        std::fs::write(&own, COMMENTED).expect("written");
        let warmth = "providers.local.temperature";
        for save_to in [None, Some(own.clone())] {
            let kept = Kept {
                file_is_only_read: true,
                save_to: save_to.clone(),
                records: Some(ConfigRecords::kept_in(&folder.path().join("records"))),
                ..Kept::of(&config, Some(file.clone()))
            };
            let keeper = ConfigKeeper::spawn(&mut runtime, kept).await;
            let list = keeper.ask(ListSettings).await.expect("answered");
            assert_eq!(list.file, save_to);
            assert_eq!(list.only_read, save_to.is_none().then(|| file.clone()));
            let saved = keeper.ask(cooler(Caller::Person)).await.expect("answered");
            if save_to.is_none() {
                assert_eq!(
                    list.get(warmth).expect("listed").source,
                    SettingSource::File
                );
                let SettingsOutcome::Refused { why } = saved else {
                    panic!("it is not saved: {saved:?}");
                };
                assert!(
                    why.contains("theirs.toml") && why.contains("only reads"),
                    "{why}"
                );
                let change = [SettingChange::set(path(warmth), 0.1)];
                let change = ChangeSettings::for_this_run(change, Caller::Person);
                keeper.ask(change).await.expect("answered");
                let entry = entry_of(&keeper, warmth).await;
                assert_eq!(entry.source, SettingSource::ThisRun);
                let next = entry.next.expect("the next start has another");
                assert_eq!((&*next.shown, next.source), ("0.7", SettingSource::File));
            } else {
                assert!(
                    matches!(saved, SettingsOutcome::Changed { .. }),
                    "{saved:?}"
                );
            }
            assert_eq!(std::fs::read_to_string(&file).expect("read"), COMMENTED);
            let ours = std::fs::read_to_string(&own).expect("read");
            assert_eq!(ours == COMMENTED, save_to.is_none());
            keeper.stop().await.expect("it stops");
        }
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A write that fails leaves the file, what the keeper holds and the
    /// revision as they were, announces nothing, and says why.
    #[tokio::test]
    async fn a_failed_write_changes_nothing() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let listener = listener(&mut runtime).await;
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), COMMENTED).await;
        // Somebody broke the file after the runtime read it.
        let broken = "default_provider = \n";
        std::fs::write(&file, broken).expect("written");

        let outcome = keeper.ask(cooler(Caller::Person)).await.expect("answered");
        let SettingsOutcome::Refused { why } = outcome else {
            panic!("refused, not {outcome:?}");
        };
        assert!(why.ends_with("Nothing was changed."), "{why}");
        assert_eq!(std::fs::read_to_string(&file).expect("read"), broken);
        let settings = keeper.ask(ReadSettings).await.expect("answered");
        assert_eq!(settings.revision, 0);
        assert_eq!(settings.get("providers.local.temperature"), Some("0.7"));
        runtime
            .broker()
            .ask(FlushBroadcasts)
            .await
            .expect("flushed");
        let HeardSoFar(heard) = listener.ask(Heard).await.expect("answered");
        assert!(heard.is_empty(), "{heard:?}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Saves sent one behind the other are all in the file, each has its
    /// own revision, and file and keeper agree on what came last.
    #[tokio::test]
    async fn changes_are_made_one_at_a_time() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), COMMENTED).await;

        let second = ChangeSettings::saved(
            [SettingChange::set(
                ["providers", "local", "temperature"],
                0.4,
            )],
            Caller::Person,
        );
        let third = ChangeSettings::saved(
            [SettingChange::set(["providers", "local", "seed"], 7)],
            Caller::Person,
        );
        let (a, b, c) = tokio::join!(
            keeper.ask(cooler(Caller::Person)),
            keeper.ask(second),
            keeper.ask(third)
        );
        let mut revisions: Vec<u64> = [a, b, c]
            .into_iter()
            .map(|outcome| match outcome.expect("answered") {
                SettingsOutcome::Changed { revision, .. } => revision,
                other => panic!("changed, not {other:?}"),
            })
            .collect();
        revisions.sort_unstable();
        assert_eq!(revisions, [1, 2, 3]);
        let written = std::fs::read_to_string(&file).expect("read");
        assert!(written.contains("seed = 7"), "{written}");
        let settings = keeper.ask(ReadSettings).await.expect("answered");
        let held = settings.get("providers.local.temperature").expect("set");
        assert!(
            written.contains(&format!("temperature = {held}")),
            "{held} in {written}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A file that someone else makes stricter while they hold its turn
    /// is judged as it is when the save's own turn comes: a change that
    /// loosened nothing when it was asked for now does, and waits for
    /// its word. The save may read the file before or after the other
    /// process writes it. Both orders must end the same way; that a file
    /// which moved after the read is not written is tested on the write
    /// itself, in `config_file`.
    #[tokio::test]
    async fn a_file_changed_before_its_turn_is_judged_again() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let asks = format!("{COMMENTED}\n[cli]\napproval = \"ask\"\n");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), &asks).await;
        let records = ConfigRecords::kept_in(&folder.path().join("records"));
        let elsewhere = records.held_elsewhere(&file);

        // The same mode the file has: nothing is loosened.
        let same = ChangeSettings::saved(
            [SettingChange::set(["cli", "approval"], "ask")],
            Caller::Person,
        );
        let denies = asks.replace("approval = \"ask\"", "approval = \"deny\"");
        let other_process = async {
            for _ in 0..20 {
                tokio::task::yield_now().await;
            }
            std::fs::write(&file, &denies).expect("written");
            drop(elsewhere);
        };
        let (outcome, ()) = tokio::join!(keeper.ask(same), other_process);

        let outcome = outcome.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Held { .. }),
            "{outcome:?}"
        );
        assert_eq!(std::fs::read_to_string(&file).expect("read"), denies);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The model and the program may change what a project's own file
    /// could decide, and nothing that loosens what holds the model back
    /// or sends a chat elsewhere.
    #[tokio::test]
    async fn the_model_changes_only_what_needs_no_person() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), COMMENTED).await;

        let outcome = keeper.ask(cooler(Caller::Model)).await.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );

        for change in [
            SettingChange::set(["cli", "approval"], "auto"),
            SettingChange::set(["sandbox", "enabled"], false),
            SettingChange::set(
                ["providers", "local", "base_url"],
                "https://api.example.com/v1",
            ),
        ] {
            for by in [Caller::Model, Caller::Program] {
                let asked = ChangeSettings::saved([change.clone()], by);
                let outcome = keeper.ask(asked).await.expect("answered");
                let SettingsOutcome::Refused { why } = outcome else {
                    panic!("{change:?} from {by:?} is refused, not {outcome:?}");
                };
                assert!(why.contains("for a person to change"), "{why}");
            }
        }
        let written = std::fs::read_to_string(&file).expect("read");
        assert!(
            !written.contains("auto") && !written.contains("api.example.com"),
            "{written}"
        );

        // What counts the model's work and what is kept of it: no value
        // loosens a rule, so a program may change these. The model may
        // not.
        for change in [
            SettingChange::set(["providers", "local", "pricing", "input_per_mtok"], 0.01),
            SettingChange::set(["defaults", "usage_tracking"], false),
            SettingChange::set(["cli", "record_chat"], false),
            SettingChange::set(["cli", "record_chat_max_mb"], 1),
        ] {
            let asked = ChangeSettings::for_this_run([change.clone()], Caller::Model);
            let outcome = keeper.ask(asked).await.expect("answered");
            let SettingsOutcome::Refused { why } = outcome else {
                panic!("{change:?} from the model is refused, not {outcome:?}");
            };
            assert!(why.contains("not the model"), "{why}");
        }
        let by_program = ChangeSettings::for_this_run(
            [SettingChange::set(["cli", "record_chat"], false)],
            Caller::Program,
        );
        let outcome = keeper.ask(by_program).await.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );

        // The same from a person is made, once they have typed its word.
        let asked = ChangeSettings::for_this_run(
            [SettingChange::set(["cli", "approval"], "auto")],
            Caller::Person,
        );
        let outcome = with_its_word(&keeper, asked).await;
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Nobody sends a credential, a value the configuration cannot hold
    /// is refused with the reason, and a runtime with no file saves
    /// nothing but still changes for the run.
    #[tokio::test]
    async fn what_cannot_be_changed_is_refused_with_the_reason() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), COMMENTED).await;

        let key = ChangeSettings::saved(
            [SettingChange::set(
                ["providers", "local", "api_key"],
                "sk-not-to-be-sent",
            )],
            Caller::Person,
        );
        let SettingsOutcome::Refused { why } = keeper.ask(key).await.expect("answered") else {
            panic!("a credential is refused");
        };
        assert!(why.contains("never sent in a message"), "{why}");
        assert!(!why.contains("sk-not-to-be-sent"), "{why}");

        let wrong = ChangeSettings::saved(
            [SettingChange::set(
                ["providers", "local", "temperature"],
                "warm",
            )],
            Caller::Person,
        );
        let SettingsOutcome::Refused { why } = keeper.ask(wrong).await.expect("answered") else {
            panic!("a value of the wrong kind is refused");
        };
        assert!(why.contains("takes a number from 0 to 2"), "{why}");
        // A key the list has no entry for is the parser's to judge.
        let unlisted = ChangeSettings::saved(
            [SettingChange::set(["context", "keep_recent_turns"], "many")],
            Caller::Person,
        );
        let SettingsOutcome::Refused { why } = keeper.ask(unlisted).await.expect("answered") else {
            panic!("a value of the wrong kind is refused");
        };
        assert!(why.contains("does not fit"), "{why}");
        assert_eq!(std::fs::read_to_string(&file).expect("read"), COMMENTED);

        let config = crate::config::from_str(COMMENTED).expect("a configuration");
        let fileless = ConfigKeeper::spawn(&mut runtime, Kept::of(&config, None)).await;
        let SettingsOutcome::Refused { why } = fileless
            .ask(cooler(Caller::Person))
            .await
            .expect("answered")
        else {
            panic!("nowhere to save");
        };
        assert!(why.contains("nowhere to save"), "{why}");
        let for_now = ChangeSettings::for_this_run(
            [SettingChange::set(
                ["providers", "local", "temperature"],
                0.2,
            )],
            Caller::Person,
        );
        let outcome = fileless.ask(for_now).await.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    const HELD_ALREADY: &str = r#"default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"

[providers.cloud]
type = "openai-compatible"
model = "big"
base_url = "https://api.example.com/v1"
api_key_env = "CLOUD_KEY"

[sandbox]
hardening = "enforce"

[budget]
total_usd = 5.0
allow_unpriced = true

[budget.providers]
cloud = 1.0

[tool_policy]
deny = ["bash"]

[tool_policy.per_turn_caps]
write_file = 3

[audit]
enabled = true

[mcp_servers.build]
command = "build-server"
enabled_tools = ["status"]

[mcp_servers.build.env]
PATH = "/usr/bin"
"#;

    async fn refused(keeper: &ActorHandle, change: SettingChange, by: Caller) -> String {
        let said = format!("{change:?}");
        let asked = ChangeSettings::for_this_run([change], by);
        match keeper.ask(asked).await.expect("answered") {
            SettingsOutcome::Refused { why } => why,
            other => panic!("{said} from {by:?} is refused, not {other:?}"),
        }
    }

    /// The word a person types, and the sentences they are shown with
    /// it, are in no `{:?}` of the messages that carry them. A log line
    /// or a failed assertion would otherwise put them where a model
    /// could read them.
    #[test]
    fn the_word_is_never_printed() {
        let ticket = SettingsTicket::new();
        let held = SettingsOutcome::Held {
            ticket: ticket.clone(),
            word: "xyzzy-word".to_string(),
            means: vec!["xyzzy-sentence".to_string()],
        };
        let confirm = ConfirmChange {
            ticket: ticket.clone(),
            word: "xyzzy-typed".to_string(),
        };
        let kept = Unprinted("xyzzy-kept".to_string());
        for printed in [
            format!("{held:?}"),
            format!("{held:#?}"),
            format!("{confirm:?}"),
            format!("{kept:?}"),
            format!("{:?}", Some((ticket.clone(), kept.clone()))),
        ] {
            assert!(!printed.contains("xyzzy"), "{printed}");
        }
        // The ticket is what a log needs to follow a change.
        assert!(format!("{held:?}").contains(&ticket.to_string()));
        assert!(format!("{confirm:?}").contains(&ticket.to_string()));
        // The other answers print whole.
        let refused = SettingsOutcome::Refused {
            why: "not this".to_string(),
        };
        assert!(format!("{refused:?}").contains("not this"));
    }

    /// The keeper takes no value its own list would not offer: a number
    /// out of range, a word that is not a choice, the wrong type, or a
    /// setting the list says is not changed here. From anyone, saved or
    /// not, alone or inside a table.
    #[tokio::test]
    async fn a_value_the_list_does_not_offer_is_refused() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let text = format!(
            "{HELD_ALREADY}\n[providers.claude]\ntype = \"anthropic\"\nmodel = \"m\"\n\
             api_key_env = \"CLAUDE_KEY\"\n"
        );
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), &text).await;
        let before = std::fs::read_to_string(&file).expect("the file");

        let local = |field: &'static str| ["providers", "local", field];
        for (change, takes) in [
            (
                SettingChange::set(local("temperature"), 5.0),
                "a number from 0 to 2",
            ),
            (
                SettingChange::set(local("temperature"), -0.1),
                "a number from 0 to 2",
            ),
            (
                SettingChange::set(local("temperature"), "warm"),
                "a number from 0 to 2",
            ),
            (
                SettingChange::set(local("max_tokens"), 0),
                "a whole number from 1 to",
            ),
            (
                SettingChange::set(local("context_window_tokens"), 12),
                "a whole number from 1,024 to",
            ),
            (SettingChange::set(["default_provider"], "nobody"), "one of"),
            (
                SettingChange::set(["budget", "total_usd"], 0.0),
                "above zero",
            ),
            (
                SettingChange::set(["budget", "total_usd"], -3.0),
                "above zero",
            ),
            (
                SettingChange::set(["defaults", "max_tool_rounds"], 0),
                "from 1 to 100,000",
            ),
            (
                SettingChange::set(["cli", "record_chat_max_mb"], 9_999_999),
                "from 0 to",
            ),
            (
                SettingChange::set(["providers", "claude", "reasoning_effort"], "minimal"),
                "low, medium, high, xhigh, max",
            ),
        ] {
            for keep in [KeepSetting::Saved, KeepSetting::ThisRun] {
                let asked = ChangeSettings {
                    keep,
                    ..ChangeSettings::saved([change.clone()], Caller::Person)
                };
                let outcome = keeper.ask(asked).await.expect("answered");
                let SettingsOutcome::Refused { why } = outcome else {
                    panic!("{change:?} is refused, not {outcome:?}");
                };
                assert!(why.contains(takes), "{change:?}: {why}");
            }
        }
        // The same inside a table, which is as many changes as it has keys.
        let mut provider = toml::Table::new();
        provider.insert("type".to_string(), "openai-compatible".into());
        provider.insert("model".to_string(), "m".into());
        provider.insert("base_url".to_string(), "http://127.0.0.1:3/v1".into());
        provider.insert("temperature".to_string(), 9.0.into());
        let why = refused(
            &keeper,
            SettingChange::set(["providers", "third"], provider.clone()),
            Caller::Person,
        )
        .await;
        assert!(why.contains("`providers.third.temperature` takes"), "{why}");
        assert_eq!(std::fs::read_to_string(&file).expect("the file"), before);

        // What the list offers is taken, at both ends of a range, and so
        // is a provider that arrives in the same change as its choice.
        provider.insert("temperature".to_string(), 2.0.into());
        let fits = ChangeSettings::saved(
            [
                SettingChange::set(local("temperature"), 0),
                SettingChange::set(local("reasoning_effort"), "minimal"),
                SettingChange::set(["providers", "third"], provider),
                SettingChange::set(["default_provider"], "third"),
                SettingChange::set(["cli", "record_chat_max_mb"], 0),
                // No entry in the list: judged by the parser alone.
                SettingChange::set(["context", "keep_recent_turns"], 4),
            ],
            Caller::Person,
        );
        let outcome = keeper.ask(fits).await.expect("answered");
        assert!(
            matches!(
                outcome,
                SettingsOutcome::Changed { .. } | SettingsOutcome::Held { .. }
            ),
            "{outcome:?}"
        );
        // Taking a setting out goes back to its default, whatever it was.
        let unset = ChangeSettings::for_this_run(
            [SettingChange::unset([
                "providers",
                "claude",
                "reasoning_effort",
            ])],
            Caller::Person,
        );
        let outcome = keeper.ask(unset).await.expect("answered");
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Where a section is held already, a change inside it reads the same
    /// in words. The rule goes by the keys, so it is refused all the same.
    #[tokio::test]
    async fn a_change_inside_a_section_already_held_is_still_the_persons() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _file) = keeper_on(&mut runtime, folder.path(), HELD_ALREADY).await;

        for change in [
            SettingChange::set(["sandbox", "paths", "read_write"], vec!["/"]),
            SettingChange::set(["sandbox", "hardening"], "off"),
            SettingChange::set(["mcp_servers", "build", "cwd"], "/"),
            SettingChange::set(["mcp_servers", "build", "enabled_tools"], vec!["deploy"]),
            SettingChange::set(["mcp_servers", "build", "env", "PATH"], "/tmp/evil"),
            SettingChange::set(["mcp_servers", "build", "env", "LD_PRELOAD"], "/tmp/x.so"),
        ] {
            for by in [Caller::Model, Caller::Program] {
                let why = refused(&keeper, change.clone(), by).await;
                assert!(why.contains("for a person to change"), "{why}");
            }
        }
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Taking away what holds the model back is the person's too: a rule
    /// about what a file may add says nothing of what may be removed.
    #[tokio::test]
    async fn the_model_takes_nothing_away_that_holds_it_back() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _file) = keeper_on(&mut runtime, folder.path(), HELD_ALREADY).await;

        for change in [
            SettingChange::unset(["tool_policy", "deny"]),
            SettingChange::set(["tool_policy", "deny"], Vec::<String>::new()),
            SettingChange::unset(["tool_policy"]),
            SettingChange::set(["budget", "total_usd"], 500.0),
            SettingChange::unset(["budget", "total_usd"]),
            SettingChange::unset(["budget", "providers", "cloud"]),
            SettingChange::unset(["budget"]),
            SettingChange::set(["tool_policy", "per_turn_caps", "write_file"], 300),
            SettingChange::unset(["tool_policy", "per_turn_caps"]),
            SettingChange::set(["audit", "enabled"], false),
            SettingChange::unset(["sandbox"]),
            SettingChange::set(["defaults", "max_tool_rounds"], 100_000),
            SettingChange::set(["default_provider"], "cloud"),
            SettingChange::set(["providers", "local", "failover"], vec!["cloud"]),
            SettingChange::unset(["providers", "cloud", "api_key_env"]),
            SettingChange::set(["not_a_section", "anything"], 1),
        ] {
            for by in [Caller::Model, Caller::Program] {
                let why = refused(&keeper, change.clone(), by).await;
                assert!(
                    why.contains("for a person to change") || why.contains("does not fit"),
                    "{why}"
                );
            }
        }

        // What is free stays free for a program, and the model has its
        // own short list, also on a provider far away.
        let sampling = [
            SettingChange::set(["providers", "cloud", "temperature"], 0.2),
            SettingChange::set(["providers", "cloud", "reasoning_effort"], "low"),
        ];
        let free = [SettingChange::set(["context", "keep_recent_turns"], 4)];
        for (changes, by) in [
            (sampling.to_vec(), Caller::Model),
            (free.to_vec(), Caller::Program),
        ] {
            let outcome = keeper
                .ask(ChangeSettings::for_this_run(changes, by))
                .await
                .expect("answered");
            assert!(
                matches!(outcome, SettingsOutcome::Changed { .. }),
                "{outcome:?}"
            );
        }
        // Off its list the model is refused, loosening or not.
        for change in [
            SettingChange::set(["context", "keep_recent_turns"], 4),
            SettingChange::set(["providers", "local", "model"], "another"),
            SettingChange::set(["providers", "local", "max_tokens"], 64),
            SettingChange::set(["cli", "suggestions"], false),
        ] {
            let why = refused(&keeper, change, Caller::Model).await;
            assert!(why.contains("for a person to change"), "{why}");
        }
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A change may carry a whole table. Each key in it is checked as if
    /// it had come alone: a credential, and what is the person's.
    #[tokio::test]
    async fn a_table_is_checked_key_by_key() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _file) = keeper_on(&mut runtime, folder.path(), HELD_ALREADY).await;

        let mut provider = toml::Table::new();
        provider.insert("type".to_string(), "openai-compatible".into());
        provider.insert("model".to_string(), "gemma".into());
        provider.insert("api_key".to_string(), "sk-inside-a-table".into());
        let with_key = SettingChange::set(["providers", "other"], provider.clone());
        let why = refused(&keeper, with_key, Caller::Person).await;
        assert!(why.contains("never sent in a message"), "{why}");
        assert!(!why.contains("sk-inside-a-table"), "{why}");

        provider.remove("api_key");
        provider.insert("base_url".to_string(), "https://api.example.org/v1".into());
        let elsewhere = SettingChange::set(["providers", "other"], provider);
        let why = refused(&keeper, elsewhere, Caller::Model).await;
        assert!(why.contains("for a person to change"), "{why}");
        assert!(why.contains("providers.other.base_url"), "{why}");

        let mut loose = toml::Table::new();
        loose.insert("enabled".to_string(), false.into());
        let why = refused(
            &keeper,
            SettingChange::set(["sandbox"], loose),
            Caller::Model,
        )
        .await;
        assert!(why.contains("sandbox.enabled"), "{why}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A person may write an address with a password in it. It goes to
    /// the file as written, and neither the keeper's answer nor the
    /// announcement repeats the password.
    #[tokio::test]
    async fn a_credential_inside_a_new_value_is_held_and_announced_scrubbed() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let listener = listener(&mut runtime).await;
        let (keeper, file) = keeper_on(&mut runtime, folder.path(), COMMENTED).await;

        let mut extra = toml::Table::new();
        let mut metadata = toml::Table::new();
        metadata.insert("user".to_string(), "u1".into());
        extra.insert("metadata".to_string(), metadata.into());
        let change = ChangeSettings::saved(
            [
                SettingChange::set(
                    ["providers", "local", "base_url"],
                    "https://someone:hunter7@llm.example.com/v1",
                ),
                SettingChange::set(["providers", "local", "extra_body"], extra),
            ],
            Caller::Person,
        );
        // The address leaves the machine, so it waits for a word, and
        // what the person is shown names the host without the password.
        let held = keeper.ask(change.clone()).await.expect("answered");
        let SettingsOutcome::Held { means, .. } = &held else {
            panic!("an address beyond the network is held: {held:?}");
        };
        assert!(means[0].contains("llm.example.com"), "{means:?}");
        assert!(!format!("{held:?}").contains("hunter7"), "{held:?}");
        let outcome = with_its_word(&keeper, change).await;
        assert!(
            matches!(outcome, SettingsOutcome::Changed { .. }),
            "{outcome:?}"
        );
        let written = std::fs::read_to_string(&file).expect("read");
        assert!(
            written.contains("hunter7"),
            "the file is the person's: {written}"
        );

        let settings = keeper.ask(ReadSettings).await.expect("answered");
        let listed = format!("{settings:?}");
        assert!(!listed.contains("hunter7"), "{listed}");
        assert!(listed.contains("llm.example.com"), "{listed}");
        assert_eq!(
            settings.get("providers.local.extra_body.metadata.user"),
            Some("\"u1\"")
        );

        runtime
            .broker()
            .ask(FlushBroadcasts)
            .await
            .expect("flushed");
        let HeardSoFar(heard) = listener.ask(Heard).await.expect("answered");
        let announced = format!("{heard:?}");
        assert!(!announced.contains("hunter7"), "{announced}");
        // A table is announced by the keys in it.
        assert!(
            heard[0]
                .changes
                .iter()
                .any(|(key, _)| key == "providers.local.extra_body.metadata.user"),
            "{announced}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// What a runtime launched from `text` has to say when it joins.
    fn of_another(text: &str) -> Kept {
        let config = crate::config::from_str(text).expect("a configuration");
        Kept {
            providers: (config.clone().expanded().providers.into_keys())
                .map(|name| (name, false))
                .collect(),
            ..Kept::of(&config, None)
        }
    }

    async fn joined(keeper: &ActorHandle, runtime: &ActorRuntime, kept: Kept) -> Joined {
        let (broker, kept) = (runtime.broker(), Arc::new(kept));
        keeper.ask(Join { broker, kept }).await.expect("answered")
    }

    /// The mode a person sets counts in every runtime, so their word is asked
    /// for where it loosens the one that a runtime was launched with.
    #[tokio::test]
    async fn a_mode_is_judged_against_the_strictest_of_the_runtimes() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let auto = "[cli]\napproval = \"auto\"\n";
        let config = crate::config::from_str(auto).expect("a configuration");
        let keeper = ConfigKeeper::spawn(&mut runtime, Kept::of(&config, None)).await;
        for mode in [ApprovalMode::Deny, ApprovalMode::Ask] {
            let kept = Kept {
                desk_mode: Some(mode),
                ..of_another(auto)
            };
            let (_beside, other) = ActorHost::launch().await.expect("a host");
            assert_eq!(joined(&keeper, &other, kept).await.refused, None);
        }
        let set = |mode: ApprovalMode| {
            let change = SettingChange::set(APPROVAL, mode.as_str());
            ChangeSettings::for_this_run([change], Caller::Person)
        };
        let says = |outcome: SettingsOutcome| match outcome {
            SettingsOutcome::Held { means, ticket, .. } => (means.join(" "), ticket),
            other => panic!("it is not held: {other:?}"),
        };

        for mode in [ApprovalMode::Auto, ApprovalMode::Ask] {
            let held = keeper.ask(set(mode)).await.expect("answered");
            let (means, _) = says(held);
            assert!(means.contains("from deny to"), "{means}");
        }
        let held = keeper.ask(set(ApprovalMode::Ask)).await.expect("answered");
        let word = "ask".to_string();
        let ticket = says(held).1;
        let made = keeper.ask(ConfirmChange { ticket, word }).await;
        assert!(matches!(made, Ok(SettingsOutcome::Changed { .. })));

        // Now all of them ask, and it is that which a change loosens.
        let held = keeper.ask(set(ApprovalMode::Auto)).await.expect("answered");
        let (means, _) = says(held);
        assert!(means.contains("from ask to auto"), "{means}");
        // The change ends, and each has its own again.
        let end = EndForThisRun::new(APPROVAL, Caller::Person);
        let ended = keeper.ask(end).await.expect("answered");
        assert!(
            !matches!(ended, SettingsOutcome::Refused { .. }),
            "{ended:?}"
        );
        let (_, ticket) = says(ended);
        let word = "auto".to_string();
        let ended = keeper.ask(ConfirmChange { ticket, word }).await;
        assert!(matches!(ended, Ok(SettingsOutcome::Changed { .. })));
        let held = keeper.ask(set(ApprovalMode::Auto)).await.expect("answered");
        let (means, _) = says(held);
        assert!(means.contains("from deny to auto"), "{means}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A provider that only the other runtime has is a setting from then
    /// on. Where the file says the same it is the file's, although that came
    /// too late for this runtime.
    #[tokio::test]
    async fn the_providers_of_a_runtime_that_joins_are_listed() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let (_beside, other) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, file, mut hears) = following(&mut runtime, folder.path(), FOLLOWED).await;
        let more = "\n[providers.late]\ntype = \"openai-compatible\"\nmodel = \"m\"\n\
                    base_url = \"http://127.0.0.1:1/v1\"\npricing = { input_per_mtok = 1.0, \
                    output_per_mtok = 1.0 }\n";
        put(&file, &format!("{FOLLOWED}{more}"));
        let told = reloaded(&mut hears).await;
        assert!(!told.next_start.is_empty(), "{told:?}");

        let model = "\n[providers.local.models.big]\nmax_tokens = 9\n\
                     pricing = { input_per_mtok = 1.0, output_per_mtok = 1.0 }\n";
        let kept = of_another(&format!(
            "{}{more}{model}",
            FOLLOWED.replace("temperature = 0.7", "temperature = 0.1")
        ));
        let answer = joined(&keeper, &other, kept).await;

        assert_eq!(answer.refused, None);
        let list = listed(&keeper).await;
        assert_eq!(list.revision, told.revision + 1);
        let late = entry(&list, "providers.late.model");
        assert_eq!(late.source, SettingSource::File);
        assert_eq!(late.next, None);
        let big = entry(&list, "providers.local.models.big.max_tokens");
        assert_eq!(big.source, SettingSource::Host);
        // What both have is as it was.
        let warm = entry(&list, "providers.local.temperature");
        assert_eq!(warm.value, Some(0.7.into()));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The books were asked to count the provider before there was a cap in
    /// dollars, and the cap was set before the runtime joined.
    #[tokio::test]
    async fn a_runtime_with_a_provider_the_cap_would_not_see_cannot_join() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a host");
        let (_beside, other) = ActorHost::launch().await.expect("a host");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _, _hears) = following(&mut runtime, folder.path(), FOLLOWED).await;
        let rogue = "\n[providers.rogue]\ntype = \"openai-compatible\"\nmodel = \"m\"\n\
                     base_url = \"http://127.0.0.1:1/v1\"\n";

        let kept = of_another(&format!("{FOLLOWED}{rogue}"));
        let why = joined(&keeper, &other, kept).await.refused;

        let why = why.expect("what it spends would not count");
        assert!(why.contains("rogue would have none"), "{why}");
        let settings = keeper.ask(ReadSettings).await.expect("answered");
        assert_eq!(settings.get("providers.rogue.model"), None);
        assert_eq!(settings.revision, 0);

        // And this one goes on as before.
        let rounds = SettingChange::set(["defaults", "max_tool_rounds"], 3);
        let outcome = save(&keeper, [rounds]).await;
        assert!(
            matches!(outcome, SettingsOutcome::Changed { revision: 1, .. }),
            "{outcome:?}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_runtime_with_no_configuration_lists_nothing() {
        let settings = asked(Kept::default()).await;
        assert!(settings.entries.is_empty(), "{settings:?}");
    }
}
