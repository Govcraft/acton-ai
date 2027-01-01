//! The settings a front end lists for a person: what each is, what it is
//! now, where that came from, and what it may be changed to.
//!
//! [`Settings`](super::Settings) answers "what does the configuration
//! say", key by key. This list answers what a settings screen asks: a name
//! and a sentence for each setting, its value in a form a control can
//! show, the values it takes, whether a change counts at once, and what
//! the next start will have when that is something else. The command
//! line's `/settings` and a desktop's settings screen read the same list.
//!
//! Every value in the list, and every value a [`SettingChoice`] offers, is
//! a [`toml::Value`] that [`SettingChange`](super::SettingChange) takes as
//! it is. No credential is in it: a provider's key is listed only as set
//! or not, and where it is read from.
//!
//! The list holds the settings that have a control. A key the file sets
//! that has no entry here is still in [`Settings`](super::Settings) as
//! `key = value`: the two together are the whole configuration.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::RangeInclusive;
use std::path::PathBuf;

use acton_reactive::prelude::*;

use super::loosening;
use super::models::{provider_of, Place};
use super::project_config::{is_section, looser_of, Looser};
use super::{ActonAIConfig, NamedProviderConfig};
use crate::safe_defaults::SANDBOX_BY_DEFAULT;

/// Asks the configuration keeper for the list of settings. It answers
/// with a [`SettingsList`].
#[acton_message]
pub struct ListSettings;

impl Request for ListSettings {
    type Response = SettingsList;
}

/// Every setting that has a control, as it stands.
#[acton_message]
#[derive(PartialEq)]
#[non_exhaustive]
pub struct SettingsList {
    /// How many changes the keeper has made. The same number as
    /// [`Settings::revision`](super::Settings) and
    /// [`ConfigChanged::revision`](super::ConfigChanged).
    pub revision: u64,
    /// The file a saved change is written to. `None` when the runtime has
    /// none, and every change is for this run only.
    pub file: Option<PathBuf>,
    /// Whether that file exists yet.
    pub file_exists: bool,
    /// The file the settings were read from, where the program
    /// [only reads it](crate::facade::ActonAIBuilder::config_file_is_only_read)
    /// and names no other to save to. `file` is `None` then.
    pub only_read: Option<PathBuf>,
    /// The settings, in the order a screen lists them.
    pub entries: Vec<SettingEntry>,
}

impl SettingsList {
    /// The entry with this key, given as the file spells it:
    /// `providers.local.temperature`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&SettingEntry> {
        self.entries.iter().find(|entry| entry.key.join(".") == key)
    }

    /// The entry for `field` in the table of the provider `name`, wherever
    /// that table is: a further model's is under its entry's.
    pub(crate) fn of_provider(&self, name: &str, field: &str) -> Option<&SettingEntry> {
        self.entries.iter().find(|entry| {
            entry.key.last().is_some_and(|last| last == field)
                && provider_of(&entry.key).is_some_and(|(of, _)| of == name)
        })
    }
}

/// One setting as it stands.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SettingEntry {
    /// Its key in the configuration, in parts, as
    /// [`SettingChange`](super::SettingChange) takes it.
    pub key: Vec<String>,
    /// What a list calls it.
    pub name: &'static str,
    /// The heading it is listed under.
    pub group: SettingGroup,
    /// One sentence on what it does.
    pub about: &'static str,
    /// The value in force. `None` when nothing sets it and the default has
    /// no spelling of its own, and always for a credential.
    pub value: Option<toml::Value>,
    /// The value in force, as a list shows it.
    pub shown: String,
    /// Where the value in force came from.
    pub source: SettingSource,
    /// What values it takes.
    pub kind: SettingKind,
    /// When a change to it counts.
    pub when: SettingWhen,
    /// Whether the key can be taken out, which puts the default back.
    pub resets: bool,
    /// What the next start will have, when that is not the value in
    /// force.
    pub next: Option<NextValue>,
    /// Whether some change to it loosens what holds the model back or
    /// sends the conversation elsewhere. Such a change from a person is
    /// answered with [`SettingsOutcome::Held`](super::SettingsOutcome)
    /// until they type its word.
    pub loosens: bool,
    /// The provider it belongs to, for a setting kept under a provider.
    pub provider: Option<SettingProvider>,
}

/// What the next start will have for a setting.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct NextValue {
    /// The value. `None` when the next start falls back to a default
    /// that has no spelling of its own.
    pub value: Option<toml::Value>,
    /// The value as a list shows it.
    pub shown: String,
    /// Where it will come from.
    pub source: SettingSource,
}

/// The provider a setting belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SettingProvider {
    /// Its name in the configuration.
    pub name: String,
    /// Whether it is the provider that answers when a prompt names none.
    pub in_force: bool,
}

/// The heading a setting is listed under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SettingGroup {
    /// Which model answers, and how.
    Model,
    /// What holds the model back.
    Safety,
    /// What the model is sent of a conversation.
    Context,
    /// How a chat behaves.
    Chat,
}

impl SettingGroup {
    /// The heading, as a list shows it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Model => "Model",
            Self::Safety => "Safety",
            Self::Context => "Context",
            Self::Chat => "Chat",
        }
    }
}

/// One value a setting can take.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SettingChoice {
    /// The value, as [`SettingChange`](super::SettingChange) takes it.
    pub value: toml::Value,
    /// What a control calls it: `on`, `ask`, a provider's name.
    pub label: String,
    /// What it means, where the label alone does not say. Empty when it
    /// does.
    pub note: String,
}

impl SettingChoice {
    fn new(value: impl Into<toml::Value>, label: &str, note: &str) -> Self {
        Self {
            value: value.into(),
            label: label.to_string(),
            note: note.to_string(),
        }
    }

    fn word(word: &str, note: &str) -> Self {
        Self::new(word, word, note)
    }
}

/// What values a setting takes.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SettingKind {
    /// One of these.
    Choice(Vec<SettingChoice>),
    /// A whole number in this range.
    Whole {
        /// The least it may be.
        least: u64,
        /// The most it may be.
        most: u64,
    },
    /// A number in this range.
    Decimal {
        /// The least it may be.
        least: f64,
        /// The most it may be.
        most: f64,
    },
    /// An amount in dollars, above zero.
    Dollars,
    /// A count of tokens, above zero.
    Tokens,
    /// What a provider's tokens cost: two amounts in dollars for a million
    /// tokens, one for input and one for output, each zero or more. They
    /// are given together, as the table that
    /// [`price`](SettingKind::price) makes. A price for cached input that
    /// the configuration has stays as it is.
    Price,
    /// A word or a name.
    Text,
    /// Not changed through a settings screen.
    Fixed {
        /// Why not, and what to do instead.
        why: String,
    },
}

/// When a change to a setting counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SettingWhen {
    /// A program that is running can take the new value: it is announced
    /// as [`ConfigChanged`](super::ConfigChanged) and whatever owns the
    /// setting applies it from there.
    AtOnce,
    /// The value is read when the program starts.
    NextStart,
}

/// Where a value came from.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SettingSource {
    /// The configuration file.
    File,
    /// Nothing set it.
    Default,
    /// Nothing set it, and what applies has a better name than "default".
    Because(String),
    /// A change made for this run and not saved.
    ThisRun,
    /// A choice made in one conversation, for that conversation. Only the
    /// list of a conversation says this: see
    /// [`ConversationSettings::over`](super::conversation::ConversationSettings::over).
    Conversation,
    /// An environment variable, by name.
    Environment(String),
    /// The program that started the runtime gave it: a flag, an override
    /// or a value of its own that the file does not hold.
    Host,
}

impl SettingSource {
    /// The few words a list shows.
    #[must_use]
    pub fn shown(&self) -> String {
        match self {
            Self::File => "config file".to_string(),
            Self::Default => "default".to_string(),
            Self::Because(why) => why.clone(),
            Self::ThisRun => "this run".to_string(),
            Self::Conversation => "this conversation".to_string(),
            Self::Environment(variable) => format!("${variable}"),
            Self::Host => "set by the program".to_string(),
        }
    }
}

/// Asks the configuration keeper which keys the file now sets to
/// something other than what is in force. It answers with
/// [`FileDifferences`]. The file is read when this is asked: nothing
/// watches it.
#[acton_message]
pub struct CompareWithFile;

impl Request for CompareWithFile {
    type Response = FileDifferences;
}

/// Where the configuration file and the configuration in force differ.
#[acton_message]
#[non_exhaustive]
pub struct FileDifferences {
    /// Every key the two give different values, or only one of them
    /// sets, sorted. A change made for this run only, and what the
    /// program that started the runtime set itself, are among them.
    pub keys: Vec<Vec<String>>,
    /// Why the file could not be compared, when it could not be read or
    /// is not a configuration. `keys` is empty then.
    pub unreadable: Option<String>,
}

/// Which of a runtime's limits follow the configuration while it runs.
/// The rest was fixed in code, on the builder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct LimitsLive {
    /// Each provider's context window.
    pub(crate) windows: bool,
    /// Whether a long history is summarized, and when.
    pub(crate) summaries: bool,
    /// How many rounds a turn may take.
    pub(crate) tool_rounds: bool,
    /// How many rounds in a row a turn may repeat itself.
    pub(crate) repeated_rounds: bool,
    /// Each provider's reasoning effort and temperature.
    pub(crate) sampling: bool,
    /// How many rounds a turn may take when neither the configuration nor
    /// the program says. `None` is the library's own default.
    pub(crate) tool_rounds_unless_set: Option<usize>,
}

impl LimitsLive {
    /// The limits that follow it in either of two runtimes.
    pub(crate) fn or(self, other: Self) -> Self {
        Self {
            windows: self.windows || other.windows,
            summaries: self.summaries || other.summaries,
            tool_rounds: self.tool_rounds || other.tool_rounds,
            repeated_rounds: self.repeated_rounds || other.repeated_rounds,
            sampling: self.sampling || other.sampling,
            tool_rounds_unless_set: self.tool_rounds_unless_set.or(other.tool_rounds_unless_set),
        }
    }

    /// How many rounds a turn may take when nobody said.
    pub(crate) fn rounds_unless_set(self) -> usize {
        self.tool_rounds_unless_set
            .unwrap_or(crate::prompt::DEFAULT_MAX_TOOL_ROUNDS)
    }
}

/// What the list is read from.
pub(crate) struct Facts<'a> {
    /// The configuration in force.
    pub(crate) config: &'a ActonAIConfig,
    /// The same, as the table of a TOML file.
    pub(crate) held: &'a toml::Table,
    /// What the file says, when there is one and it could be read.
    pub(crate) file: Option<&'a toml::Table>,
    /// The keys changed for this run and not saved.
    pub(crate) this_run: &'a BTreeSet<Vec<String>>,
    /// The keys the program that started the runtime gave another value
    /// than the file's.
    pub(crate) by_program: &'a BTreeSet<Vec<String>>,
    /// Whether the runtime's caps follow the configuration while it
    /// runs.
    pub(crate) caps_live: bool,
    /// The providers that a cap of the program's counts in dollars.
    pub(crate) capped_by_program: &'a BTreeSet<String>,
    /// The providers whose price the program set on the builder.
    pub(crate) priced_by_program: &'a BTreeSet<String>,
    /// Whether a provider of the runtime uses the ChatGPT sign-in, which
    /// one that the program added does without being in `config`.
    pub(crate) on_sign_in: bool,
    /// Which of the runtime's limits follow the configuration while it
    /// runs.
    pub(crate) limits_live: LimitsLive,
    /// Whether changes are refused where nobody named an approval mode.
    pub(crate) refuses_by_default: bool,
    /// Whether an environment variable holds something.
    pub(crate) is_set: &'a dyn Fn(&str) -> bool,
}

/// The value at `key` in `table`.
pub(crate) fn lookup<'a>(table: &'a toml::Table, key: &[String]) -> Option<&'a toml::Value> {
    let (last, sections) = key.split_last()?;
    let mut at = table;
    for section in sections {
        at = at.get(section)?.as_table()?;
    }
    at.get(last)
}

/// Every key `table` sets, flattened to paths. An empty section counts
/// as a key: `[sandbox]` with nothing under it says something.
fn leaves(under: &mut Vec<String>, table: &toml::Table, found: &mut Vec<(Vec<String>, String)>) {
    for (name, value) in table {
        under.push(name.clone());
        match value {
            toml::Value::Table(inner) if !inner.is_empty() => leaves(under, inner, found),
            toml::Value::Table(_)
                if under.len() == 1 && matches!(name.as_str(), "providers" | "mcp_servers") => {}
            other => found.push((under.clone(), other.to_string())),
        }
        under.pop();
    }
}

/// The keys `file` and `held` give different values, or only one sets.
pub(crate) fn differences(held: &toml::Table, file: &toml::Table) -> Vec<Vec<String>> {
    let flat = |table: &toml::Table| {
        let mut found = Vec::new();
        leaves(&mut Vec::new(), table, &mut found);
        found.sort();
        found
    };
    let (held, file) = (flat(held), flat(file));
    let mut keys: Vec<Vec<String>> = held
        .iter()
        .filter(|pair| file.binary_search(pair).is_err())
        .chain(file.iter().filter(|pair| held.binary_search(pair).is_err()))
        .map(|(key, _)| key.clone())
        .collect();
    keys.sort();
    keys.dedup();
    keys
}

/// A count with its thousands set apart: `131,072`.
pub(crate) fn grouped(count: u64) -> String {
    let digits = count.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// An amount in dollars: `$1,250.00`.
pub(crate) fn dollars(amount: f64) -> String {
    let cents = format!("{amount:.2}");
    let (whole, fraction) = cents.split_once('.').unwrap_or((&cents, "00"));
    format!("${}.{fraction}", grouped(whole.parse().unwrap_or(0)))
}

/// A number as short as it can be written: `0.7`, `1`.
pub(crate) fn number(value: f64) -> String {
    let text = format!("{value:.3}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    text.to_string()
}

/// What an approval mode does, in a few words.
pub(crate) fn approval_shown(mode: &str) -> &'static str {
    match mode {
        "ask" => "asks before changes",
        "auto" => "changes without asking",
        "deny" => "refuses changes",
        _ => "asks in a chat, refuses elsewhere",
    }
}

/// What a temperature may be.
pub(crate) const TEMPERATURE: RangeInclusive<f64> = 0.0..=2.0;

/// The two amounts a price has, by their names in the configuration.
pub(crate) const INPUT_PRICE: &str = "input_per_mtok";
pub(crate) const OUTPUT_PRICE: &str = "output_per_mtok";

/// An amount in dollars that is not rounded where it is finer than a
/// cent, so that two different amounts never read the same: `$0.075`.
pub(crate) fn exact_dollars(amount: f64) -> String {
    if ((amount * 100.0).round() - amount * 100.0).abs() > 1e-6 {
        format!("${amount}")
    } else {
        dollars(amount)
    }
}

/// The price of input and of output in a pricing table.
pub(crate) fn price_in(value: &toml::Value) -> Option<(f64, f64)> {
    let of = |name| value.get(name).and_then(amount);
    Some((of(INPUT_PRICE)?, of(OUTPUT_PRICE)?))
}

/// A price as a person types it: input, then output.
pub(crate) fn price_typed(input: f64, output: f64) -> String {
    format!("{input}/{output}")
}

/// What [`price_typed`] wrote.
pub(crate) fn price_from(typed: &str) -> Option<(f64, f64)> {
    let (input, output) = typed.split_once('/')?;
    Some((input.parse().ok()?, output.parse().ok()?))
}

/// A price as a list shows it.
pub(crate) fn price_shown(input: f64, output: f64) -> String {
    format!(
        "{} in, {} out per million tokens",
        exact_dollars(input),
        exact_dollars(output)
    )
}

impl SettingKind {
    /// The value of a setting of the kind [`Price`](Self::Price): what a
    /// million tokens of input and a million tokens of output cost, in
    /// dollars.
    #[must_use]
    pub fn price(input: f64, output: f64) -> toml::Value {
        let mut price = toml::Table::new();
        price.insert(INPUT_PRICE.to_string(), input.into());
        price.insert(OUTPUT_PRICE.to_string(), output.into());
        price.into()
    }

    /// Whether a setting of this kind takes `value`. The error says what
    /// it takes instead, as the end of a sentence, or for a setting that
    /// is not changed here, why not.
    pub(crate) fn takes(&self, value: &toml::Value) -> Result<(), Untaken> {
        let takes = |what: String| Err(Untaken::Takes(what));
        match self {
            Self::Choice(choices) => {
                if choices.iter().any(|choice| &choice.value == value) {
                    return Ok(());
                }
                let labels: Vec<&str> =
                    choices.iter().map(|choice| choice.label.as_str()).collect();
                takes(format!("one of {}", labels.join(", ")))
            }
            Self::Whole { least, most } => {
                let fits = value
                    .as_integer()
                    .and_then(|whole| u64::try_from(whole).ok())
                    .is_some_and(|whole| (*least..=*most).contains(&whole));
                if fits {
                    return Ok(());
                }
                takes(format!(
                    "a whole number from {} to {}",
                    grouped(*least),
                    grouped(*most)
                ))
            }
            Self::Decimal { least, most } => {
                if amount(value).is_some_and(|amount| (*least..=*most).contains(&amount)) {
                    return Ok(());
                }
                takes(format!(
                    "a number from {} to {}",
                    number(*least),
                    number(*most)
                ))
            }
            Self::Dollars => {
                if amount(value).is_some_and(|amount| amount.is_finite() && amount > 0.0) {
                    return Ok(());
                }
                takes("an amount in dollars above zero".to_string())
            }
            Self::Tokens => {
                if value.as_integer().is_some_and(|tokens| tokens > 0) {
                    return Ok(());
                }
                takes("a whole number of tokens above zero".to_string())
            }
            Self::Price => {
                let rate = |value: &toml::Value| {
                    amount(value).is_some_and(|rate| rate.is_finite() && rate >= 0.0)
                };
                let fits = price_in(value).is_some()
                    && value
                        .as_table()
                        .is_some_and(|table| table.values().all(rate));
                if fits {
                    return Ok(());
                }
                takes(
                    "two amounts in dollars, zero or more, for a million tokens of input and a \
                     million tokens of output"
                        .to_string(),
                )
            }
            Self::Text => {
                if value.is_str() {
                    return Ok(());
                }
                takes("text".to_string())
            }
            Self::Fixed { why } => Err(Untaken::Fixed(why.clone())),
        }
    }
}

/// Why a setting does not take a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Untaken {
    /// What it takes instead, as the end of "it takes …".
    Takes(String),
    /// It is not changed here at all, and why.
    Fixed(String),
}

fn key<const N: usize>(parts: [&str; N]) -> Vec<String> {
    parts.iter().map(ToString::to_string).collect()
}

fn switch(on: &str, off: &str) -> SettingKind {
    SettingKind::Choice(vec![
        SettingChoice::new(true, "on", on),
        SettingChoice::new(false, "off", off),
    ])
}

/// Whether two values are the same setting. A whole number and a decimal
/// of the same amount are.
pub(crate) fn same(one: &toml::Value, other: &toml::Value) -> bool {
    match (amount(one), amount(other)) {
        (Some(one), Some(other)) => (one - other).abs() < f64::EPSILON,
        _ => one == other,
    }
}

fn amount(value: &toml::Value) -> Option<f64> {
    value
        .as_float()
        .or_else(|| value.as_integer().map(|whole| whole as f64))
}

fn count(value: &toml::Value) -> Option<u64> {
    value
        .as_integer()
        .and_then(|whole| u64::try_from(whole).ok())
}

/// Which setting an entry is: what it shows for a value, and what stands
/// in when nothing sets it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum What {
    Provider,
    Model,
    Effort {
        used: bool,
    },
    Temperature,
    AnswerLimit,
    Price,
    Approval {
        by_list: bool,
    },
    Sandbox {
        own_profile: bool,
    },
    /// A cap in dollars, on the run or on one provider.
    SpendCap,
    TokenCap,
    AllowUnpriced,
    Window,
    Summaries,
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

/// A size limit in mebibytes as a list shows it. 0 is no limit.
pub(crate) fn mebibytes(limit: u64) -> String {
    match limit {
        0 => "no limit".to_string(),
        limit => format!("{} MB", grouped(limit)),
    }
}

/// How many rounds in a row may repeat themselves, as a list shows it. 0
/// turns the check off.
pub(crate) fn repeats(rounds: u64) -> String {
    match rounds {
        0 => "no limit".to_string(),
        rounds => format!("{} in a row", grouped(rounds)),
    }
}

impl What {
    /// The value in effect when the configuration says `set`.
    fn effective(self, set: Option<&toml::Value>, limits: LimitsLive) -> Option<toml::Value> {
        match (self, set) {
            (_, Some(value)) => Some(value.clone()),
            (
                Self::AgentsMd
                | Self::KeepChanges
                | Self::Suggestions
                | Self::Notify
                | Self::Releases,
                None,
            ) => Some(true.into()),
            // Off for a program that embeds the library. The `acton-ai`
            // command turns it on in a chat, and says so in its own list.
            (Self::DateLine | Self::AllowUnpriced, None) => Some(false.into()),
            (Self::RecordsLimit, None) => Some(
                i64::try_from(crate::record::DEFAULT_RECORDS_LIMIT_MB)
                    .map_or(toml::Value::Integer(i64::MAX), toml::Value::Integer),
            ),
            (Self::ChangesLimit, None) => Some(
                i64::try_from(crate::kept_files::DEFAULT_KEPT_LIMIT_MB)
                    .map_or(toml::Value::Integer(i64::MAX), toml::Value::Integer),
            ),
            (Self::ToolRounds, None) => Some(
                i64::try_from(limits.rounds_unless_set())
                    .map_or(toml::Value::Integer(i64::MAX), toml::Value::Integer),
            ),
            (Self::RepeatedRounds, None) => Some(
                i64::try_from(crate::prompt::DEFAULT_MAX_REPEATED_ROUNDS)
                    .map_or(toml::Value::Integer(i64::MAX), toml::Value::Integer),
            ),
            _ => None,
        }
    }

    /// `value` as a list shows it.
    fn shown(self, value: Option<&toml::Value>) -> String {
        let text = |value: &toml::Value| {
            value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_string)
        };
        let tokens = |value: &toml::Value| {
            count(value).map_or_else(|| text(value), |n| format!("{} tokens", grouped(n)))
        };
        let on = value.and_then(toml::Value::as_bool);
        match self {
            Self::Provider | Self::Model => value.map_or_else(|| "none".to_string(), text),
            Self::Effort { used: false } if value.is_none() => "not used".to_string(),
            Self::Effort { .. } => value.map_or_else(|| "the model's own".to_string(), text),
            Self::Temperature => value.map_or_else(
                || "the provider's own".to_string(),
                |value| amount(value).map_or_else(|| text(value), number),
            ),
            Self::AnswerLimit => value.map_or_else(|| "the provider's own".to_string(), tokens),
            Self::Price => value.and_then(price_in).map_or_else(
                || "none".to_string(),
                |(input, output)| price_shown(input, output),
            ),
            // "deny" comes before the list, and the other two do not.
            Self::Approval { by_list: true }
                if value.and_then(toml::Value::as_str) != Some("deny") =>
            {
                "by the allow list".to_string()
            }
            Self::Approval { .. } => {
                approval_shown(value.and_then(toml::Value::as_str).unwrap_or_default()).to_string()
            }
            Self::Sandbox { own_profile } => match (on, own_profile) {
                (Some(true), true) => "on, your own profile".to_string(),
                (Some(true), false) => "on".to_string(),
                _ => "off".to_string(),
            },
            Self::SpendCap => value.map_or_else(
                || "none".to_string(),
                |value| amount(value).map_or_else(|| text(value), exact_dollars),
            ),
            Self::TokenCap => value.map_or_else(|| "none".to_string(), tokens),
            Self::Window => value.map_or_else(|| "the model's own".to_string(), tokens),
            Self::Summaries => match on {
                Some(true) => "on".to_string(),
                Some(false) => "off".to_string(),
                None => "on for a known window".to_string(),
            },
            Self::AgentsMd => if on == Some(false) { "ignored" } else { "read" }.to_string(),
            Self::ToolRounds => value.and_then(count).map_or_else(
                || value.map(text).unwrap_or_default(),
                |rounds| format!("{} a turn", grouped(rounds)),
            ),
            Self::RepeatedRounds => value
                .and_then(count)
                .map_or_else(|| value.map(text).unwrap_or_default(), repeats),
            Self::RecordsLimit | Self::ChangesLimit => value
                .and_then(count)
                .map_or_else(|| value.map(text).unwrap_or_default(), mebibytes),
            Self::KeepChanges | Self::Suggestions | Self::Notify | Self::Releases => {
                if on == Some(false) { "off" } else { "on" }.to_string()
            }
            Self::DateLine | Self::AllowUnpriced => {
                if on == Some(true) { "on" } else { "off" }.to_string()
            }
        }
    }
}

/// What an entry says that does not depend on its value.
struct Described {
    what: What,
    name: &'static str,
    group: SettingGroup,
    about: &'static str,
    kind: SettingKind,
    when: SettingWhen,
    resets: bool,
}

impl Facts<'_> {
    fn source(&self, key: &[String]) -> SettingSource {
        let held = lookup(self.held, key).is_some();
        // A setting that is a section, such as a price, is changed by the
        // keys in it.
        let among = |keys: &BTreeSet<Vec<String>>| keys.iter().any(|one| one.starts_with(key));
        if among(self.this_run) {
            SettingSource::ThisRun
        } else if held && among(self.by_program) {
            SettingSource::Host
        } else if held && self.file.is_some_and(|file| lookup(file, key).is_some()) {
            SettingSource::File
        } else if held {
            SettingSource::Host
        } else {
            SettingSource::Default
        }
    }

    /// What the next start has for `key`, when the file says something
    /// other than what is in force. A value the program itself gave is
    /// left out: the program gives it again.
    fn next(&self, key: &[String], what: What, source: &SettingSource) -> Option<NextValue> {
        let file = self.file?;
        if *source == SettingSource::Host {
            return None;
        }
        let (now, then) = (lookup(self.held, key), lookup(file, key));
        (now != then).then(|| {
            let value = what.effective(then, self.limits_live);
            NextValue {
                shown: what.shown(value.as_ref()),
                value,
                source: if then.is_some() {
                    SettingSource::File
                } else {
                    SettingSource::Default
                },
            }
        })
    }

    fn entry(
        &self,
        key: Vec<String>,
        described: Described,
        provider: Option<&SettingProvider>,
    ) -> SettingEntry {
        let what = described.what;
        let source = self.source(&key);
        let value = what.effective(lookup(self.held, &key), self.limits_live);
        SettingEntry {
            name: described.name,
            group: described.group,
            about: described.about,
            shown: what.shown(value.as_ref()),
            value,
            next: self.next(&key, what, &source),
            source,
            kind: described.kind,
            when: described.when,
            resets: described.resets,
            loosens: !is_section(&key) && looser_of(&key) != Looser::Never,
            provider: provider.cloned(),
            key,
        }
    }

    /// When a change to a cap counts: at once in a runtime whose
    /// accountant follows the configuration, which is any whose caps the
    /// program did not set itself.
    fn caps_when(&self) -> SettingWhen {
        if self.caps_live {
            SettingWhen::AtOnce
        } else {
            SettingWhen::NextStart
        }
    }

    /// When a change to a limit counts: at once where the runtime's
    /// limits keeper follows it, for the turns that start afterwards.
    const fn limit_when(live: bool) -> SettingWhen {
        if live {
            SettingWhen::AtOnce
        } else {
            SettingWhen::NextStart
        }
    }

    fn default_provider(&self, names: &[String]) -> SettingEntry {
        let key = key(["default_provider"]);
        let choices = names
            .iter()
            .map(|name| {
                let model = self.config.provider_named(name);
                SettingChoice::word(name, &model.map_or_else(String::new, |of| of.model))
            })
            .collect();
        let mut entry = self.entry(
            key,
            Described {
                what: What::Provider,
                name: "provider",
                group: SettingGroup::Model,
                about: "Which of the configured providers answers.",
                kind: if names.is_empty() {
                    SettingKind::Fixed {
                        why: "No provider is configured.".to_string(),
                    }
                } else {
                    SettingKind::Choice(choices)
                },
                // Every configured provider is ready in a running
                // program, so it can move to another from its next
                // request.
                when: SettingWhen::AtOnce,
                resets: false,
            },
            None,
        );
        // With none named, the one that answers is still worth showing.
        if entry.value.is_none() {
            if let Some(name) = self.config.effective_default() {
                entry.value = Some(name.into());
                entry.shown = name.to_string();
                if names.len() == 1 {
                    entry.source = SettingSource::Because("the only one".to_string());
                }
            }
        }
        entry
    }

    fn of_provider(
        &self,
        held: Option<&NamedProviderConfig>,
        mark: &SettingProvider,
    ) -> Vec<SettingEntry> {
        let place = self.place(&mark.name);
        let of = |field: &str| place.key(field);
        let levels = held.map_or_else(
            || crate::llm::ReasoningEffort::ALL.to_vec(),
            NamedProviderConfig::reasoning_efforts,
        );
        let model = Described {
            what: What::Model,
            name: "model",
            group: SettingGroup::Model,
            about: "The model the provider is asked for.",
            kind: if place.model.is_some() {
                SettingKind::Fixed {
                    why: "This is a further model of its provider and is named by its own \
                          table. To use another, change the provider."
                        .to_string(),
                }
            } else {
                SettingKind::Text
            },
            when: SettingWhen::NextStart,
            resets: false,
        };
        let effort = Described {
            what: What::Effort {
                used: !levels.is_empty(),
            },
            name: "reasoning effort",
            group: SettingGroup::Model,
            about: "How much the model reasons before it answers, on a model that takes the \
                    setting.",
            kind: if levels.is_empty() {
                let model = held.map_or("The model", |held| held.model.as_str());
                SettingKind::Fixed {
                    why: format!(
                        "{model} takes no reasoning effort, so there is nothing for this to \
                         change."
                    ),
                }
            } else {
                SettingKind::Choice(
                    levels
                        .into_iter()
                        .map(|level| SettingChoice::word(level.as_str(), ""))
                        .collect(),
                )
            },
            when: SettingWhen::AtOnce,
            resets: true,
        };
        let temperature = Described {
            what: What::Temperature,
            name: "temperature",
            group: SettingGroup::Model,
            about: "How varied the model's wording is. Lower is steadier.",
            kind: if held.is_some_and(NamedProviderConfig::uses_chatgpt_plan) {
                SettingKind::Fixed {
                    why: "A ChatGPT plan takes no temperature, so there is nothing for this to \
                          change."
                        .to_string(),
                }
            } else {
                SettingKind::Decimal {
                    least: *TEMPERATURE.start(),
                    most: *TEMPERATURE.end(),
                }
            },
            when: SettingWhen::AtOnce,
            resets: true,
        };
        let answer_limit = Described {
            what: What::AnswerLimit,
            name: "answer limit",
            group: SettingGroup::Model,
            about: "The most tokens the model may write in one reply.",
            kind: SettingKind::Whole {
                least: 1,
                most: u64::from(u32::MAX),
            },
            when: SettingWhen::NextStart,
            resets: true,
        };
        let mut model = self.entry(of("model"), model, Some(mark));
        if let (Some(_), Some(held)) = (&place.model, held) {
            // The table's own name says it, not a key in it.
            model.value = Some(held.model.as_str().into());
            model.shown.clone_from(&held.model);
            model.source = SettingSource::File;
            model.loosens = false;
        }
        let taken = |entry: SettingEntry, has: bool| {
            if has {
                self.or_of_entry(entry, &place)
            } else {
                entry
            }
        };
        vec![
            model,
            taken(
                self.entry(of("reasoning_effort"), effort, Some(mark)),
                held.is_some_and(|held| held.reasoning_effort.is_some()),
            ),
            taken(self.entry(of("temperature"), temperature, Some(mark)), true),
            taken(self.entry(of("max_tokens"), answer_limit, Some(mark)), true),
            self.price(mark),
            self.api_key(held, mark),
        ]
    }

    /// Where the provider `name` is written. One the configuration does not
    /// have would be an entry.
    fn place(&self, name: &str) -> Place {
        self.config.place(name).unwrap_or_else(|| Place {
            entry: name.to_string(),
            model: None,
        })
    }

    /// A setting a further model leaves to its entry, with the entry's
    /// value and that it came from there.
    fn or_of_entry(&self, mut entry: SettingEntry, place: &Place) -> SettingEntry {
        let (Some(_), Some(field)) = (&place.model, entry.key.last()) else {
            return entry;
        };
        if lookup(self.held, &entry.key).is_some() {
            return entry;
        }
        let Some(value) = lookup(self.held, &place.entry_key(field)) else {
            return entry;
        };
        let what = match field.as_str() {
            "reasoning_effort" => What::Effort { used: true },
            "temperature" => What::Temperature,
            _ => What::AnswerLimit,
        };
        entry.shown = what.shown(Some(value));
        entry.value = Some(value.clone());
        entry.source = SettingSource::Because(place.entry.clone());
        entry
    }

    /// What the provider's tokens cost. A price the program set on the
    /// builder is not in the configuration and is not changed here.
    fn price(&self, mark: &SettingProvider) -> SettingEntry {
        let own = self.priced_by_program.contains(&mark.name);
        let mut entry = self.entry(
            self.place(&mark.name).key("pricing"),
            Described {
                what: What::Price,
                name: "price",
                group: SettingGroup::Model,
                about: "What this provider's tokens cost, in dollars per million: input, then \
                        output. A new price also counts for what a run used before it.",
                kind: if own {
                    SettingKind::Fixed {
                        why: "The program that started this run set the price.".to_string(),
                    }
                } else {
                    SettingKind::Price
                },
                when: self.caps_when(),
                resets: true,
            },
            Some(mark),
        );
        if own {
            entry.value = None;
            entry.shown = "set by the program".to_string();
            entry.source = SettingSource::Host;
            entry.next = None;
        } else {
            // Only one that goes down under a cap in dollars.
            entry.loosens = entry.value.is_some()
                && (self.capped_by_program.contains(&mark.name)
                    || loosening::capped_in_dollars(
                        self.held,
                        &mark.name,
                        &self.place(&mark.name).entry,
                    ));
        }
        entry
    }

    /// Whether a key is set and where it is read from. Never the key.
    fn api_key(&self, held: Option<&NamedProviderConfig>, mark: &SettingProvider) -> SettingEntry {
        let found = held.and_then(|held| key_source(held, self.is_set));
        SettingEntry {
            key: self.place(&mark.name).key("api_key"),
            name: "API key",
            group: SettingGroup::Model,
            about: "Whether the provider's key is set, and where it is read from.",
            value: None,
            shown: if found.is_some() { "set" } else { "not set" }.to_string(),
            source: found.unwrap_or(SettingSource::Default),
            kind: SettingKind::Fixed {
                why: "A key is never typed here or shown. Put it in the environment variable \
                      the configuration names with api_key_env."
                    .to_string(),
            },
            when: SettingWhen::NextStart,
            resets: false,
            next: None,
            loosens: false,
            provider: Some(mark.clone()),
        }
    }

    fn approval(&self) -> SettingEntry {
        let by_list = self
            .config
            .tool_policy
            .as_ref()
            .is_some_and(|policy| policy.allow.is_some());
        let mut entry = self.entry(
            key(["cli", "approval"]),
            Described {
                what: What::Approval { by_list },
                name: "approval",
                group: SettingGroup::Safety,
                about: "What happens when the model asks for a tool that can change something.",
                kind: if by_list {
                    // The configuration lists the tools that may run under
                    // [tool_policy] allow, and offers the model no others.
                    SettingKind::Choice(vec![
                        SettingChoice::word("ask", "runs the tools on your allow list"),
                        SettingChoice::word("auto", "the same: no other tool is offered"),
                        SettingChoice::word(
                            "deny",
                            "refuses every tool that can change something, listed or not",
                        ),
                    ])
                } else {
                    SettingKind::Choice(vec![
                        SettingChoice::word("ask", "shows you each change and waits for a yes"),
                        SettingChoice::word("auto", "runs every tool without asking"),
                        SettingChoice::word("deny", "refuses every tool that can change something"),
                    ])
                },
                when: SettingWhen::AtOnce,
                resets: false,
            },
            None,
        );
        let named = entry.value.as_ref().and_then(toml::Value::as_str);
        if by_list && named != Some("deny") {
            entry.source = SettingSource::File;
        } else if named.is_none() && self.refuses_by_default {
            entry.value = Some("deny".into());
            entry.shown = approval_shown("deny").to_string();
        }
        entry
    }

    fn sandbox(&self) -> SettingEntry {
        let section = self.config.sandbox.as_ref();
        let on = match section {
            Some(section) => section.enabled != Some(false),
            None => SANDBOX_BY_DEFAULT,
        };
        let own_profile = section.is_some_and(|section| {
            section.hardening.is_some()
                || section.limits.is_some()
                || section.env_allowlist.is_some()
                || section.paths.is_some()
        });
        let what = What::Sandbox { own_profile };
        let key = key(["sandbox", "enabled"]);
        let mut entry = self.entry(
            key.clone(),
            Described {
                what,
                name: "sandbox",
                group: SettingGroup::Safety,
                about: "Whether shell commands and file writes run in a sandbox.",
                kind: if !SANDBOX_BY_DEFAULT && section.is_none() {
                    SettingKind::Fixed {
                        why: "On this system the sandbox is off unless the configuration has \
                              a [sandbox] section that sets one up."
                            .to_string(),
                    }
                } else {
                    switch(
                        "commands and file writes run in a child process held to the workspace",
                        "commands run with everything you can reach",
                    )
                },
                when: SettingWhen::NextStart,
                resets: false,
            },
            None,
        );
        // A `[sandbox]` section turns the sandbox on without naming
        // `enabled`, so the value is what the section comes to.
        entry.value = Some(on.into());
        entry.shown = what.shown(entry.value.as_ref());
        if entry.source == SettingSource::Default && section.is_some() {
            entry.source = match self.source(&[key[0].clone()]) {
                SettingSource::Default => SettingSource::File,
                other => other,
            };
        }
        entry
    }

    fn provider_cap(&self, mark: &SettingProvider) -> SettingEntry {
        self.entry(
            key(["budget", "providers", &mark.name]),
            Described {
                what: What::SpendCap,
                name: "provider cap",
                group: SettingGroup::Safety,
                about: "The most a run may spend on this provider, in dollars, beside the spend \
                        cap on the whole run. What it spent before the cap was set counts too.",
                kind: SettingKind::Dollars,
                when: self.caps_when(),
                resets: true,
            },
            Some(mark),
        )
    }

    fn token_cap(&self, mark: &SettingProvider) -> SettingEntry {
        self.entry(
            key(["budget", "provider_tokens", &mark.name]),
            Described {
                what: What::TokenCap,
                name: "token cap",
                group: SettingGroup::Safety,
                about: "The most tokens a run may use on this provider, for one that is paid \
                        for by plan and not by price. What it used before the cap was set counts too.",
                kind: SettingKind::Tokens,
                when: self.caps_when(),
                resets: true,
            },
            Some(mark),
        )
    }

    /// The cap in tokens on all the providers of a ChatGPT sign-in.
    fn sign_in_cap(&self) -> SettingEntry {
        self.entry(
            key(["budget", "chatgpt_tokens"]),
            Described {
                what: What::TokenCap,
                name: "sign-in cap",
                group: SettingGroup::Safety,
                about: "The most tokens a run may use on all the providers of your ChatGPT \
                        sign-in together. What they used before the cap was set counts too. \
                        Use of your plan outside the run is not seen.",
                kind: SettingKind::Tokens,
                when: self.caps_when(),
                resets: true,
            },
            None,
        )
    }

    /// Whether a cap in dollars lets past what it cannot count.
    fn allow_unpriced(&self) -> SettingEntry {
        self.entry(
            key(["budget", "allow_unpriced"]),
            Described {
                what: What::AllowUnpriced,
                name: "unpriced providers",
                group: SettingGroup::Safety,
                about: "Whether a provider with neither prices nor a cap in tokens may be used \
                        under a cap in dollars, which cannot count what it costs.",
                kind: switch(
                    "it may, and what it costs is not counted",
                    "a run does not start with one",
                ),
                when: self.caps_when(),
                resets: true,
            },
            None,
        )
    }

    fn window(&self, held: Option<&NamedProviderConfig>, mark: &SettingProvider) -> SettingEntry {
        let mut entry = self.entry(
            self.place(&mark.name).key("context_window_tokens"),
            Described {
                what: What::Window,
                name: "window",
                group: SettingGroup::Context,
                about: "How many tokens of conversation the model is sent at most.",
                kind: SettingKind::Whole {
                    least: 1024,
                    most: 100_000_000,
                },
                when: Self::limit_when(self.limits_live.windows),
                resets: true,
            },
            Some(mark),
        );
        let section = self
            .config
            .context
            .as_ref()
            .and_then(|context| context.max_tokens);
        let own = held.and_then(|held| held.context_window_tokens);
        if let (None, Some(size)) = (own, section) {
            entry.value = i64::try_from(size).ok().map(toml::Value::Integer);
            entry.shown = What::Window.shown(entry.value.as_ref());
            entry.source = SettingSource::Because("[context] max_tokens".to_string());
        }
        entry
    }
}

/// Puts the names of providers in the order a list has them: each entry,
/// then its further models. `services` has the entry of each of those.
pub(crate) fn by_service(names: &mut [String], services: &BTreeMap<String, String>) {
    names.sort_unstable_by(|one, other| {
        let place = |name: &String| {
            let service = services.get(name).unwrap_or(name).clone();
            (service != *name, name.clone(), service)
        };
        let ((a, a_name, a_service), (b, b_name, b_service)) = (place(one), place(other));
        (a_service, a, a_name).cmp(&(b_service, b, b_name))
    });
}

/// The list of settings for a configuration.
pub(crate) fn listed(facts: &Facts<'_>) -> Vec<SettingEntry> {
    let config = facts.config;
    // A further model is a provider here, as it is in a runtime.
    let all = config.clone().expanded().providers;
    let services = config.services();
    let mut names: Vec<String> = all.keys().cloned().collect();
    by_service(&mut names, &services);
    let in_force = config.effective_default();
    let marked: Vec<(SettingProvider, &NamedProviderConfig)> = names
        .iter()
        .filter_map(|name| {
            let mark = SettingProvider {
                name: name.clone(),
                in_force: in_force == Some(name.as_str()),
            };
            Some((mark, all.get(name)?))
        })
        .collect();

    let mut entries = vec![facts.default_provider(&names)];
    for (mark, held) in &marked {
        entries.extend(facts.of_provider(Some(held), mark));
    }
    entries.push(facts.approval());
    entries.push(facts.sandbox());
    entries.push(facts.entry(
        key(["budget", "total_usd"]),
        Described {
            what: What::SpendCap,
            name: "spend cap",
            group: SettingGroup::Safety,
            about: "The most a run may spend, in dollars, at the prices in the configuration. \
                    What it spent before the cap was set counts too.",
            kind: SettingKind::Dollars,
            when: facts.caps_when(),
            resets: true,
        },
        None,
    ));
    entries.extend(marked.iter().map(|(mark, _)| facts.provider_cap(mark)));
    entries.extend(marked.iter().map(|(mark, _)| facts.token_cap(mark)));
    // Only where it would hold something, or is set and holds nothing.
    let capped = config
        .budget
        .as_ref()
        .is_some_and(|budget| budget.chatgpt_tokens.is_some());
    if capped || facts.on_sign_in || marked.iter().any(|(_, held)| held.uses_chatgpt_plan()) {
        entries.push(facts.sign_in_cap());
    }
    // It says something only of a cap in dollars, and a budget with
    // nothing else in it is none.
    if config.budget.as_ref().is_some_and(|budget| {
        budget.allow_unpriced.is_some()
            || budget.total_usd.is_some()
            || !budget.providers.is_empty()
    }) {
        entries.push(facts.allow_unpriced());
    }
    entries.extend(
        marked
            .iter()
            .map(|(mark, held)| facts.window(Some(held), mark)),
    );
    entries.push(facts.entry(
        key(["context", "auto_compact"]),
        Described {
            what: What::Summaries,
            name: "summaries",
            group: SettingGroup::Context,
            about: "Whether a long conversation is summarized when the window fills, instead \
                    of its oldest messages being left out.",
            kind: switch(
                "an extra request to the model writes the summary",
                "the oldest messages are left out",
            ),
            when: Facts::limit_when(facts.limits_live.summaries),
            resets: true,
        },
        None,
    ));
    entries.push(facts.entry(
        key(["defaults", "date_in_prompt"]),
        Described {
            what: What::DateLine,
            name: "today's date",
            group: SettingGroup::Context,
            about: "Whether the instructions the model is sent end with a line naming \
                    today's date.",
            kind: switch(
                "the model knows what day it is",
                "the model is sent the same instructions on any day",
            ),
            when: SettingWhen::NextStart,
            resets: true,
        },
        None,
    ));
    entries.push(facts.entry(
        key(["cli", "agents_md"]),
        Described {
            what: What::AgentsMd,
            name: "AGENTS.md",
            group: SettingGroup::Chat,
            about: "Whether the workspace's AGENTS.md files are given to the model as \
                    instructions.",
            kind: switch("used", "ignored"),
            when: SettingWhen::NextStart,
            resets: true,
        },
        None,
    ));
    entries.push(facts.entry(
        key(["defaults", "max_tool_rounds"]),
        Described {
            what: What::ToolRounds,
            name: "tool rounds",
            group: SettingGroup::Chat,
            about: "How many times in one turn the model may call tools and read the results.",
            kind: SettingKind::Whole {
                least: 1,
                most: 100_000,
            },
            when: Facts::limit_when(facts.limits_live.tool_rounds),
            resets: true,
        },
        None,
    ));
    entries.push(facts.entry(
        key(["defaults", "max_repeated_rounds"]),
        Described {
            what: What::RepeatedRounds,
            name: "repeated rounds",
            group: SettingGroup::Chat,
            about: "How many times in a row a turn may make the same tool calls and get the \
                    same results before it is stopped. 0 never stops it.",
            kind: SettingKind::Whole {
                least: 0,
                most: 100_000,
            },
            when: Facts::limit_when(facts.limits_live.repeated_rounds),
            resets: true,
        },
        None,
    ));
    entries.push(facts.entry(
        key(["cli", "record_chat_max_mb"]),
        Described {
            what: What::RecordsLimit,
            name: "turn records",
            group: SettingGroup::Chat,
            about: "The most the records of every chat's turns may take together, in \
                    MB. Past it the oldest are removed, never those of a chat that is \
                    open. 0 means no limit.",
            kind: SettingKind::Whole {
                least: 0,
                most: 1_048_576,
            },
            when: SettingWhen::NextStart,
            resets: true,
        },
        None,
    ));
    entries.push(facts.entry(
        key(["cli", "keep_changes"]),
        Described {
            what: What::KeepChanges,
            name: "file copies",
            group: SettingGroup::Chat,
            about: "Whether a chat keeps a copy of each file before a tool changes it, so \
                    that going back can undo the change.",
            kind: switch(
                "the copies hold what was in the files, keys included",
                "going back leaves the files as they are",
            ),
            when: SettingWhen::NextStart,
            resets: true,
        },
        None,
    ));
    entries.push(facts.entry(
        key(["cli", "keep_changes_max_mb"]),
        Described {
            what: What::ChangesLimit,
            name: "copies limit",
            group: SettingGroup::Chat,
            about: "The most the file copies of every chat may take together, in MB. Past \
                    it those of the oldest turns are removed, so a lower limit can take \
                    away what going back would undo. 0 means no limit.",
            kind: SettingKind::Whole {
                least: 0,
                most: 1_048_576,
            },
            when: SettingWhen::NextStart,
            resets: true,
        },
        None,
    ));
    entries.push(facts.entry(
        key(["cli", "suggestions"]),
        Described {
            what: What::Suggestions,
            name: "suggestions",
            group: SettingGroup::Chat,
            about: "Whether a chat asks the model for suggestions, such as the check /case \
                    proposes for a turn.",
            kind: switch(
                "each suggestion is a request of its own and counts toward spend",
                "/case takes the check you write",
            ),
            when: SettingWhen::NextStart,
            resets: true,
        },
        None,
    ));
    entries.push(facts.entry(
        key(["cli", "notify"]),
        Described {
            what: What::Notify,
            name: "notify",
            group: SettingGroup::Chat,
            about: "Whether a chat calls you back when you are in another window: an answer \
                    is needed, or long work is done.",
            kind: switch(
                "with a notification or the bell, and a mark in the title",
                "the chat waits quietly",
            ),
            when: SettingWhen::NextStart,
            resets: true,
        },
        None,
    ));
    entries.push(facts.entry(
        key(["web_search", "latest_release"]),
        Described {
            what: What::Releases,
            name: "latest releases",
            group: SettingGroup::Chat,
            about: "Whether the model is offered latest_release, which reads a project's \
                    latest release from GitHub's public API.",
            kind: switch(
                "the model can look up a project's current version",
                "the tool is not offered",
            ),
            when: SettingWhen::NextStart,
            resets: true,
        },
        None,
    ));
    entries
}

/// The entries kept under the provider called `name`, whether or not the
/// configuration has it: a list for one provider shows its rows either
/// way.
pub(crate) fn for_provider(facts: &Facts<'_>, name: &str) -> Vec<SettingEntry> {
    let held = facts.config.provider_named(name);
    let held = held.as_ref();
    let mark = SettingProvider {
        name: name.to_string(),
        in_force: true,
    };
    let mut entries = facts.of_provider(held, &mark);
    entries.push(facts.provider_cap(&mark));
    entries.push(facts.token_cap(&mark));
    entries.push(facts.window(held, &mark));
    entries
}

/// Where a provider's key is read from, in the order a launch tries them.
/// `is_set` says whether an environment variable holds something.
pub(crate) fn key_source(
    provider: &NamedProviderConfig,
    is_set: impl Fn(&str) -> bool,
) -> Option<SettingSource> {
    if let Some(variable) = provider.api_key_env.as_deref().filter(|name| is_set(name)) {
        return Some(SettingSource::Environment(variable.to_string()));
    }
    let standard = match provider.provider_type.to_lowercase().as_str() {
        "anthropic" => Some("ANTHROPIC_API_KEY"),
        "openai" => Some("OPENAI_API_KEY"),
        _ => None,
    };
    if let Some(variable) = standard.filter(|name| is_set(name)) {
        return Some(SettingSource::Environment(variable.to_string()));
    }
    if let Some(path) = &provider.api_key_file {
        return Some(SettingSource::Because(format!(
            "the file {}",
            path.display()
        )));
    }
    provider.api_key.as_ref().map(|_| SettingSource::File)
}
