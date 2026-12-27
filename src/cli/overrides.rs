//! One invocation owns one config overlay. Apply it before deserialization so
//! file values and CLI values go through the same types and invariants.

use super::error::CliError;
use super::runtime::resolve_db_path;
use crate::config::project_config::{self, Held};
use crate::config::records::ConfigRecords;
use crate::config::{self, ActonAIConfig};
use crate::memory::FactStoreConfig;
use crate::secrets::SecretSource;
use clap::{Arg, ArgAction, ArgMatches, Args, Command, FromArgMatches};
use serde::Deserialize;
use std::fmt;
use std::path::{Path, PathBuf};
use toml::{Table, Value};

/// Transient changes to the selected TOML document.
#[derive(Default)]
pub struct ConfigOverrides {
    /// Config assignments, in order of appearance.
    pub set: Vec<String>,

    /// Config keys to remove before applying assignments.
    pub unset: Vec<String>,

    /// Whether the person agreed, for this run, to whatever the folder's
    /// own file says. Set from `--trust-project-config`, not by clap here.
    pub trust_project: bool,

    /// The folder for locks and agreements about configuration files, for
    /// a program that runs these commands and must stay out of the
    /// person's own. No argument sets it. See
    /// [`ActonAIBuilder::config_records_in`](crate::facade::ActonAIBuilder::config_records_in).
    pub config_records: Option<PathBuf>,
}

// Clap propagates the deepest occurrence of a global argument, dropping
// earlier values when a repeatable flag appears on both sides of a command.
// Collect local arguments at each level instead, in command-line order.
pub(super) fn command_args(cmd: Command) -> Command {
    match cmd.get_name() {
        "chat" | "run-job" | "heartbeat" | "config" => ConfigOverrides::augment_args(cmd),
        "session" => session_args(cmd),
        _ => cmd,
    }
}

fn session_args(cmd: Command) -> Command {
    ConfigOverrides::augment_args(cmd)
        .mut_arg("set", |arg| {
            arg.help("Select a database with persistence.db_path=PATH")
        })
        .mut_arg("unset", |arg| {
            arg.help("Ignore persistence.db_path for this call")
        })
        .mut_subcommands(session_args)
}

impl Args for ConfigOverrides {
    fn augment_args(cmd: Command) -> Command {
        cmd.arg(
            Arg::new("set")
                .long("set")
                .value_name("PATH=VALUE")
                .action(ArgAction::Append)
                .help(
                    "Set a dotted config key for this call (repeatable). Use TOML or plain \
                       strings, e.g. --set providers.local.seed=43",
                ),
        )
        .arg(
            Arg::new("unset")
                .long("unset")
                .value_name("PATH")
                .action(ArgAction::Append)
                .help("Remove a configured key before applying --set (repeatable)"),
        )
    }

    fn augment_args_for_update(cmd: Command) -> Command {
        Self::augment_args(cmd)
    }
}

impl FromArgMatches for ConfigOverrides {
    fn from_arg_matches(matches: &ArgMatches) -> Result<Self, clap::Error> {
        let mut settings = Self::default();
        settings.update_from_arg_matches(matches)?;
        Ok(settings)
    }

    fn update_from_arg_matches(&mut self, matches: &ArgMatches) -> Result<(), clap::Error> {
        for (id, changes) in [("set", &mut self.set), ("unset", &mut self.unset)] {
            // Commands without config overrides have neither argument.
            if let Ok(Some(values)) = matches.try_get_many::<String>(id) {
                changes.extend(values.cloned());
            }
        }
        if let Some((_, child)) = matches.subcommand() {
            self.update_from_arg_matches(child)?;
        }
        Ok(())
    }
}

// Values may include credentials or private prompts.
impl fmt::Debug for ConfigOverrides {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConfigOverrides")
            .field("set", &self.set.len())
            .field("unset", &self.unset.len())
            .finish()
    }
}

/// The selected config and invocation-local overrides. Pass an optional
/// config path directly to run a command without any overrides.
#[derive(Clone, Copy, Debug)]
pub struct ConfigSource<'a> {
    pub(super) explicit: Option<&'a PathBuf>,
    overrides: &'a ConfigOverrides,
    /// The mark of the folder's file as the person was shown it and
    /// answered. A run goes on with settings held back only for that
    /// text; without an answer such a run stops and says what was held.
    answered: Option<blake3::Hash>,
}

/// The selected file, read once.
#[derive(Default)]
struct FileRead {
    /// The text as it was on disk, when there is a file.
    text: Option<String>,
    /// The file as a table, without what was held back.
    table: Table,
    /// What was held back, when it is the folder's own file and the
    /// person has not agreed to it.
    held: Vec<Held>,
}

impl<'a> From<Option<&'a PathBuf>> for ConfigSource<'a> {
    fn from(explicit: Option<&'a PathBuf>) -> Self {
        static EMPTY: ConfigOverrides = ConfigOverrides {
            set: Vec::new(),
            unset: Vec::new(),
            trust_project: false,
            config_records: None,
        };
        Self::new(explicit, &EMPTY)
    }
}

impl<'a> ConfigSource<'a> {
    /// Select a config file and transient edits for a command. Passing
    /// `None` uses the usual project and XDG search paths.
    #[must_use]
    pub fn new(explicit: Option<&'a PathBuf>, overrides: &'a ConfigOverrides) -> Self {
        Self {
            explicit,
            overrides,
            answered: None,
        }
    }

    /// Where locks and agreements about configuration files are kept.
    pub(crate) fn records(self) -> ConfigRecords {
        ConfigRecords::kept_in_or_own(self.config_records())
    }

    /// The folder named for them, if one was.
    pub(crate) fn config_records(self) -> Option<&'a Path> {
        self.overrides.config_records.as_deref()
    }

    /// Reads the selected file once. Everything a command then shows,
    /// remembers or loads comes from this one text, with what the folder's
    /// own file may not decide alone taken out. Nothing is taken out of a
    /// file the person named, agreed to, or accepted for this run.
    fn read(self, resolved: Option<&Path>) -> Result<FileRead, CliError> {
        let Some(path) = resolved.filter(|path| path.exists()) else {
            return Ok(FileRead::default());
        };
        let text = std::fs::read_to_string(path).map_err(|e| {
            CliError::configuration(format!("cannot read config {}: {e}", path.display()))
        })?;
        let table = parse_table(path, &text)?;
        let whole = FileRead {
            text: Some(text),
            table,
            held: Vec::new(),
        };
        if self.explicit.is_some() || !project_config::is_the_folders_file(path) {
            return Ok(whole);
        }
        if self.overrides.trust_project || project_config::agreed_by_environment() {
            return Ok(whole);
        }
        let mut kept = whole.table.clone();
        let held = project_config::hold_back(&mut kept, &project_config::folder_of(path));
        if held.is_empty()
            || project_config::is_agreed(&self.records(), path, whole.text.as_deref().unwrap_or(""))
        {
            return Ok(whole);
        }
        Ok(FileRead {
            table: kept,
            held,
            ..whole
        })
    }

    /// Settles, with the person at the terminal, what the folder's own
    /// file may decide. A yes is remembered for the text that was shown.
    /// After a no the run goes on with those settings held back. Either
    /// way the answer is for that text only: a file that reads otherwise
    /// when it is loaded stops the run.
    pub(crate) fn asked(mut self) -> Result<Self, CliError> {
        let resolved = self.resolve();
        let read = self.read(resolved.as_deref())?;
        let (Some(path), Some(text)) = (resolved.as_deref(), read.text.as_deref()) else {
            return Ok(self);
        };
        if read.held.is_empty() {
            return Ok(self);
        }
        if project_config::ask(&read.held) {
            project_config::remember(&self.records(), path, text).map_err(|error| {
                CliError::configuration(format!("cannot remember your answer: {error}"))
            })?;
        }
        self.answered = Some(project_config::mark(path, text));
        Ok(self)
    }

    pub(in crate::cli) fn resolve(self) -> Option<PathBuf> {
        self.explicit.cloned().or_else(|| {
            config::search_paths()
                .into_iter()
                .find(|path| path.exists())
        })
    }

    pub(super) fn load(self) -> Result<(ActonAIConfig, Option<PathBuf>), CliError> {
        self.load_or_list(false)
            .map(|(config, resolved, _)| (config, resolved))
    }

    /// The settings as a command that only shows them reads them. Nothing
    /// is run on them, so settings of the folder's file that are held back
    /// do not stop it: they are left out, as they are for a run, and
    /// returned so that the listing can mark them.
    pub(super) fn listed(self) -> Result<(ActonAIConfig, Option<PathBuf>, Vec<Held>), CliError> {
        self.load_or_list(true)
    }

    fn load_or_list(
        self,
        only_shown: bool,
    ) -> Result<(ActonAIConfig, Option<PathBuf>, Vec<Held>), CliError> {
        let resolved = self.resolve();
        let read = self.read(resolved.as_deref())?;
        if !read.held.is_empty() && !only_shown {
            // Held settings stop a run, unless the person was shown this
            // very text and answered.
            let this_text = resolved
                .as_deref()
                .zip(read.text.as_deref())
                .map(|(path, text)| project_config::mark(path, text));
            match self.answered {
                Some(answered) if Some(answered) == this_text => {}
                Some(_) => {
                    return Err(CliError::configuration(
                        project_config::changed_since_asked(),
                    ))
                }
                None => return Err(CliError::configuration(project_config::refusal(&read.held))),
            }
            tracing::warn!(
                held = %read.held.iter().map(|item| item.key.as_str()).collect::<Vec<_>>().join(", "),
                "settings of the folder's acton-ai.toml are held back until you agree to them"
            );
        }
        let untouched = read.held.is_empty() && self.overrides.is_empty();
        let loaded = match (resolved.as_deref(), read.text.as_deref()) {
            // The text as it was read, so that a mistake is reported
            // against the file's own lines.
            (Some(path), Some(text)) if untouched => config::from_str(text).map_err(|e| {
                CliError::configuration(format!(
                    "failed to load config from {}: {e}",
                    path.display()
                ))
            }),
            (None, _) if untouched => Ok(ActonAIConfig::default()),
            _ => self.overrides.apply(read.table),
        };
        let mut config = loaded.map_err(|error| {
            if read.held.is_empty() {
                return error;
            }
            // What is left may not stand without what was held.
            CliError::configuration(format!(
                "{error}\nThese settings of ./acton-ai.toml were held back because you have not \
                 agreed to them:\n{}",
                project_config::describe(&read.held)
            ))
        })?;
        resolve_persistence(&mut config, resolved.as_deref());
        Ok((config, resolved, read.held))
    }

    /// Where the values of this invocation came from: the file that was
    /// read, as it is on disk, and the keys `--set` and `--unset` named.
    /// What [`load`](Self::load) returns says what the settings are; this
    /// says which of them the file holds and which the command line gave.
    pub(super) fn origins(self) -> Result<Origins, CliError> {
        let file = self.resolve();
        // A setting that is held back is not a value the run has.
        let in_file = self.read(file.as_deref())?.table;
        let mut overridden = Vec::new();
        for assignment in &self.overrides.set {
            if let Some((key, _)) = split_assignment(assignment) {
                overridden.push(key_parts(key)?);
            }
        }
        for key in &self.overrides.unset {
            overridden.push(key_parts(key)?);
        }
        Ok(Origins {
            file,
            in_file,
            overridden,
        })
    }

    /// Session recovery must still work if an unrelated provider or job has
    /// an invalid setting. Only read and validate the persistence table.
    pub(super) fn session_db(self) -> Result<String, CliError> {
        Ok(resolve_db_path(self.explicit, &self.persistence()?))
    }

    /// Where project facts are kept, read with the same care.
    pub(super) fn fact_store(self) -> Result<FactStoreConfig, CliError> {
        let named = self.explicit.map(PathBuf::as_path);
        Ok(FactStoreConfig::shared(&self.persistence()?, named))
    }

    /// The keys this person's runs use, for a command that writes down what
    /// they typed, and whether one of the providers uses the ChatGPT
    /// sign-in. Nothing is run on the settings, so those of a folder's file
    /// that are held back do not stop it.
    pub(super) fn secrets(self) -> Result<(SecretSource, bool), CliError> {
        let (mut config, ..) = self.listed()?;
        if config.providers.is_empty() {
            crate::cli::first_run::provider_a_run_would_use(&mut config);
        }
        let signs_in = config
            .providers
            .values()
            .any(|provider| provider.provider_type.eq_ignore_ascii_case("chatgpt"));
        Ok((SecretSource::from_config(&config), signs_in))
    }

    /// The configuration's persistence table, and nothing else of it.
    fn persistence(self) -> Result<ActonAIConfig, CliError> {
        if !self.overrides.session_only() {
            return Err(CliError::request(
                "this command supports --set and --unset only for persistence.db_path and \
                 persistence.memory_path",
            ));
        }
        let resolved = self.resolve();
        let mut table = if self.overrides.unset.is_empty() && !self.overrides.set.is_empty() {
            // An explicit database path also permits recovery from broken TOML.
            Table::new()
        } else {
            let read = self.read(resolved.as_deref().filter(|p| p.exists()))?;
            // A project does not move the person's chats or their memory
            // unless they agreed to its file, here as in a chat.
            let mut held = read.held;
            held.retain(|item| item.key.starts_with("persistence."));
            if !held.is_empty() {
                return Err(CliError::configuration(project_config::refusal(&held)));
            }
            read.table
        };
        table.retain(|k, _| k == "persistence");
        let mut config = self.overrides.apply(table)?;
        resolve_persistence(&mut config, resolved.as_deref());
        Ok(config)
    }
}

/// Where an invocation's settings came from. See [`ConfigSource::origins`].
#[derive(Debug, Clone, Default)]
pub(crate) struct Origins {
    /// The configuration file that was read, when there was one.
    pub(super) file: Option<PathBuf>,
    /// That file as written, before any override.
    pub(super) in_file: Table,
    /// The keys `--set` or `--unset` changed for this invocation.
    pub(super) overridden: Vec<Vec<String>>,
}

impl Origins {
    /// Whether the file itself gives `key` a value.
    pub(super) fn file_has(&self, key: &[String]) -> bool {
        let Some((field, parents)) = key.split_last() else {
            return false;
        };
        let mut table = &self.in_file;
        for parent in parents {
            match table.get(parent).and_then(Value::as_table) {
                Some(inner) => table = inner,
                None => return false,
            }
        }
        table.contains_key(field)
    }

    /// What the file itself gives `key`, before any override.
    pub(super) fn in_file(&self, key: &[&str]) -> Option<&Value> {
        let (field, parents) = key.split_last()?;
        let mut table = &self.in_file;
        for parent in parents {
            table = table.get(*parent).and_then(Value::as_table)?;
        }
        table.get(*field)
    }

    /// The file as this run finds it, whatever its flags were.
    pub(super) fn without_overrides(&self) -> Self {
        Self {
            overridden: Vec::new(),
            ..self.clone()
        }
    }

    /// This run wrote `edits` to the file.
    pub(super) fn wrote(&mut self, edits: &[crate::config::config_file::Edit]) {
        let after = toml::to_string(&self.in_file)
            .ok()
            .and_then(|text| crate::config::config_file::edited(&text, edits).ok())
            .and_then(|text| text.parse().ok());
        if let Some(after) = after {
            self.in_file = after;
        }
    }

    /// Whether `--set` or `--unset` named `key`, or a table it is in.
    pub(super) fn overrode(&self, key: &[String]) -> bool {
        self.overridden
            .iter()
            .any(|changed| key.starts_with(changed))
    }
}

fn resolve_persistence(config: &mut ActonAIConfig, path: Option<&Path>) {
    if let Some(persistence) = config.persistence.as_mut() {
        persistence.resolve_path(path.and_then(Path::parent).unwrap_or(Path::new("")));
    }
}

fn parse_table(path: &Path, text: &str) -> Result<Table, CliError> {
    toml::from_str(text).map_err(|e| {
        CliError::configuration(format!(
            "cannot parse config {}: {}",
            path.display(),
            e.message()
        ))
    })
}

impl ConfigOverrides {
    pub(super) fn is_empty(&self) -> bool {
        self.set.is_empty() && self.unset.is_empty()
    }

    fn session_only(&self) -> bool {
        let is_db = |key: &str| {
            key_parts(key).is_ok_and(|p| {
                p == ["persistence", "db_path"] || p == ["persistence", "memory_path"]
            })
        };
        self.set
            .iter()
            .all(|item| split_assignment(item).is_some_and(|(key, _)| is_db(key)))
            && self.unset.iter().all(|key| is_db(key))
    }

    fn apply(&self, mut table: Table) -> Result<ActonAIConfig, CliError> {
        for key in &self.unset {
            change(&mut table, key, None)?;
        }
        let mut changed = Vec::with_capacity(self.set.len());
        for assignment in &self.set {
            let (key, raw) = split_assignment(assignment).ok_or_else(|| {
                CliError::configuration("--set requires a dotted PATH=VALUE assignment")
            })?;
            let value = parse_value(key, raw)?;
            changed.push(change(&mut table, key, Some(value))?);
        }
        decode(table, &changed)
    }
}

/// Find the first equals sign outside a quoted TOML key. Leave the value
/// untouched, including further equals signs in plain strings and tables.
fn split_assignment(input: &str) -> Option<(&str, &str)> {
    let mut quote = None;
    let mut chars = input.char_indices();
    while let Some((index, ch)) = chars.next() {
        match (quote, ch) {
            (None, '=') => return Some((&input[..index], &input[index + 1..])),
            (None, '"' | '\'') => quote = Some(ch),
            (Some('"'), '\\') => {
                chars.next();
            }
            (Some(delimiter), _) if ch == delimiter => quote = None,
            _ => {}
        }
    }
    None
}

fn parse_value(key: &str, raw: &str) -> Result<Value, CliError> {
    let text = raw.trim();
    match Value::deserialize(toml::de::ValueDeserializer::new(text)) {
        Ok(value) => Ok(value),
        // Never silently convert a malformed TOML collection or quoted string.
        Err(_) if text.starts_with(['[', '{', '"', '\'']) => Err(CliError::configuration(format!(
            "invalid TOML value for --set {key}"
        ))),
        Err(_) => Ok(Value::String(raw.to_owned())),
    }
}

/// Let the TOML parser handle quoted path segments (for example a model name
/// containing a dot). Require exactly one key, with no second assignment.
fn key_parts(key: &str) -> Result<Vec<String>, CliError> {
    let bad_path = || CliError::configuration(format!("invalid config path '{key}'"));
    if key.contains(['\r', '\n']) {
        return Err(bad_path());
    }
    let mut table: Table = toml::from_str(&format!("{key} = true")).map_err(|_| bad_path())?;
    let mut parts = Vec::new();
    loop {
        if table.len() != 1 {
            return Err(bad_path());
        }
        let (part, entry) = table.into_iter().next().ok_or_else(bad_path)?;
        parts.push(part);
        match entry {
            Value::Table(nested) => table = nested,
            Value::Boolean(true) => return Ok(parts),
            _ => return Err(bad_path()),
        }
    }
}

fn change(table: &mut Table, key: &str, value: Option<Value>) -> Result<Vec<String>, CliError> {
    let parts = key_parts(key)?;
    let (field, parents) = parts
        .split_last()
        .ok_or_else(|| CliError::configuration("empty config path"))?;
    let mut target = table;
    for name in parents {
        target = target
            .entry(name.clone())
            .or_insert_with(|| Value::Table(Table::new()))
            .as_table_mut()
            .ok_or_else(|| {
                CliError::configuration(format!("cannot traverse a non-table in '{key}'"))
            })?;
    }
    if let Some(value) = value {
        target.insert(field.clone(), value);
    } else if target.remove(field).is_none() {
        return Err(CliError::configuration(format!(
            "--unset path '{key}' does not exist"
        )));
    }
    Ok(parts)
}

/// Compare real path segments, ignoring serde's Option/newtype wrappers.
fn ignored_parts(mut path: &serde_ignored::Path<'_>) -> Vec<String> {
    use serde_ignored::Path;
    let mut parts = Vec::new();
    loop {
        match path {
            Path::Root => break,
            Path::Map { parent, key } => {
                parts.push(key.clone());
                path = parent;
            }
            Path::Seq { parent, .. }
            | Path::Some { parent }
            | Path::NewtypeStruct { parent }
            | Path::NewtypeVariant { parent } => path = parent,
        }
    }
    parts.reverse();
    parts
}

/// Reject ignored fields added by an override, preserving compatibility for
/// older files with unrelated, retired options. Report paths without values.
fn decode(table: Table, changed: &[Vec<String>]) -> Result<ActonAIConfig, CliError> {
    let mut unknown = None;
    let mut ignored = |path: serde_ignored::Path<'_>| {
        let key = ignored_parts(&path);
        for requested in changed {
            if requested.starts_with(&key) {
                unknown = Some(requested.join("."));
            } else if key.starts_with(requested) {
                unknown = Some(key.join("."));
            }
        }
    };
    let input = serde_ignored::Deserializer::new(Value::Table(table), &mut ignored);
    let config = serde_path_to_error::deserialize(input);
    if let Some(key) = unknown {
        return Err(CliError::configuration(format!(
            "unknown --set configuration key '{key}'"
        )));
    }
    config.map_err(|e| {
        let path = e.path();
        let message = e.inner().message();
        let detail = if message.starts_with("job '")
            || message.starts_with("invalid configuration for 'extra_body'")
            || message.starts_with("missing field")
            || message.starts_with("unknown field")
            || message == "expected a finite number"
        {
            message.to_owned()
        } else if let Some((_, expected)) = message.rsplit_once(", expected ") {
            format!("expected {expected}")
        } else {
            "check the field name and TOML type".to_owned()
        };
        CliError::configuration(format!("invalid setting at {path}: {detail}"))
    })
}
