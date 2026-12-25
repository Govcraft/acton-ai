//! One invocation owns one config overlay. Apply it before deserialization so
//! file values and CLI values go through the same types and invariants.

use super::error::CliError;
use super::runtime::resolve_db_path;
use crate::config::{self, ActonAIConfig};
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
}

impl<'a> From<Option<&'a PathBuf>> for ConfigSource<'a> {
    fn from(explicit: Option<&'a PathBuf>) -> Self {
        static EMPTY: ConfigOverrides = ConfigOverrides {
            set: Vec::new(),
            unset: Vec::new(),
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
        }
    }

    fn resolve(self) -> Option<PathBuf> {
        self.explicit.cloned().or_else(|| {
            config::search_paths()
                .into_iter()
                .find(|path| path.exists())
        })
    }

    pub(super) fn load(self) -> Result<(ActonAIConfig, Option<PathBuf>), CliError> {
        let resolved = self.resolve();
        let mut config = if self.overrides.is_empty() {
            match resolved.as_deref() {
                Some(path) => config::from_path(path).map_err(|e| {
                    CliError::configuration(format!(
                        "failed to load config from {}: {e}",
                        path.display()
                    ))
                })?,
                None => ActonAIConfig::default(),
            }
        } else {
            self.overrides.apply(read_table(resolved.as_deref())?)?
        };
        resolve_persistence(&mut config, resolved.as_deref());
        Ok((config, resolved))
    }

    /// Where the values of this invocation came from: the file that was
    /// read, as it is on disk, and the keys `--set` and `--unset` named.
    /// What [`load`](Self::load) returns says what the settings are; this
    /// says which of them the file holds and which the command line gave.
    pub(super) fn origins(self) -> Result<Origins, CliError> {
        let file = self.resolve();
        let in_file = read_table(file.as_deref().filter(|path| path.exists()))?;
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
        if !self.overrides.session_only() {
            return Err(CliError::request(
                "session supports --set and --unset only for persistence.db_path",
            ));
        }
        let resolved = self.resolve();
        let mut table = if self.overrides.unset.is_empty() && !self.overrides.set.is_empty() {
            // An explicit database path also permits recovery from broken TOML.
            Table::new()
        } else {
            read_table(resolved.as_deref().filter(|p| p.exists()))?
        };
        table.retain(|k, _| k == "persistence");
        let mut config = self.overrides.apply(table)?;
        resolve_persistence(&mut config, resolved.as_deref());
        Ok(resolve_db_path(self.explicit, &config))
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

fn read_table(path: Option<&Path>) -> Result<Table, CliError> {
    let Some(path) = path else {
        return Ok(Table::new());
    };
    let text = std::fs::read_to_string(path).map_err(|e| {
        CliError::configuration(format!("cannot read config {}: {e}", path.display()))
    })?;
    toml::from_str(&text).map_err(|e| {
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
        let is_db = |key: &str| key_parts(key).is_ok_and(|p| p == ["persistence", "db_path"]);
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
