//! Which settings there are, what each is now, and where that came from.

use std::path::{Path, PathBuf};

use super::propose::{Context, ProviderFacts};
use super::{Choice, ConversationSettings, Entry, Group, Id, Kind, Sheet, Source, When};
use crate::cli::overrides::Origins;
use crate::cli::trust::SANDBOX_BY_DEFAULT;
use crate::config::config_file::Edit;
use crate::config::list::{self, Facts};
pub(crate) use crate::config::list::{approval_shown, exact_dollars, grouped, number};
use crate::config::models::{model_name, Place};
use crate::config::{
    ActonAIConfig, ApprovalMode, NamedProviderConfig, SettingEntry, SettingGroup, SettingKind,
    SettingSource, SettingWhen,
};
use crate::llm::ReasoningEffort;
use crate::memory::ContextWindowSource;

/// The sampling flags an invocation was given.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Flags {
    pub(crate) effort: Option<ReasoningEffort>,
    pub(crate) temperature: Option<f64>,
    pub(crate) max_tokens: Option<u32>,
}

/// What an invocation was started with.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Launch<'a> {
    /// The configuration in effect: the file with `--set` laid over it.
    pub(crate) config: &'a ActonAIConfig,
    pub(crate) origins: &'a Origins,
    /// `--provider`.
    pub(crate) provider_flag: Option<&'a str>,
    /// `--approval`.
    pub(crate) approval_flag: Option<ApprovalMode>,
    pub(crate) flags: Flags,
    /// The variable that settled the provider, for a configuration that
    /// names none.
    pub(crate) provider_from: Option<&'static str>,
}

/// What only a running chat knows.
#[derive(Debug, Clone)]
pub(crate) struct Running {
    pub(crate) approval: ApprovalMode,
    pub(crate) sandboxed: bool,
    pub(crate) workspace: PathBuf,
    /// `--workspace` was given.
    pub(crate) workspace_flag: bool,
    /// The size of the model's context window and how it was found.
    pub(crate) window: Option<(usize, ContextWindowSource)>,
    pub(crate) summaries: bool,
    pub(crate) tool_rounds: usize,
    pub(crate) session: String,
    pub(crate) session_source: Source,
    /// What the session remembers of the settings changed in it.
    pub(crate) remembered: ConversationSettings,
    /// The size of each provider's context window, where it is known.
    pub(crate) windows: Vec<(String, usize)>,
    /// Whether someone is signed in with ChatGPT, in a chat one of whose
    /// providers uses a ChatGPT plan. `None` in any other chat.
    pub(crate) signed_in: Option<bool>,
    /// Whether the runtime's caps follow the configuration while the
    /// chat runs, so that a saved cap counts from the next request.
    pub(crate) caps_live: bool,
    /// Which of the runtime's limits follow the configuration while the
    /// chat runs: windows, summaries, tool rounds.
    pub(crate) limits_live: crate::config::list::LimitsLive,
}

/// What the list shows for the ChatGPT sign-in. Not who: the list is also
/// read by the model, and an address is nothing to send it.
pub(crate) fn sign_in_shown(signed_in: bool) -> String {
    if signed_in {
        "signed in".to_string()
    } else {
        "nobody is signed in".to_string()
    }
}

/// What a chat was started with, kept so that its list can be made again
/// when the chat moves to another provider: the model, the window and the
/// provider's own settings are then another's.
#[derive(Debug, Clone)]
pub(crate) struct Relist {
    pub(crate) config: ActonAIConfig,
    pub(crate) origins: Origins,
    pub(crate) approval_flag: Option<ApprovalMode>,
    pub(crate) flags: Flags,
    pub(crate) provider_from: Option<&'static str>,
    pub(crate) running: Running,
    /// What the runtime has ready for each provider.
    pub(crate) ready: Vec<Ready>,
}

/// A provider as the runtime of a chat holds it.
#[derive(Debug, Clone)]
pub(crate) struct Ready {
    pub(crate) name: String,
    /// The size of its model's context window and how it was found.
    pub(crate) window: Option<(usize, ContextWindowSource)>,
    /// Whether a long history is summarised on turns that go to it.
    pub(crate) summaries: bool,
}

impl Relist {
    /// What a running chat knows, were it on `provider`.
    pub(crate) fn on(&self, provider: &str) -> Running {
        let mut running = self.running.clone();
        if let Some(ready) = self.ready.iter().find(|ready| ready.name == provider) {
            running.window = ready.window;
            running.summaries = ready.summaries;
        }
        running.windows = self
            .ready
            .iter()
            .filter_map(|ready| Some((ready.name.clone(), ready.window?.0)))
            .collect();
        running
    }

    /// The run's configuration changed to `run`. What the runtime follows
    /// while it runs is taken from it. How the model is sampled is not:
    /// a provider keeps what the chat was started with.
    pub(crate) fn follow(&mut self, run: &ActonAIConfig) {
        self.config.budget.clone_from(&run.budget);
        self.config.context.clone_from(&run.context);
        for (name, provider) in &mut self.config.providers {
            if let Some(now) = run.providers.get(name) {
                provider.pricing.clone_from(&now.pricing);
                provider.context_window_tokens = now.context_window_tokens;
                for (model, own) in &mut provider.models {
                    if let Some(now) = now.models.get(model) {
                        own.pricing.clone_from(&now.pricing);
                        own.context_window_tokens = now.context_window_tokens;
                    }
                }
            }
        }
    }

    /// Takes in a model that the runtime has from now on, with what the
    /// file says of it when it says anything.
    pub(crate) fn take(&mut self, entry: &str, model: &str) {
        let written = self
            .origins
            .in_file(&["providers", entry, "models", model])
            .and_then(|table| table.clone().try_into().ok())
            .unwrap_or_default();
        if let Some(provider) = self.config.providers.get_mut(entry) {
            provider.models.entry(model.to_string()).or_insert(written);
        }
        let name = model_name(entry, model);
        if !self.ready.iter().any(|ready| ready.name == name) {
            self.ready.push(Ready {
                name,
                window: None,
                summaries: false,
            });
        }
    }

    /// The entry and the model that `named` puts together, when the entry
    /// is one of the configuration's: `claude/claude-haiku-5-5`.
    pub(crate) fn further_model(&self, named: &str) -> Option<(String, String)> {
        self.config
            .providers
            .keys()
            .filter_map(|entry| {
                let model = named.strip_prefix(entry.as_str())?.strip_prefix('/')?;
                (!model.is_empty()).then(|| (entry.clone(), model.to_string()))
            })
            // An entry's name may have a slash in it, and so may a model's.
            .max_by_key(|(entry, _)| entry.len())
    }

    /// The table that puts the provider `name` in the file, when it is a
    /// further model the file does not name yet of an entry it does.
    pub(crate) fn missing_table(&self, name: &str) -> Option<Edit> {
        let place = self.config.place(name)?;
        let model = place.model.as_deref()?;
        let table = key(["providers", &place.entry, "models", model]);
        (self.origins.file_has(&place.entry_key("type")) && !self.origins.file_has(&table))
            .then(|| Edit::set(table, toml::Table::new()))
    }

    /// The list as `config` alone has it for `provider`: without this
    /// chat's flags, its session, or what its runtime found out.
    pub(crate) fn by_config(
        &self,
        config: &ActonAIConfig,
        provider: &str,
    ) -> Result<Sheet, crate::cli::error::CliError> {
        sheet(
            Launch {
                config,
                origins: &self.origins.without_overrides(),
                provider_flag: Some(provider),
                approval_flag: None,
                flags: Flags::default(),
                provider_from: self.provider_from,
            },
            None,
        )
    }

    /// The list as it is with the chat on `provider`.
    pub(crate) fn sheet(&self, provider: &str) -> Result<Sheet, crate::cli::error::CliError> {
        sheet(
            Launch {
                config: &self.config,
                origins: &self.origins,
                provider_flag: Some(provider),
                approval_flag: self.approval_flag,
                flags: self.flags,
                provider_from: self.provider_from,
            },
            Some(&self.on(provider)),
        )
    }
}

/// A path as a person would type it: under their home directory, `~/...`.
pub(crate) fn tilde(path: &Path) -> String {
    if let Some(home) = dirs::home_dir() {
        if let Ok(rest) = path.strip_prefix(&home) {
            if rest.as_os_str().is_empty() {
                return "~".to_string();
            }
            return format!("~{}{}", std::path::MAIN_SEPARATOR, rest.display());
        }
    }
    path.display().to_string()
}

fn key<const N: usize>(parts: [&str; N]) -> Vec<String> {
    parts.iter().map(ToString::to_string).collect()
}

/// Builds the sheet for an invocation. `running` is what a chat that is
/// under way knows; without it, the sheet says what a run would start with.
///
/// # Errors
///
/// Fails when there is no configuration file and nowhere to put one.
pub(crate) fn sheet(
    launch: Launch<'_>,
    running: Option<&Running>,
) -> Result<Sheet, crate::cli::error::CliError> {
    let file = crate::config::config_file::target(launch.origins.file.as_deref())?;
    let config = launch.config;
    // The providers a chat can be on, of which a further model is one.
    let all = config.clone().expanded().providers;
    // A session that was moved to another provider reopens on it, unless
    // this command names one or the configuration no longer has it.
    let own = running
        .and_then(|running| running.remembered.kept_provider())
        .filter(|name| launch.provider_flag.is_none() && all.contains_key(*name));
    let provider = launch
        .provider_flag
        .or(own)
        .or_else(|| config.effective_default())
        .unwrap_or_default()
        .to_string();
    let chosen = all.get(&provider);
    let place = config.place(&provider).unwrap_or_else(|| Place {
        entry: provider.clone(),
        model: None,
    });
    let mut names: Vec<String> = all.keys().cloned().collect();
    list::by_service(&mut names, &config.services());

    // What each setting is called, what it takes and when a change
    // counts come from the library's list, which a desktop's settings
    // screen reads too.
    let held = toml::Table::try_from(config).unwrap_or_default();
    let is_set = |name: &str| std::env::var(name).is_ok_and(|value| !value.is_empty());
    let facts = Facts {
        config,
        held: &held,
        file: None,
        this_run: &std::collections::BTreeSet::new(),
        by_program: &std::collections::BTreeSet::new(),
        caps_live: running.is_some_and(|running| running.caps_live),
        limits_live: running
            .map(|running| running.limits_live)
            .unwrap_or_default(),
        // The command gives a runtime no price that the file does not.
        // Nor a cap.
        capped_by_program: &std::collections::BTreeSet::new(),
        priced_by_program: &std::collections::BTreeSet::new(),
        on_sign_in: false,
        refuses_by_default: false,
        is_set: &is_set,
    };
    let mut listed = list::listed(&facts);
    if chosen.is_none() {
        listed.extend(list::for_provider(&facts, &provider));
    }
    let book = Book {
        launch,
        listed,
        running,
        own_provider: own.is_some(),
        provider: &provider,
        place: &place,
        chosen,
        // A provider the file does not hold has nowhere to keep a setting.
        // A further model has: its table is made with the first one.
        provider_in_file: launch.origins.file_has(&place.entry_key("type")),
        model_in_file: place.model.as_ref().is_none_or(|model| {
            let table = key(["providers", &place.entry, "models", model]);
            launch.origins.file_has(&table)
        }),
    };
    let mut entries = vec![
        book.provider(&names),
        book.model(),
        book.effort(),
        book.temperature(),
        book.answer_limit(),
        book.price(),
        book.api_key(),
        book.approval(),
        book.sandbox(),
        book.spend_cap(),
        book.provider_cap(),
        book.token_cap(),
        book.window(),
        book.summaries(),
        book.date_line(),
        book.agents_md(),
        book.tool_rounds(),
        book.plain(["cli", "record_chat_max_mb"], Id::RecordsLimit, "records"),
        book.plain(["cli", "keep_changes"], Id::KeepChanges, "copies"),
        book.plain(
            ["cli", "keep_changes_max_mb"],
            Id::ChangesLimit,
            "copies-limit",
        ),
        book.plain(["cli", "suggestions"], Id::Suggestions, "suggestions"),
        book.plain(["cli", "notify"], Id::Notify, "notify"),
        book.plain(["web_search", "latest_release"], Id::Releases, "releases"),
    ];
    if let Some(running) = running {
        // The workspace closes the rows on safety, and the session opens
        // those on the chat, after the date line that closes the context.
        entries.insert(12, book.workspace(running));
        entries.insert(16, book.session(running));
        // After the API key, which it stands in for on a plan. Placed
        // last, so that the two positions above are still what they say.
        if let Some(signed_in) = running.signed_in {
            entries.insert(7, book.sign_in(signed_in));
        }
    }

    // After the cap on the one provider, and only where they are listed.
    let at = entries
        .iter()
        .position(|entry| entry.id == Id::TokenCap)
        .map_or(entries.len(), |at| at + 1);
    let more = [
        book.where_listed(["budget", "chatgpt_tokens"], Id::SignInCap, "sign-in-cap"),
        book.where_listed(["budget", "allow_unpriced"], Id::Unpriced, "unpriced"),
    ];
    entries.splice(at..at, more.into_iter().flatten());

    let budget = config.budget.as_ref();
    // What the file holds, which is what a saved change replaces. A flag,
    // `--set` or the session may have this run on something else.
    let origins = launch.origins;
    let dollars_at = |key: &[&str]| {
        origins.in_file(key).and_then(|cap| {
            cap.as_float()
                .or_else(|| cap.as_integer().map(|n| n as f64))
        })
    };
    let file_cap = dollars_at(&["budget", "total_usd"]);
    let file_provider_cap = dollars_at(&["budget", "providers", provider.as_str()]);
    let file_token_cap = origins
        .in_file(&["budget", "provider_tokens", provider.as_str()])
        .and_then(toml::Value::as_integer)
        .and_then(|cap| u64::try_from(cap).ok());
    let file_sign_in_cap = origins
        .in_file(&["budget", "chatgpt_tokens"])
        .and_then(toml::Value::as_integer)
        .and_then(|cap| u64::try_from(cap).ok());
    let file_price = origins
        .in_file(
            &place
                .key("pricing")
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        )
        .and_then(list::price_in);
    let file_caps_another = origins
        .in_file(&["budget", "providers"])
        .and_then(toml::Value::as_table)
        .is_some_and(|providers| providers.keys().any(|name| *name != provider));
    let saved_approval = origins
        .in_file(&["cli", "approval"])
        .and_then(toml::Value::as_str)
        .map(str::to_string);
    let named = |held: fn(&NamedProviderConfig) -> bool| -> std::collections::BTreeSet<String> {
        all.iter()
            .filter(|(_, provider)| held(provider))
            .map(|(name, _)| name.clone())
            .collect()
    };
    let (no_price, on_sign_in) = (
        named(|provider| provider.pricing.is_none()),
        named(NamedProviderConfig::uses_chatgpt_plan),
    );
    // A cap on an entry counts its further models.
    let services = config.services();
    let token_capped = budget
        .map(|budget| {
            let capped = &budget.provider_tokens;
            let under = services
                .iter()
                .filter(|(_, entry)| capped.contains_key(*entry))
                .map(|(name, _)| name);
            capped.keys().chain(under).cloned().collect()
        })
        .unwrap_or_default();
    let sandbox_saved = match config.sandbox.as_ref() {
        Some(section) => section.enabled != Some(false),
        None => SANDBOX_BY_DEFAULT,
    };
    Ok(Sheet {
        entries,
        file_exists: file.exists(),
        file,
        in_chat: running.is_some(),
        context: Context {
            provider,
            no_price,
            token_capped,
            on_sign_in,
            saved_sign_in_cap: file_sign_in_cap,
            allow_unpriced: budget.and_then(|budget| budget.allow_unpriced) == Some(true),
            capped_elsewhere: file_caps_another,
            saved_approval,
            sandboxed: running.map_or(sandbox_saved, |running| running.sandboxed),
            sandbox_saved,
            workspace: running.map(|running| tilde(&running.workspace)),
            saved_cap: file_cap,
            saved_provider_cap: file_provider_cap,
            saved_price: file_price,
            saved_token_cap: file_token_cap,
            providers: running.map_or_else(Vec::new, |running| {
                names
                    .iter()
                    .filter_map(|name| Some((name, all.get(name)?)))
                    .map(|(name, held)| ProviderFacts {
                        name: name.clone(),
                        model: held.model.clone(),
                        window: running
                            .windows
                            .iter()
                            .find(|(of, _)| of == name)
                            .map(|(_, size)| *size),
                        hosted_at: hosted_at(held),
                        efforts: held.reasoning_efforts(),
                        takes_temperature: !held.uses_chatgpt_plan(),
                    })
                    .collect()
            }),
            started_with: chosen
                .filter(|_| running.is_some())
                .map(|provider| {
                    let effort = provider.reasoning_effort.map(|level| level.to_string());
                    let temperature = provider.temperature.map(number);
                    [(Id::Effort, effort), (Id::Temperature, temperature)]
                        .into_iter()
                        .filter_map(|(id, held)| Some((id, held?)))
                        .collect()
                })
                .unwrap_or_default(),
        },
    })
}

/// Where a provider's requests go, when that is somewhere other than this
/// machine or a private network. A provider with no address of its own is
/// its maker's service.
pub(crate) fn hosted_at(provider: &NamedProviderConfig) -> Option<String> {
    let Some(address) = provider.base_url.as_deref() else {
        return Some(format!("the {} service", provider.provider_type));
    };
    crate::providers::ProviderLocation::at(address)
        .hosted_host()
        .map(str::to_string)
}

/// What the entries are read from.
struct Book<'a> {
    launch: Launch<'a>,
    /// The library's list for this configuration.
    listed: Vec<SettingEntry>,
    running: Option<&'a Running>,
    /// The provider is the one the session remembers.
    own_provider: bool,
    provider: &'a str,
    /// Where that provider's settings are written.
    place: &'a Place,
    chosen: Option<&'a NamedProviderConfig>,
    provider_in_file: bool,
    /// Whether the file names the model, for a further one of an entry.
    model_in_file: bool,
}

impl Book<'_> {
    /// What the chat's session remembers. Outside a chat, nothing: no
    /// session is open there.
    fn remembered(&self) -> ConversationSettings {
        self.running
            .map(|running| running.remembered.clone())
            .unwrap_or_default()
    }

    /// Where a value with this key came from, when no flag gave it.
    fn source(&self, key: &[String]) -> Source {
        if self.launch.origins.overrode(key) {
            Source::Override
        } else if self.launch.origins.file_has(key) {
            Source::File
        } else {
            // What a further model leaves to its entry comes from there.
            self.listed
                .iter()
                .find(|entry| entry.key == key)
                .filter(|_| self.place.model.is_some())
                .filter(|entry| matches!(entry.source, SettingSource::Because(_)))
                .map_or(Source::Default, |entry| from_library(&entry.source))
        }
    }

    fn of_provider(&self, field: &str) -> Vec<String> {
        self.place.key(field)
    }

    /// The kind of a setting kept under the provider's table: as given,
    /// unless the provider is not in the file to be changed.
    fn provider_kind(&self, kind: Kind) -> Kind {
        if self.chosen.is_none() {
            Kind::Fixed(format!(
                "No provider is set up. `{} init` writes a configuration with one.",
                crate::cli::program_name()
            ))
        } else if self.provider_in_file {
            kind
        } else {
            Kind::Fixed(format!(
                "The provider comes from {}, not from a configuration file. `{} init` \
                 writes a file that can be changed.",
                self.launch
                    .provider_from
                    .map_or_else(|| "the command line".to_string(), |v| format!("${v}")),
                crate::cli::program_name()
            ))
        }
    }

    /// The entry the library lists under `key`, as this list holds one:
    /// its name, its sentence, the values it takes and when a change
    /// counts are the library's. What it is now and where that came from
    /// are laid over it by the caller, which knows the flags, the session
    /// and the chat.
    fn base(&self, key: &[String], id: Id, word: &'static str) -> Entry {
        let Some(listed) = self.listed.iter().find(|entry| entry.key == key) else {
            return Entry {
                id,
                group: Group::Chat,
                name: word,
                word,
                about: "",
                key: Some(key.to_vec()),
                value: None,
                shown: String::new(),
                source: Source::Default,
                kind: Kind::Fixed("This setting is not listed.".to_string()),
                when: When::NextChat,
                resets: false,
                next: None,
            };
        };
        Entry {
            id,
            group: match listed.group {
                SettingGroup::Model => Group::Model,
                SettingGroup::Safety => Group::Safety,
                SettingGroup::Context => Group::Context,
                _ => Group::Chat,
            },
            name: listed.name,
            word,
            about: listed.about,
            key: Some(listed.key.clone()),
            value: listed.value.as_ref().map(typed),
            shown: listed.shown.clone(),
            source: Source::Default,
            kind: match &listed.kind {
                SettingKind::Choice(choices) => Kind::Choice(
                    choices
                        .iter()
                        .map(|choice| Choice::new(&choice.label, &choice.note))
                        .collect(),
                ),
                SettingKind::Whole { least, most } => Kind::Whole {
                    least: *least,
                    most: *most,
                },
                SettingKind::Decimal { least, most } => Kind::Decimal {
                    least: *least,
                    most: *most,
                },
                SettingKind::Dollars => Kind::Dollars,
                SettingKind::Price => Kind::Price,
                SettingKind::Text => Kind::Text,
                SettingKind::Fixed { why } => Kind::Fixed(why.clone()),
                // A count of tokens, as large as the file can hold.
                _ => Kind::Whole {
                    least: 1,
                    most: i64::MAX.unsigned_abs(),
                },
            },
            when: match listed.when {
                SettingWhen::AtOnce => When::AtOnce,
                _ => When::NextChat,
            },
            resets: listed.resets,
            next: None,
        }
    }

    fn provider(&self, names: &[String]) -> Entry {
        let key = key(["default_provider"]);
        let source = if self.launch.provider_flag.is_some() {
            Source::Flag("--provider")
        } else if self.own_provider {
            Source::ThisSession
        } else if let Some(variable) = self.launch.provider_from.filter(|_| names.len() <= 1) {
            match self.source(&key) {
                Source::Default if !self.provider_in_file => {
                    Source::Environment(variable.to_string())
                }
                other => other,
            }
        } else {
            match self.source(&key) {
                Source::Default if names.len() == 1 => Source::Because("the only one".into()),
                other => other,
            }
        };
        let base = self.base(&key, Id::Provider, "provider");
        Entry {
            value: (!self.provider.is_empty()).then(|| self.provider.to_string()),
            shown: if self.provider.is_empty() {
                "none".to_string()
            } else {
                self.provider.to_string()
            },
            source,
            kind: self.provider_kind(base.kind.clone()),
            ..base
        }
    }

    fn model(&self) -> Entry {
        let key = self.of_provider("model");
        let base = self.base(&key, Id::Model, "model");
        Entry {
            source: match (self.source(&key), self.launch.provider_from) {
                (Source::Default, Some(variable)) if !self.provider_in_file => {
                    Source::Environment(variable.to_string())
                }
                // Its table is named after it, and has no key that says so.
                (Source::Default, _) if self.place.model.is_some() && self.provider_in_file => {
                    if self.model_in_file {
                        Source::File
                    } else {
                        Source::Because("picked here, not saved".to_string())
                    }
                }
                (other, _) => other,
            },
            kind: self.provider_kind(base.kind.clone()),
            ..base
        }
    }

    /// What a setting takes that goes out with each request.
    ///
    /// A model that has no place for it says so whatever file its provider
    /// is in. One this chat still sends can be dropped, which is what the
    /// model needs to answer again.
    fn sent_kind(&self, listed: &Kind, is_sent: bool) -> Kind {
        match listed {
            Kind::Fixed(_) if is_sent => Kind::Choice(Vec::new()),
            Kind::Fixed(_) => listed.clone(),
            other => self.provider_kind(other.clone()),
        }
    }

    fn effort(&self) -> Entry {
        let key = self.of_provider("reasoning_effort");
        let flag = self.launch.flags.effort;
        let own = self.remembered().kept_effort().filter(|_| flag.is_none());
        let value = flag
            .or(own)
            .or(self.chosen.and_then(|provider| provider.reasoning_effort));
        let base = self.base(&key, Id::Effort, "effort");
        Entry {
            shown: value.map_or_else(|| base.shown.clone(), |level| level.to_string()),
            value: value.map(|level| level.to_string()),
            source: if flag.is_some() {
                Source::Flag("--reasoning-effort")
            } else if own.is_some() {
                Source::ThisSession
            } else {
                self.source(&key)
            },
            kind: self.sent_kind(&base.kind, flag.is_some() || own.is_some()),
            ..base
        }
    }

    fn temperature(&self) -> Entry {
        let key = self.of_provider("temperature");
        let flag = self.launch.flags.temperature;
        let own = self
            .remembered()
            .kept_temperature()
            .filter(|_| flag.is_none());
        let value = flag
            .or(own)
            .or(self.chosen.and_then(|provider| provider.temperature));
        let base = self.base(&key, Id::Temperature, "temperature");
        Entry {
            shown: value.map_or_else(|| "the provider's own".to_string(), number),
            value: value.map(number),
            source: if flag.is_some() {
                Source::Flag("--temperature")
            } else if own.is_some() {
                Source::ThisSession
            } else {
                self.source(&key)
            },
            kind: self.sent_kind(&base.kind, flag.is_some() || own.is_some()),
            ..base
        }
    }

    fn answer_limit(&self) -> Entry {
        let key = self.of_provider("max_tokens");
        let flag = self.launch.flags.max_tokens;
        let value = flag.or(self.chosen.and_then(|provider| provider.max_tokens));
        let base = self.base(&key, Id::AnswerLimit, "max-tokens");
        Entry {
            shown: value.map_or_else(
                || "the provider's own".to_string(),
                |limit| format!("{} tokens", grouped(u64::from(limit))),
            ),
            value: value.map(|limit| limit.to_string()),
            source: if flag.is_some() {
                Source::Flag("--max-tokens")
            } else {
                self.source(&key)
            },
            kind: self.provider_kind(base.kind.clone()),
            ..base
        }
    }

    /// What the tokens of the provider in use cost.
    fn price(&self) -> Entry {
        let key = self.of_provider("pricing");
        let base = self.base(&key, Id::Price, "price");
        Entry {
            source: self.source(&key),
            kind: self.provider_kind(base.kind.clone()),
            ..base
        }
    }

    /// Whether a key is set and where it is read from. Never the key.
    fn api_key(&self) -> Entry {
        let base = self.base(&self.of_provider("api_key"), Id::ApiKey, "key");
        let source = self
            .listed
            .iter()
            .find(|entry| Some(&entry.key) == base.key.as_ref())
            .map_or(Source::Default, |entry| from_library(&entry.source));
        Entry {
            key: None,
            value: None,
            source,
            ..base
        }
    }

    fn approval(&self) -> Entry {
        let key = key(["cli", "approval"]);
        let config = self.launch.config;
        let configured = config.cli.as_ref().and_then(|cli| cli.approval);
        let mode = self
            .running
            .map(|running| running.approval)
            .or(self.launch.approval_flag)
            .or(configured);
        let base = self.base(&key, Id::Approval, "approval");
        // "deny" comes before an allow list, and the other two do not.
        let allowlist = mode != Some(crate::config::ApprovalMode::Deny)
            && config
                .tool_policy
                .as_ref()
                .is_some_and(|policy| policy.allow.is_some());
        Entry {
            value: mode.map(|mode| mode.as_str().to_string()),
            shown: match mode {
                _ if allowlist => "by the allow list".to_string(),
                Some(mode) => approval_shown(mode.as_str()).to_string(),
                None => approval_shown("").to_string(),
            },
            source: if allowlist {
                Source::File
            } else if self.launch.approval_flag.is_some() {
                Source::Flag("--approval")
            } else {
                self.source(&key)
            },
            ..base
        }
    }

    fn sandbox(&self) -> Entry {
        let key = key(["sandbox", "enabled"]);
        let section = self.launch.config.sandbox.as_ref();
        let base = self.base(&key, Id::Sandbox, "sandbox");
        let on = self
            .running
            .map_or(base.value.as_deref() == Some("on"), |running| {
                running.sandboxed
            });
        Entry {
            value: Some(if on { "on" } else { "off" }.to_string()),
            shown: match (on, base.shown.as_str()) {
                (true, "off") => "on".to_string(),
                (true, shown) => shown.to_string(),
                (false, _) => "off".to_string(),
            },
            source: if section.is_some() {
                match self.source(&["sandbox".to_string()]) {
                    Source::Default => Source::File,
                    other => other,
                }
            } else {
                Source::Default
            },
            ..base
        }
    }

    fn spend_cap(&self) -> Entry {
        let key = key(["budget", "total_usd"]);
        Entry {
            source: self.source(&key),
            ..self.base(&key, Id::SpendCap, "cap")
        }
    }

    /// The cap in dollars on the provider in use.
    fn provider_cap(&self) -> Entry {
        let key = key(["budget", "providers", self.provider]);
        let base = self.base(&key, Id::ProviderCap, "provider-cap");
        let budget = self.launch.config.budget.as_ref();
        let shared = budget
            .and_then(|budget| budget.providers.get(&self.place.entry))
            .map(|cap| list::dollars(*cap));
        Entry {
            shown: self.with_the_entrys(&base, shared),
            source: self.source(&key),
            kind: self.provider_kind(base.kind.clone()),
            ..base
        }
    }

    /// The cap in tokens on the provider in use: what holds a plan that
    /// is paid for by the month and has no prices.
    fn token_cap(&self) -> Entry {
        let key = key(["budget", "provider_tokens", self.provider]);
        let base = self.base(&key, Id::TokenCap, "token-cap");
        let budget = self.launch.config.budget.as_ref();
        let shared = budget
            .and_then(|budget| budget.provider_tokens.get(&self.place.entry))
            .map(|cap| list::grouped(*cap));
        Entry {
            shown: self.with_the_entrys(&base, shared),
            source: self.source(&key),
            kind: self.provider_kind(base.kind.clone()),
            ..base
        }
    }

    /// What a cap's row shows. A further model is also held by the cap on
    /// its entry, `shared`, and "none" alone would say it is not.
    fn with_the_entrys(&self, own: &Entry, shared: Option<String>) -> String {
        match shared {
            Some(cap) if self.place.model.is_some() => {
                format!("{} ({cap} on all of {})", own.shown, self.place.entry)
            }
            _ => own.shown.clone(),
        }
    }

    /// A setting the library lists only where it holds something.
    fn where_listed<const N: usize>(
        &self,
        parts: [&str; N],
        id: Id,
        word: &'static str,
    ) -> Option<Entry> {
        let listed = self.listed.iter().any(|entry| entry.key == key(parts));
        listed.then(|| self.plain(parts, id, word))
    }

    fn workspace(&self, running: &Running) -> Entry {
        Entry {
            id: Id::Workspace,
            group: Group::Safety,
            name: "workspace",
            word: "workspace",
            about: "The folder the file and shell tools are held to.",
            value: None,
            shown: tilde(&running.workspace),
            source: if running.workspace_flag {
                Source::Flag("--workspace")
            } else {
                Source::Because("where you started".to_string())
            },
            kind: Kind::Fixed(
                "The workspace is chosen when a chat starts: start it in another folder, or \
                 with --workspace."
                    .to_string(),
            ),
            key: None,
            when: When::NextChat,
            resets: false,
            next: None,
        }
    }

    fn window(&self) -> Entry {
        let key = self.of_provider("context_window_tokens");
        let base = self.base(&key, Id::Window, "context");
        let listed = (base.value.clone(), base.shown.clone());
        // A chat knows the window the runtime settled on, which may be
        // one the provider or the model's own card gave.
        let (value, shown, source) = match self.running.and_then(|running| running.window) {
            Some((size, found)) => (
                Some(size.to_string()),
                format!("{} tokens", grouped(size as u64)),
                match found {
                    ContextWindowSource::ProviderSetting => self.source(&key),
                    ContextWindowSource::ContextSetting => {
                        Source::Because("[context] max_tokens".to_string())
                    }
                    other => Source::Because(other.to_string()),
                },
            ),
            None => {
                let own = self
                    .chosen
                    .and_then(|provider| provider.context_window_tokens);
                let source = match (own, &listed.0) {
                    (Some(_), _) => self.source(&key),
                    (None, Some(_)) => Source::Because("[context] max_tokens".to_string()),
                    (None, None) => Source::Default,
                };
                (listed.0, listed.1, source)
            }
        };
        Entry {
            value,
            shown,
            source,
            kind: self.provider_kind(base.kind.clone()),
            ..base
        }
    }

    fn summaries(&self) -> Entry {
        let key = key(["context", "auto_compact"]);
        let base = self.base(&key, Id::Summaries, "summaries");
        let on = self.running.map(|running| running.summaries);
        Entry {
            value: on.map_or_else(
                || base.value.clone(),
                |on| Some(if on { "on" } else { "off" }.to_string()),
            ),
            shown: on.map_or_else(
                || base.shown.clone(),
                |on| if on { "on" } else { "off" }.to_string(),
            ),
            source: self.source(&key),
            ..base
        }
    }

    fn sign_in(&self, signed_in: bool) -> Entry {
        Entry {
            id: Id::SignIn,
            group: Group::Model,
            name: "ChatGPT sign-in",
            word: "sign-in",
            about: "Whether a provider that uses your ChatGPT plan can answer.",
            value: None,
            shown: sign_in_shown(signed_in),
            source: Source::Because("this machine".to_string()),
            kind: Kind::Fixed(
                "Signing in is not a setting: /login signs you in with ChatGPT and /logout \
                 signs you out, here in the chat."
                    .to_string(),
            ),
            key: None,
            when: When::AtOnce,
            resets: false,
            next: None,
        }
    }

    fn session(&self, running: &Running) -> Entry {
        Entry {
            id: Id::Session,
            group: Group::Chat,
            name: "session",
            word: "session",
            about: "The saved conversation this chat continues.",
            value: None,
            shown: running.session.clone(),
            source: running.session_source.clone(),
            kind: Kind::Fixed(format!(
                "A chat keeps the session it opened. `{} chat --session NAME` opens another.",
                crate::cli::program_name()
            )),
            key: None,
            when: When::NextChat,
            resets: false,
            next: None,
        }
    }

    fn agents_md(&self) -> Entry {
        let key = key(["cli", "agents_md"]);
        Entry {
            source: self.source(&key),
            ..self.base(&key, Id::AgentsMd, "agents")
        }
    }

    /// A row that is all the library's list says of it.
    fn plain<const N: usize>(&self, parts: [&str; N], id: Id, word: &'static str) -> Entry {
        let key = key(parts);
        Entry {
            source: self.source(&key),
            ..self.base(&key, id, word)
        }
    }

    /// The library leaves the date line off when nothing sets it, for a
    /// program that embeds it. This command turns it on in a chat.
    fn date_line(&self) -> Entry {
        let key = key(["defaults", "date_in_prompt"]);
        let base = self.base(&key, Id::DateLine, "date");
        let set = self
            .launch
            .config
            .defaults
            .as_ref()
            .is_some_and(|defaults| defaults.date_in_prompt.is_some());
        if set {
            return Entry {
                source: self.source(&key),
                ..base
            };
        }
        Entry {
            value: Some("on".to_string()),
            shown: "on".to_string(),
            source: self.source(&key),
            ..base
        }
    }

    fn tool_rounds(&self) -> Entry {
        let key = key(["defaults", "max_tool_rounds"]);
        let base = self.base(&key, Id::ToolRounds, "rounds");
        let rounds = self.running.map(|running| running.tool_rounds);
        Entry {
            value: rounds.map_or_else(|| base.value.clone(), |rounds| Some(rounds.to_string())),
            shown: rounds.map_or_else(
                || base.shown.clone(),
                |rounds| format!("{} a turn", grouped(rounds as u64)),
            ),
            source: self.source(&key),
            ..base
        }
    }
}

/// A listed value as it is typed: `on`, `0.7`, a name.
fn typed(value: &toml::Value) -> String {
    match value {
        toml::Value::String(text) => text.clone(),
        toml::Value::Boolean(on) => if *on { "on" } else { "off" }.to_string(),
        toml::Value::Float(amount) => amount.to_string(),
        toml::Value::Table(_) => list::price_in(value)
            .map_or_else(String::new, |(input, output)| {
                list::price_typed(input, output)
            }),
        other => other.to_string(),
    }
}

/// A source the library names, as this list names it.
fn from_library(source: &SettingSource) -> Source {
    match source {
        SettingSource::File => Source::File,
        SettingSource::Environment(variable) => Source::Environment(variable.clone()),
        SettingSource::Because(why) => Source::Because(why.clone()),
        SettingSource::ThisRun => Source::ThisChat,
        _ => Source::Default,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::cli::settings::Keep;
    use crate::config::list::key_source;

    pub(crate) const FILE: &str = r#"
default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"
api_key_env = "LOCAL_KEY_FOR_TESTS"
temperature = 0.7

[providers.claude]
type = "anthropic"
model = "claude-opus-5-6"
api_key = "sk-ant-not-a-real-key"

[cli]
approval = "ask"
"#;

    pub(crate) fn origins(text: &str, overridden: &[&[&str]]) -> Origins {
        Origins {
            file: Some(PathBuf::from("/somewhere/acton-ai.toml")),
            in_file: toml::from_str(text).expect("TOML"),
            overridden: overridden
                .iter()
                .map(|key| key.iter().map(ToString::to_string).collect())
                .collect(),
        }
    }

    pub(crate) fn sheet_of(text: &str, running: Option<&Running>) -> Sheet {
        let config = crate::config::from_str(text).expect("a configuration");
        let origins = origins(text, &[]);
        sheet(
            Launch {
                config: &config,
                origins: &origins,
                provider_flag: None,
                approval_flag: None,
                flags: Flags::default(),
                provider_from: None,
            },
            running,
        )
        .expect("a sheet")
    }

    pub(crate) fn running() -> Running {
        Running {
            approval: ApprovalMode::Ask,
            sandboxed: true,
            workspace: PathBuf::from("/work/stats"),
            workspace_flag: false,
            window: Some((131_072, ContextWindowSource::Server)),
            summaries: true,
            tool_rounds: 50,
            session: "stats".to_string(),
            session_source: Source::Because("this project".to_string()),
            remembered: ConversationSettings::default(),
            windows: Vec::new(),
            signed_in: None,
            caps_live: false,
            limits_live: crate::config::list::LimitsLive::default(),
        }
    }

    /// What a chat started with `FILE` keeps to list itself again: the
    /// local model has the larger window.
    pub(crate) fn relist() -> Relist {
        Relist {
            config: crate::config::from_str(FILE).expect("a configuration"),
            origins: origins(FILE, &[]),
            approval_flag: None,
            flags: Flags::default(),
            provider_from: None,
            running: running(),
            ready: vec![
                Ready {
                    name: "local".to_string(),
                    window: Some((131_072, ContextWindowSource::Server)),
                    summaries: true,
                },
                Ready {
                    name: "claude".to_string(),
                    window: Some((64_000, ContextWindowSource::Catalog)),
                    summaries: false,
                },
            ],
        }
    }

    #[test]
    fn a_provider_on_this_machine_or_network_is_not_hosted() {
        let at = |address: Option<&str>| {
            let text = match address {
                Some(address) => format!(
                    "[providers.p]\ntype = \"openai-compatible\"\nmodel = \"m\"\nbase_url = \"{address}\"\n"
                ),
                None => "[providers.p]\ntype = \"openai\"\nmodel = \"m\"\n".to_string(),
            };
            let config = crate::config::from_str(&text).expect("a configuration");
            hosted_at(&config.providers["p"])
        };
        for near in [
            "http://127.0.0.1:18892/v1",
            "http://localhost:11434",
            "http://[::1]:8080/v1",
            "http://192.168.1.20:8080/v1",
            "http://10.0.0.5/v1",
            "http://archie:8080/v1",
            "http://archie.local:8080/v1",
        ] {
            assert_eq!(at(Some(near)), None, "{near}");
        }
        assert_eq!(
            at(Some("https://api.example.com/v1")).as_deref(),
            Some("api.example.com")
        );
        assert_eq!(
            at(Some("https://user:key@8.8.8.8:443/v1")).as_deref(),
            Some("8.8.8.8")
        );
        assert_eq!(at(None).as_deref(), Some("the openai service"));
    }

    /// What a session remembers comes under a flag and over the file.
    #[test]
    fn a_sessions_own_value_is_listed_over_the_files() {
        let mut chat = running();
        chat.remembered =
            ConversationSettings::read(Some(r#"{"reasoning_effort":"low","temperature":0.2}"#));
        let sheet = sheet_of(FILE, Some(&chat));
        let said = |id| {
            let entry = sheet.entry(id).expect("listed");
            (entry.shown.clone(), entry.source.shown())
        };
        assert_eq!(
            said(Id::Temperature),
            ("0.2".to_string(), "this session".to_string())
        );
        assert_eq!(
            said(Id::Effort),
            ("low".to_string(), "this session".to_string())
        );
        // The provider was still started with the file's value, so the
        // session can go back to it.
        let back = sheet
            .propose("temperature", "default", super::super::Keep::ThisChat)
            .expect("the session's own value can be dropped");
        assert_eq!(back.to, "0.7");

        // Outside a chat no session is open, so nothing is remembered.
        let outside = sheet_of(FILE, None);
        assert_eq!(
            outside.entry(Id::Temperature).expect("listed").source,
            Source::File
        );
    }

    #[test]
    fn the_sign_in_is_listed_only_for_a_chat_with_a_plan_and_names_nobody() {
        // Not outside a chat, and not in a chat without a plan.
        assert!(sheet_of(FILE, None).entry(Id::SignIn).is_none());
        assert!(sheet_of(FILE, Some(&running())).entry(Id::SignIn).is_none());

        let mut chat = running();
        chat.signed_in = Some(true);
        let sheet = sheet_of(FILE, Some(&chat));
        let row = sheet.entry(Id::SignIn).expect("listed");
        assert_eq!(row.shown, "signed in");
        assert!(!row.changes());
        assert!(matches!(&row.kind, Kind::Fixed(why) if why.contains("/logout")));
        // The rows placed by position are where they were.
        let order: Vec<Id> = sheet.entries.iter().map(|entry| entry.id).collect();
        let plain: Vec<Id> = sheet_of(FILE, Some(&running()))
            .entries
            .iter()
            .map(|entry| entry.id)
            .collect();
        let without: Vec<Id> = order
            .iter()
            .copied()
            .filter(|id| *id != Id::SignIn)
            .collect();
        assert_eq!(without, plain);
        let at = order.iter().position(|id| *id == Id::SignIn).unwrap();
        assert_eq!(order[at - 1], Id::ApiKey);
    }

    fn shown(sheet: &Sheet, id: Id) -> (String, String) {
        let entry = sheet.entry(id).expect("listed");
        (entry.shown.clone(), entry.source.shown())
    }

    #[test]
    fn each_value_is_listed_with_where_it_came_from() {
        let sheet = sheet_of(FILE, Some(&running()));

        let said = |id| shown(&sheet, id);
        let pair = |value: &str, from: &str| (value.to_string(), from.to_string());
        assert_eq!(said(Id::Provider), pair("local", "config file"));
        assert_eq!(said(Id::Model), pair("gemma", "config file"));
        assert_eq!(said(Id::Temperature), pair("0.7", "config file"));
        assert_eq!(said(Id::Effort), pair("the model's own", "default"));
        assert_eq!(
            said(Id::Approval),
            pair("asks before changes", "config file")
        );
        assert_eq!(said(Id::Sandbox), pair("on", "default"));
        assert_eq!(said(Id::SpendCap), pair("none", "default"));
        assert_eq!(
            said(Id::Workspace),
            pair("/work/stats", "where you started")
        );
        assert_eq!(
            said(Id::Window),
            pair("131,072 tokens", "reported by the server")
        );
        assert_eq!(said(Id::Session), pair("stats", "this project"));
        assert_eq!(said(Id::ToolRounds), pair("50 a turn", "default"));
        assert_eq!(said(Id::RecordsLimit), pair("1,024 MB", "default"));
        assert_eq!(said(Id::KeepChanges), pair("on", "default"));
        assert_eq!(said(Id::ChangesLimit), pair("200 MB", "default"));
        assert_eq!(said(Id::Suggestions), pair("on", "default"));
        assert_eq!(said(Id::Notify), pair("on", "default"));
        // The library leaves the date line off when nothing sets it; this
        // command turns it on, and the list says what the chat does.
        assert_eq!(said(Id::DateLine), pair("on", "default"));
        assert_eq!(said(Id::Releases), pair("on", "default"));

        // `FILE` ends in its `[cli]` table.
        let set = format!(
            "{FILE}record_chat_max_mb = 0\nkeep_changes = false\nkeep_changes_max_mb = 1000\n\
             suggestions = false\nnotify = false\n\
             [defaults]\ndate_in_prompt = false\n[web_search]\nlatest_release = false\n"
        );
        let sheet = sheet_of(&set, None);
        let said = |id| shown(&sheet, id);
        assert_eq!(said(Id::RecordsLimit), pair("no limit", "config file"));
        assert_eq!(said(Id::KeepChanges), pair("off", "config file"));
        assert_eq!(said(Id::ChangesLimit), pair("1,000 MB", "config file"));
        assert_eq!(said(Id::Suggestions), pair("off", "config file"));
        assert_eq!(said(Id::Notify), pair("off", "config file"));
        assert_eq!(said(Id::DateLine), pair("off", "config file"));
        assert_eq!(said(Id::Releases), pair("off", "config file"));
    }

    #[test]
    fn a_flag_and_an_override_are_named_ahead_of_the_file() {
        let config = crate::config::from_str(FILE).expect("a configuration");
        let origins = origins(FILE, &[&["providers", "local", "temperature"]]);
        let sheet = sheet(
            Launch {
                config: &config,
                origins: &origins,
                provider_flag: None,
                approval_flag: Some(ApprovalMode::Deny),
                flags: Flags {
                    effort: Some(ReasoningEffort::High),
                    ..Flags::default()
                },
                provider_from: None,
            },
            None,
        )
        .expect("a sheet");

        assert_eq!(
            shown(&sheet, Id::Approval),
            ("refuses changes".to_string(), "--approval flag".to_string())
        );
        assert_eq!(
            shown(&sheet, Id::Effort),
            ("high".to_string(), "--reasoning-effort flag".to_string())
        );
        assert_eq!(shown(&sheet, Id::Temperature).1, "--set flag");
    }

    #[test]
    fn a_key_is_only_ever_said_to_be_set_and_from_where() {
        let config = crate::config::from_str(FILE).expect("a configuration");
        let from = |name: &str, set: &[&str]| {
            key_source(&config.providers[name], |variable| set.contains(&variable))
                .map(|source| source.shown())
        };

        assert_eq!(
            from("local", &["LOCAL_KEY_FOR_TESTS"]).as_deref(),
            Some("$LOCAL_KEY_FOR_TESTS")
        );
        assert_eq!(from("local", &[]), None);
        // The provider's usual variable wins over a key written in the file,
        // as it does at launch.
        assert_eq!(
            from("claude", &["ANTHROPIC_API_KEY"]).as_deref(),
            Some("$ANTHROPIC_API_KEY")
        );
        assert_eq!(from("claude", &[]).as_deref(), Some("config file"));

        let sheet = sheet_of(&FILE.replace("\"local\"", "\"claude\""), None);
        let entry = sheet.entry(Id::ApiKey).expect("listed");
        assert_eq!(entry.shown, "set");
        assert_eq!(entry.value, None);
        assert!(!entry.changes());
        let all = format!("{sheet:?}");
        assert!(
            !all.contains("sk-ant-not-a-real-key"),
            "the key is in the sheet"
        );
    }

    #[test]
    fn a_setting_that_cannot_work_says_why_instead_of_offering_a_change() {
        // An older model takes no reasoning effort.
        let file = FILE
            .replace("\"local\"", "\"claude\"")
            .replace("claude-opus-5-6", "claude-haiku-4-5");
        let sheet = sheet_of(&file, None);
        let effort = sheet.entry(Id::Effort).expect("listed");
        assert_eq!(effort.shown, "not used");
        assert!(matches!(&effort.kind, Kind::Fixed(why) if why.contains("claude-haiku-4-5")));
    }

    /// An allow list decides what runs unasked, and a `deny` comes before
    /// it.
    #[test]
    fn with_an_allow_list_the_mode_can_still_refuse() {
        let listed = format!("{FILE}\n[tool_policy]\nallow = [\"read_file\"]\n");
        let approval = sheet_of(&listed, None);
        let approval = approval.entry(Id::Approval).expect("listed");
        assert_eq!(approval.shown, "by the allow list");
        assert!(approval.changes());

        let refused = listed.replace("approval = \"ask\"", "approval = \"deny\"");
        assert_ne!(refused, listed);
        let approval = sheet_of(&refused, None);
        let approval = approval.entry(Id::Approval).expect("listed");
        assert_eq!(approval.shown, "refuses changes");
    }

    #[test]
    fn a_provider_that_is_not_in_a_file_has_nothing_to_save_to() {
        let mut config = ActonAIConfig::default();
        config.providers.insert(
            "anthropic".to_string(),
            NamedProviderConfig::anthropic("claude-opus-5-6"),
        );
        config.default_provider = Some("anthropic".to_string());
        let origins = Origins::default();
        let sheet = sheet(
            Launch {
                config: &config,
                origins: &origins,
                provider_flag: None,
                approval_flag: None,
                flags: Flags::default(),
                provider_from: Some("ANTHROPIC_API_KEY"),
            },
            None,
        )
        .expect("a sheet");

        let model = sheet.entry(Id::Model).expect("listed");
        assert_eq!(model.source.shown(), "$ANTHROPIC_API_KEY");
        assert!(matches!(&model.kind, Kind::Fixed(why) if why.contains("init")));
        // What is not kept under the provider can still be saved.
        assert!(sheet.entry(Id::Approval).expect("listed").changes());
    }

    /// A further model is listed as a provider is. What is set for it is
    /// kept in its own table, and what it leaves out is said to come from
    /// its entry.
    #[test]
    fn a_further_model_is_listed_with_its_own_table() {
        let text = format!(
            "default_provider = \"local/other\"\n{}[providers.local.models.other]\n\
             max_tokens = 64\n",
            FILE.replacen("default_provider = \"local\"", "", 1)
        );
        let sheet = sheet_of(&text, None);
        let said = |id| shown(&sheet, id);
        let pair = |value: &str, from: &str| (value.to_string(), from.to_string());
        assert_eq!(said(Id::Provider), pair("local/other", "config file"));
        assert_eq!(said(Id::Model), pair("other", "config file"));
        assert_eq!(said(Id::AnswerLimit), pair("64 tokens", "config file"));
        assert_eq!(said(Id::Temperature), pair("0.7", "local"));
        assert_eq!(said(Id::Price), pair("none", "default"));

        let row = |id| sheet.entry(id).expect("listed");
        assert_eq!(
            row(Id::Temperature).key_shown().as_deref(),
            Some("providers.local.models.other.temperature")
        );
        assert!(row(Id::Temperature).changes());
        assert!(!row(Id::Model).changes());
    }

    /// The cap on an entry holds its further models, so their own row does
    /// not say "none" and stop there.
    #[test]
    fn a_further_models_caps_name_the_one_on_its_entry() {
        let text = format!(
            "{}[providers.local.models.other]\n[budget.providers]\nlocal = 5.0\n\
             [budget.provider_tokens]\nlocal = 1000000\n",
            FILE.replacen(
                "default_provider = \"local\"",
                "default_provider = \"local/other\"",
                1
            )
        );
        let sheet = sheet_of(&text, None);
        let row = |id| sheet.entry(id).expect("listed").shown.clone();
        assert_eq!(row(Id::ProviderCap), "none ($5.00 on all of local)");
        assert_eq!(row(Id::TokenCap), "none (1,000,000 on all of local)");

        let entrys = text.replacen("local/other", "local", 1);
        let sheet = sheet_of(&entrys, None);
        let shown = &sheet.entry(Id::ProviderCap).expect("listed").shown;
        assert_eq!(shown, "$5.00");
    }

    #[test]
    fn a_setting_is_found_by_its_word_its_name_or_its_key() {
        let sheet = sheet_of(FILE, None);
        for named in [
            "effort",
            "reasoning effort",
            "reasoning-effort",
            "Reasoning_Effort",
            "providers.local.reasoning_effort",
        ] {
            assert_eq!(
                sheet.find(named).map(|entry| entry.id),
                Some(Id::Effort),
                "{named}"
            );
        }
        assert!(sheet.find("nonsense").is_none());
    }

    // Where there is no sandbox by default there is none to switch off.
    #[cfg(unix)]
    #[test]
    fn a_change_for_the_next_chat_is_listed_beside_what_this_chat_runs_with() {
        let mut sheet = sheet_of(FILE, Some(&running()));
        let proposal = sheet
            .propose("sandbox", "off", Keep::Saved)
            .expect("a valid change");
        sheet.accept(&proposal, Keep::Saved);

        let sandbox = sheet.entry(Id::Sandbox).expect("listed");
        assert_eq!(sandbox.shown, "on", "this chat still has its sandbox");
        assert_eq!(sandbox.next.as_deref(), Some("off"));

        // One that works at once simply changes.
        let proposal = sheet
            .propose("effort", "high", Keep::ThisChat)
            .expect("a valid change");
        sheet.accept(&proposal, Keep::ThisChat);
        assert_eq!(
            shown(&sheet, Id::Effort),
            ("high".to_string(), "this session".to_string())
        );
    }

    #[test]
    fn numbers_and_paths_are_written_the_way_a_person_reads_them() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(999), "999");
        assert_eq!(grouped(1000), "1,000");
        assert_eq!(grouped(131_072), "131,072");
        assert_eq!(grouped(1_000_000), "1,000,000");
        assert_eq!(number(0.7), "0.7");
        assert_eq!(number(1.0), "1");
        assert_eq!(number(0.0), "0");
        assert_eq!(exact_dollars(5.0), "$5.00");
        assert_eq!(exact_dollars(1234.5), "$1,234.50");
        assert_eq!(exact_dollars(0.005), "$0.005");
        if let Some(home) = dirs::home_dir() {
            assert_eq!(
                tilde(&home.join("code")),
                format!("~{}code", std::path::MAIN_SEPARATOR)
            );
        }
        assert_eq!(tilde(Path::new("/elsewhere/x")), "/elsewhere/x");
    }
}
