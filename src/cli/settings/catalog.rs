//! Which settings there are, what each is now, and where that came from.

use std::path::{Path, PathBuf};

use super::propose::{Context, ProviderFacts};
use super::{Choice, Entry, Group, Id, Kind, Remembered, Sheet, Source, When};
use crate::cli::overrides::Origins;
use crate::cli::trust::SANDBOX_BY_DEFAULT;
use crate::config::{ActonAIConfig, ApprovalMode, NamedProviderConfig};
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
    pub(crate) remembered: Remembered,
    /// The size of each provider's context window, where it is known.
    pub(crate) windows: Vec<(String, usize)>,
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

pub(crate) fn approval_shown(mode: ApprovalMode) -> &'static str {
    match mode {
        ApprovalMode::Ask => "asks before changes",
        ApprovalMode::Auto => "changes without asking",
        ApprovalMode::Deny => "refuses changes",
    }
}

fn key<const N: usize>(parts: [&str; N]) -> Vec<String> {
    parts.iter().map(ToString::to_string).collect()
}

fn switch(on: &str, off: &str) -> Kind {
    Kind::Choice(vec![Choice::new("on", on), Choice::new("off", off)])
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
    let file = crate::cli::config_file::target(launch.origins.file.as_deref())?;
    let config = launch.config;
    // A session that was moved to another provider reopens on it, unless
    // this command names one or the configuration no longer has it.
    let own = running
        .and_then(|running| running.remembered.provider.as_deref())
        .filter(|name| launch.provider_flag.is_none() && config.providers.contains_key(*name));
    let provider = launch
        .provider_flag
        .or(own)
        .or_else(|| config.effective_default())
        .unwrap_or_default()
        .to_string();
    let chosen = config.providers.get(&provider);
    let mut names: Vec<String> = config.providers.keys().cloned().collect();
    names.sort_unstable();

    let book = Book {
        launch,
        running,
        own_provider: own.is_some(),
        provider: &provider,
        chosen,
        // A provider the file does not hold has nowhere to keep a setting.
        provider_in_file: launch
            .origins
            .file_has(&key(["providers", &provider, "type"])),
    };
    let mut entries = vec![
        book.provider(&names),
        book.model(),
        book.effort(),
        book.temperature(),
        book.answer_limit(),
        book.api_key(),
        book.approval(),
        book.sandbox(),
        book.spend_cap(),
        book.window(),
        book.summaries(),
        book.agents_md(),
        book.tool_rounds(),
    ];
    if let Some(running) = running {
        entries.insert(9, book.workspace(running));
        entries.insert(12, book.session(running));
    }

    let budget = config.budget.as_ref();
    let mut unpriced: Vec<String> = config
        .providers
        .iter()
        .filter(|(_, provider)| provider.pricing.is_none())
        .map(|(name, _)| name.clone())
        .collect();
    unpriced.sort_unstable();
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
            unpriced,
            allow_unpriced: budget.and_then(|budget| budget.allow_unpriced) == Some(true),
            capped: budget
                .is_some_and(|budget| budget.total_usd.is_some() || !budget.providers.is_empty()),
            sandboxed: running.map_or(sandbox_saved, |running| running.sandboxed),
            sandbox_saved,
            workspace: running.map(|running| tilde(&running.workspace)),
            saved_cap: budget.and_then(|budget| budget.total_usd),
            providers: running.map_or_else(Vec::new, |running| {
                names
                    .iter()
                    .filter_map(|name| Some((name, config.providers.get(name)?)))
                    .map(|(name, held)| ProviderFacts {
                        name: name.clone(),
                        model: held.model.clone(),
                        window: running
                            .windows
                            .iter()
                            .find(|(of, _)| of == name)
                            .map(|(_, size)| *size),
                        hosted_at: hosted_at(held),
                        takes_effort: !held.provider_type.eq_ignore_ascii_case("anthropic"),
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
    let after_scheme = address.split_once("://").map_or(address, |(_, rest)| rest);
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    let authority = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    let host = match authority.strip_prefix('[') {
        // An IPv6 address in brackets, with or without a port.
        Some(rest) => rest.split(']').next().unwrap_or_default(),
        None => authority
            .rsplit_once(':')
            .map_or(authority, |(host, _)| host),
    };
    let near = match host.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => {
            ip.is_loopback() || ip.is_private() || ip.is_link_local() || ip.is_unspecified()
        }
        Ok(std::net::IpAddr::V6(ip)) => {
            ip.is_loopback() || ip.is_unspecified() || (ip.segments()[0] & 0xfe00) == 0xfc00
        }
        Err(_) => {
            let name = host.to_ascii_lowercase();
            name == "localhost"
                || name.ends_with(".localhost")
                || name.ends_with(".local")
                || name.ends_with(".internal")
                || !name.contains('.')
        }
    };
    (!near).then(|| host.to_string())
}

/// What the entries are read from.
struct Book<'a> {
    launch: Launch<'a>,
    running: Option<&'a Running>,
    /// The provider is the one the session remembers.
    own_provider: bool,
    provider: &'a str,
    chosen: Option<&'a NamedProviderConfig>,
    provider_in_file: bool,
}

impl Book<'_> {
    /// What the chat's session remembers. Outside a chat, nothing: no
    /// session is open there.
    fn remembered(&self) -> Remembered {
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
            Source::Default
        }
    }

    fn of_provider(&self, field: &str) -> Vec<String> {
        key(["providers", self.provider, field])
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
        let choices = names
            .iter()
            .map(|name| {
                let model = self
                    .launch
                    .config
                    .providers
                    .get(name)
                    .map_or("", |provider| provider.model.as_str());
                Choice::new(name, model)
            })
            .collect();
        Entry {
            id: Id::Provider,
            group: Group::Model,
            name: "provider",
            word: "provider",
            about: "Which of the configured providers answers.",
            value: (!self.provider.is_empty()).then(|| self.provider.to_string()),
            shown: if self.provider.is_empty() {
                "none".to_string()
            } else {
                self.provider.to_string()
            },
            source,
            kind: self.provider_kind(Kind::Choice(choices)),
            key: Some(key),
            // Every configured provider is ready in a running chat, so it
            // can move to another from its next message.
            when: When::AtOnce,
            resets: false,
            next: None,
        }
    }

    fn model(&self) -> Entry {
        let key = self.of_provider("model");
        let model = self.chosen.map(|provider| provider.model.clone());
        Entry {
            id: Id::Model,
            group: Group::Model,
            name: "model",
            word: "model",
            about: "The model the provider is asked for.",
            shown: model.clone().unwrap_or_else(|| "none".to_string()),
            value: model,
            source: match (self.source(&key), self.launch.provider_from) {
                (Source::Default, Some(variable)) if !self.provider_in_file => {
                    Source::Environment(variable.to_string())
                }
                (other, _) => other,
            },
            kind: self.provider_kind(Kind::Text),
            key: Some(key),
            when: When::NextChat,
            resets: false,
            next: None,
        }
    }

    fn effort(&self) -> Entry {
        let key = self.of_provider("reasoning_effort");
        let flag = self.launch.flags.effort;
        let own = self
            .remembered()
            .reasoning_effort
            .filter(|_| flag.is_none());
        let value = flag
            .or(own)
            .or(self.chosen.and_then(|provider| provider.reasoning_effort));
        let anthropic = self
            .chosen
            .is_some_and(|provider| provider.provider_type.eq_ignore_ascii_case("anthropic"));
        let kind = if anthropic {
            Kind::Fixed(
                "Requests to an Anthropic provider carry no reasoning effort, so there is \
                 nothing for this to change."
                    .to_string(),
            )
        } else {
            self.provider_kind(Kind::Choice(
                ["none", "minimal", "low", "medium", "high"]
                    .into_iter()
                    .map(|level| Choice::new(level, ""))
                    .collect(),
            ))
        };
        Entry {
            id: Id::Effort,
            group: Group::Model,
            name: "reasoning effort",
            word: "effort",
            about: "How much the model reasons before it answers, on a model that takes the \
                    setting.",
            shown: match value {
                Some(level) => level.to_string(),
                None if anthropic => "not used".to_string(),
                None => "the model's own".to_string(),
            },
            value: value.map(|level| level.to_string()),
            source: if flag.is_some() {
                Source::Flag("--reasoning-effort")
            } else if own.is_some() {
                Source::ThisSession
            } else {
                self.source(&key)
            },
            kind,
            key: Some(key),
            when: When::AtOnce,
            resets: true,
            next: None,
        }
    }

    fn temperature(&self) -> Entry {
        let key = self.of_provider("temperature");
        let flag = self.launch.flags.temperature;
        let own = self.remembered().temperature.filter(|_| flag.is_none());
        let value = flag
            .or(own)
            .or(self.chosen.and_then(|provider| provider.temperature));
        Entry {
            id: Id::Temperature,
            group: Group::Model,
            name: "temperature",
            word: "temperature",
            about: "How varied the model's wording is. Lower is steadier.",
            shown: value.map_or_else(|| "the provider's own".to_string(), number),
            value: value.map(number),
            source: if flag.is_some() {
                Source::Flag("--temperature")
            } else if own.is_some() {
                Source::ThisSession
            } else {
                self.source(&key)
            },
            kind: self.provider_kind(Kind::Decimal {
                least: 0.0,
                most: 2.0,
            }),
            key: Some(key),
            when: When::AtOnce,
            resets: true,
            next: None,
        }
    }

    fn answer_limit(&self) -> Entry {
        let key = self.of_provider("max_tokens");
        let flag = self.launch.flags.max_tokens;
        let value = flag.or(self.chosen.and_then(|provider| provider.max_tokens));
        Entry {
            id: Id::AnswerLimit,
            group: Group::Model,
            name: "answer limit",
            word: "max-tokens",
            about: "The most tokens the model may write in one reply.",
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
            kind: self.provider_kind(Kind::Whole {
                least: 1,
                most: u64::from(u32::MAX),
            }),
            key: Some(key),
            when: When::NextChat,
            resets: true,
            next: None,
        }
    }

    /// Whether a key is set and where it is read from. Never the key.
    fn api_key(&self) -> Entry {
        let (shown, source) = self.chosen.map_or_else(
            || ("not set".to_string(), Source::Default),
            |provider| match key_source(provider, |name| {
                std::env::var(name).is_ok_and(|value| !value.is_empty())
            }) {
                Some(source) => ("set".to_string(), source),
                None => ("not set".to_string(), Source::Default),
            },
        );
        Entry {
            id: Id::ApiKey,
            group: Group::Model,
            name: "API key",
            word: "key",
            about: "Whether the provider's key is set, and where it is read from.",
            value: None,
            shown,
            source,
            kind: Kind::Fixed(
                "A key is never typed here or shown. Put it in the environment variable the \
                 configuration names with api_key_env."
                    .to_string(),
            ),
            key: None,
            when: When::NextChat,
            resets: false,
            next: None,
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
        let allowlist = config
            .tool_policy
            .as_ref()
            .is_some_and(|policy| policy.allow.is_some());
        let kind = if allowlist {
            Kind::Fixed(
                "The configuration lists the tools that may run under [tool_policy] allow. \
                 Those run, and nothing else is offered to the model, so there is nothing \
                 left to approve."
                    .to_string(),
            )
        } else {
            Kind::Choice(vec![
                Choice::new("ask", "shows you each change and waits for a yes"),
                Choice::new("auto", "runs every tool without asking"),
                Choice::new("deny", "refuses every tool that can change something"),
            ])
        };
        Entry {
            id: Id::Approval,
            group: Group::Safety,
            name: "approval",
            word: "approval",
            about: "What happens when the model asks for a tool that can change something.",
            value: mode.map(|mode| mode.as_str().to_string()),
            shown: match mode {
                _ if allowlist => "by the allow list".to_string(),
                Some(mode) => approval_shown(mode).to_string(),
                None => "asks in a chat, refuses elsewhere".to_string(),
            },
            source: if allowlist {
                Source::File
            } else if self.launch.approval_flag.is_some() {
                Source::Flag("--approval")
            } else {
                self.source(&key)
            },
            kind,
            key: Some(key),
            when: When::AtOnce,
            resets: false,
            next: None,
        }
    }

    fn sandbox(&self) -> Entry {
        let key = key(["sandbox", "enabled"]);
        let section = self.launch.config.sandbox.as_ref();
        let saved = match section {
            Some(section) => section.enabled != Some(false),
            None => SANDBOX_BY_DEFAULT,
        };
        let on = self.running.map_or(saved, |running| running.sandboxed);
        let own_profile = section.is_some_and(|section| {
            section.hardening.is_some()
                || section.limits.is_some()
                || section.env_allowlist.is_some()
                || section.paths.is_some()
        });
        let kind = if !SANDBOX_BY_DEFAULT && section.is_none() {
            Kind::Fixed(
                "On this system the sandbox is off unless the configuration has a [sandbox] \
                 section that sets one up."
                    .to_string(),
            )
        } else {
            switch(
                "commands and file writes run in a child process held to the workspace",
                "commands run with everything you can reach",
            )
        };
        Entry {
            id: Id::Sandbox,
            group: Group::Safety,
            name: "sandbox",
            word: "sandbox",
            about: "Whether shell commands and file writes run in a sandbox.",
            value: Some(if on { "on" } else { "off" }.to_string()),
            shown: match (on, own_profile) {
                (true, true) => "on, your own profile".to_string(),
                (true, false) => "on".to_string(),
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
            kind,
            key: Some(key),
            when: When::NextChat,
            resets: false,
            next: None,
        }
    }

    fn spend_cap(&self) -> Entry {
        let key = key(["budget", "total_usd"]);
        let cap = self
            .launch
            .config
            .budget
            .as_ref()
            .and_then(|budget| budget.total_usd);
        Entry {
            id: Id::SpendCap,
            group: Group::Safety,
            name: "spend cap",
            word: "cap",
            about: "The most a run may spend, in dollars, at the prices in the configuration.",
            value: cap.map(number),
            shown: cap.map_or_else(|| "none".to_string(), dollars),
            source: self.source(&key),
            kind: Kind::Dollars,
            key: Some(key),
            when: When::NextChat,
            resets: true,
            next: None,
        }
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
        let configured = self
            .chosen
            .and_then(|provider| provider.context_window_tokens);
        let section = self
            .launch
            .config
            .context
            .as_ref()
            .and_then(|context| context.max_tokens);
        let (size, source) = match self.running.and_then(|running| running.window) {
            Some((size, found)) => (
                Some(size),
                match found {
                    ContextWindowSource::ProviderSetting => self.source(&key),
                    ContextWindowSource::ContextSetting => {
                        Source::Because("[context] max_tokens".to_string())
                    }
                    other => Source::Because(other.to_string()),
                },
            ),
            None => match (configured, section) {
                (Some(size), _) => (Some(size), self.source(&key)),
                (None, Some(size)) => (
                    Some(size),
                    Source::Because("[context] max_tokens".to_string()),
                ),
                (None, None) => (None, Source::Default),
            },
        };
        Entry {
            id: Id::Window,
            group: Group::Context,
            name: "window",
            word: "context",
            about: "How many tokens of conversation the model is sent at most.",
            value: size.map(|size| size.to_string()),
            shown: size.map_or_else(
                || "the model's own".to_string(),
                |size| format!("{} tokens", grouped(size as u64)),
            ),
            source,
            kind: self.provider_kind(Kind::Whole {
                least: 1024,
                most: 100_000_000,
            }),
            key: Some(key),
            when: When::NextChat,
            resets: true,
            next: None,
        }
    }

    fn summaries(&self) -> Entry {
        let key = key(["context", "auto_compact"]);
        let asked = self
            .launch
            .config
            .context
            .as_ref()
            .and_then(|context| context.auto_compact);
        let on = self.running.map(|running| running.summaries).or(asked);
        Entry {
            id: Id::Summaries,
            group: Group::Context,
            name: "summaries",
            word: "summaries",
            about: "Whether a long conversation is summarized when the window fills, instead \
                    of its oldest messages being left out.",
            value: on.map(|on| if on { "on" } else { "off" }.to_string()),
            shown: match on {
                Some(true) => "on".to_string(),
                Some(false) => "off".to_string(),
                None => "on for a known window".to_string(),
            },
            source: self.source(&key),
            kind: switch(
                "an extra request to the model writes the summary",
                "the oldest messages are left out",
            ),
            key: Some(key),
            when: When::NextChat,
            resets: true,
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
        let read = self
            .launch
            .config
            .cli
            .as_ref()
            .and_then(|cli| cli.agents_md)
            .unwrap_or(true);
        Entry {
            id: Id::AgentsMd,
            group: Group::Chat,
            name: "AGENTS.md",
            word: "agents",
            about: "Whether the workspace's AGENTS.md files are given to the model as \
                    instructions.",
            value: Some(if read { "on" } else { "off" }.to_string()),
            shown: if read { "read" } else { "ignored" }.to_string(),
            source: self.source(&key),
            kind: switch("read at the start of each chat", "ignored"),
            key: Some(key),
            when: When::NextChat,
            resets: true,
            next: None,
        }
    }

    fn tool_rounds(&self) -> Entry {
        let key = key(["defaults", "max_tool_rounds"]);
        let configured = self
            .launch
            .config
            .defaults
            .as_ref()
            .and_then(|defaults| defaults.max_tool_rounds);
        let rounds = self
            .running
            .map(|running| running.tool_rounds)
            .or(configured)
            .unwrap_or(crate::prompt::DEFAULT_MAX_TOOL_ROUNDS);
        Entry {
            id: Id::ToolRounds,
            group: Group::Chat,
            name: "tool rounds",
            word: "rounds",
            about: "How many times in one turn the model may call tools and read the results.",
            value: Some(rounds.to_string()),
            shown: format!("{} a turn", grouped(rounds as u64)),
            source: self.source(&key),
            kind: Kind::Whole {
                least: 1,
                most: 100_000,
            },
            key: Some(key),
            when: When::NextChat,
            resets: true,
            next: None,
        }
    }
}

/// Where a provider's key is read from, in the order a launch tries them.
/// `is_set` says whether an environment variable holds something.
fn key_source(provider: &NamedProviderConfig, is_set: impl Fn(&str) -> bool) -> Option<Source> {
    if let Some(variable) = provider.api_key_env.as_deref().filter(|name| is_set(name)) {
        return Some(Source::Environment(variable.to_string()));
    }
    let standard = match provider.provider_type.to_lowercase().as_str() {
        "anthropic" => Some("ANTHROPIC_API_KEY"),
        "openai" => Some("OPENAI_API_KEY"),
        _ => None,
    };
    if let Some(variable) = standard.filter(|name| is_set(name)) {
        return Some(Source::Environment(variable.to_string()));
    }
    if let Some(path) = &provider.api_key_file {
        return Some(Source::Because(format!("the file {}", path.display())));
    }
    provider.api_key.as_ref().map(|_| Source::File)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::cli::settings::Keep;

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
            remembered: Remembered::default(),
            windows: Vec::new(),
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
        chat.remembered = Remembered {
            reasoning_effort: Some(ReasoningEffort::Low),
            temperature: Some(0.2),
            ..Remembered::default()
        };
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
        // An Anthropic provider is sent no reasoning effort.
        let sheet = sheet_of(&FILE.replace("\"local\"", "\"claude\""), None);
        let effort = sheet.entry(Id::Effort).expect("listed");
        assert_eq!(effort.shown, "not used");
        assert!(matches!(&effort.kind, Kind::Fixed(why) if why.contains("Anthropic")));

        // An allow list decides everything, so the mode has nothing to do.
        let listed = format!("{FILE}\n[tool_policy]\nallow = [\"read_file\"]\n");
        let approval = sheet_of(&listed, None);
        let approval = approval.entry(Id::Approval).expect("listed");
        assert_eq!(approval.shown, "by the allow list");
        assert!(!approval.changes());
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
        assert_eq!(dollars(5.0), "$5.00");
        assert_eq!(dollars(1234.5), "$1,234.50");
        if let Some(home) = dirs::home_dir() {
            assert_eq!(
                tilde(&home.join("code")),
                format!("~{}code", std::path::MAIN_SEPARATOR)
            );
        }
        assert_eq!(tilde(Path::new("/elsewhere/x")), "/elsewhere/x");
    }
}
