//! Shared runtime bootstrap for CLI commands.
//!
//! Initializes the ActonAI runtime and database from CLI options.
//!
//! # Signals and systemd
//!
//! Every command built on [`CliRuntime`] drains on `SIGTERM`: the turn already
//! running finishes, and no new one starts. `run-job` therefore completes its
//! single prompt and exits 0, and `heartbeat` finishes the entry in hand and
//! reports the rest as deferred rather than failed.
//!
//! It also sends `READY=1` once the runtime is up and `STOPPING=1` when the
//! signal arrives, so a `Type=notify` unit can tell "started" from "serving"
//! and give the drain a `TimeoutStopSec` to finish in. Both are no-ops outside
//! systemd.
//!
//! One gap, deliberately left rather than papered over: `chat`'s interactive
//! REPL blocks in the line editor, so a `SIGTERM` that arrives while it sits
//! at an idle prompt is not noticed until the next turn is attempted, which is
//! then refused. Interrupting a blocked terminal read cleanly needs a REPL
//! redesign, and a half-done version that leaves the terminal in raw mode
//! would be worse than the gap.

use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::cli::trust::Trust;
use crate::cli::ConfigSource;
use crate::config;
use crate::facade::{ActonAI, ActonAIBuilder};
use crate::memory::persistence;
use crate::memory::{
    FactStore, FactStoreConfig, MemoryTold, PersistenceConfig, ProjectMemory, ProjectMemoryConfig,
    WhatWasTold,
};
use crate::safe_defaults::SafeDefaults;
use libsql::Connection;
use std::io::IsTerminal;
use std::path::PathBuf;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// Shared runtime state for CLI commands.
pub struct CliRuntime {
    /// The ActonAI high-level API handle.
    pub ai: ActonAI,
    /// Database path for direct connection access.
    db_path: String,
    /// Where project facts are kept.
    fact_store: FactStoreConfig,
    /// The workspace's `AGENTS.md` files, when the run uses them and any
    /// exist, those that were left out among them.
    instructions: Option<crate::instructions::AgentInstructions>,
    /// The configuration the runtime was launched from, credentials
    /// removed. What a run record stores as the run's exact settings.
    effective: config::ActonAIConfig,
    /// The run's approvals, when any call can be refused or asked about.
    approvals: Option<crate::cli::approval::Approvals>,
    /// The API keys the providers are called with, so that a file the run
    /// writes can be checked for them.
    secrets: Vec<String>,
}

impl CliRuntime {
    /// Bootstrap the full runtime from CLI options.
    ///
    /// Loads config, launches ActonAI. Database connections are opened
    /// on-demand via [`connection()`](Self::connection) to avoid lock
    /// contention with SQLite.
    ///
    /// `skill_paths` appends to whatever `[skills] paths` the loaded config
    /// supplied — CLI and config union. Passing `&[]` is equivalent to
    /// supplying no programmatic skill paths.
    pub async fn new<'a>(
        config_path: impl Into<ConfigSource<'a>>,
        provider_override: Option<&str>,
        skill_paths: &[PathBuf],
        trust: &crate::cli::trust::TrustArgs,
    ) -> Result<Self, CliError> {
        let source = config_path.into();
        let (config, _, _) = Self::load_config(source)?;
        // Nobody is at the terminal for the commands that launch this way.
        let trust = Trust::resolve(trust, config.cli.as_ref(), false)?;
        Self::from_config(
            config,
            source.explicit,
            provider_override,
            skill_paths,
            None,
            &trust,
        )
        .await
    }

    /// Return the config and its directory so job files resolve relative to
    /// the same source, including when the config was discovered
    /// automatically. The third value is the file itself, when one was read.
    pub(super) fn load_config(
        source: ConfigSource<'_>,
    ) -> Result<(config::ActonAIConfig, PathBuf, Option<PathBuf>), CliError> {
        let (config, resolved) = source.load()?;
        let Some(path) = resolved else {
            tracing::info!("no config file found");
            return Ok((config, PathBuf::new(), None));
        };
        tracing::info!(path = %path.display(), "loaded config");
        let config_dir = path.parent().map(PathBuf::from).unwrap_or_default();
        Ok((config, config_dir, Some(path)))
    }

    /// Launch with an optional list of the exact tool names a job requested.
    pub(super) async fn from_config(
        config: config::ActonAIConfig,
        config_path: Option<&PathBuf>,
        provider_override: Option<&str>,
        skill_paths: &[PathBuf],
        tools: Option<&[&str]>,
        trust: &Trust,
    ) -> Result<Self, CliError> {
        Self::from_config_with(
            config,
            config_path,
            provider_override,
            skill_paths,
            tools,
            trust,
            |builder| builder,
        )
        .await
    }

    /// As [`new`](Self::new), with a last word on the builder before launch.
    ///
    /// `customize` runs after the config file, the provider override, and the
    /// CLI's own settings are applied, so what it sets wins. `serve` uses it to
    /// subscribe to ticks and to name the tick journal.
    pub async fn with_builder<'a>(
        config_path: impl Into<ConfigSource<'a>>,
        provider_override: Option<&str>,
        skill_paths: &[PathBuf],
        trust: &crate::cli::trust::TrustArgs,
        customize: impl FnOnce(ActonAIBuilder) -> ActonAIBuilder,
    ) -> Result<Self, CliError> {
        let source = config_path.into();
        let (config, _, _) = Self::load_config(source)?;
        // Nobody is at the terminal for the commands that launch this way.
        let trust = Trust::resolve(trust, config.cli.as_ref(), false)?;
        Self::from_config_with(
            config,
            source.explicit,
            provider_override,
            skill_paths,
            None,
            &trust,
            customize,
        )
        .await
    }

    /// The launch behind every constructor. `customize` has the last word
    /// on the builder.
    pub(super) async fn from_config_with(
        mut config: config::ActonAIConfig,
        config_path: Option<&PathBuf>,
        provider_override: Option<&str>,
        skill_paths: &[PathBuf],
        tools: Option<&[&str]>,
        trust: &Trust,
        customize: impl FnOnce(ActonAIBuilder) -> ActonAIBuilder,
    ) -> Result<Self, CliError> {
        if config.providers.is_empty() {
            crate::cli::first_run::provider_from_environment(&mut config)?;
        }
        for (name, p) in &config.providers {
            tracing::info!(
                provider = %name,
                provider_type = %p.provider_type,
                model = %p.model,
                base_url = %p.base_url.as_deref().unwrap_or(""),
                "provider configured",
            );
        }
        if let Some(default) = &config.default_provider {
            let model = config
                .providers
                .get(default)
                .map(|p| p.model.as_str())
                .unwrap_or("?");
            tracing::info!(
                default_provider = %default,
                model = %model,
                "config default provider",
            );
        }
        if let Some(provider) = provider_override {
            tracing::info!(provider = %provider, "provider override from CLI");
        }
        if !skill_paths.is_empty() {
            tracing::info!(count = skill_paths.len(), "skill paths from CLI",);
            for p in skill_paths {
                tracing::debug!(path = %p.display(), "skill path");
            }
        }

        // The command tells the model what day it is unless the config says
        // not to: the people it talks to ask about the present. A program
        // that embeds the library decides that for itself, so the library's
        // own default is off. `run-job` and `eval` settle it before they get
        // here.
        config
            .defaults
            .get_or_insert_with(Default::default)
            .date_in_prompt
            .get_or_insert(true);

        // Taken after the first-run provider is in, so it describes the
        // runtime that launches rather than the file that was read.
        let effective = crate::config::scrub::scrub_secrets(config.clone());
        let mut secrets: Vec<String> = config
            .providers
            .values()
            .map(config::NamedProviderConfig::resolve_api_key)
            .filter(|key| !key.is_empty())
            .collect();
        // The search service's key is kept out of what the run writes down
        // too. A section that cannot be resolved is the launch's to report.
        let search = config.web_search.clone().unwrap_or_default();
        if let Ok(provider) = crate::tools::builtins::SearchProvider::from_config(&search, |name| {
            std::env::var(name).ok()
        }) {
            secrets.extend(provider.api_key().map(str::to_string));
        }
        secrets.sort();
        secrets.dedup();

        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        let chatgpt_providers: Vec<String> = config
            .providers
            .iter()
            .filter(|(_, provider)| provider.provider_type.eq_ignore_ascii_case("chatgpt"))
            .map(|(name, _)| name.clone())
            .collect();

        let mut builder = ActonAI::builder()
            .app_name("acton-ai")
            // A chat lays its session's own effort and temperature over what
            // its provider was started with, and tells the person so.
            .sampling_stays();

        // Stage CLI-supplied skill paths before apply_config so they appear
        // first in the resulting list; config-supplied paths append.
        if !skill_paths.is_empty() {
            builder = builder.with_skill_paths(skill_paths);
        }

        let db_path = resolve_db_path(config_path, &config);
        let fact_store = FactStoreConfig::shared(&config, config_path.map(PathBuf::as_path));

        // The three defaults that make a fresh CLI safe to point at a
        // project: tools confined to the workspace, shell commands and file
        // writes in a sandbox that starts there, and approval before anything
        // that can change something. See `cli::trust`.
        let sandboxed_by_default =
            config.sandbox.is_none() && crate::cli::trust::SANDBOX_BY_DEFAULT;
        let approvals = trust.approvals(
            config
                .tool_policy
                .as_ref()
                .is_some_and(|policy| policy.allow.is_some()),
        );
        let mut defaults = SafeDefaults::new(&trust.workspace);
        defaults = match &approvals {
            Some(approvals) => {
                let approvals = approvals.clone();
                defaults.ask(move |invocation| {
                    let approvals = approvals.clone();
                    async move { approvals.decide(invocation).await }
                })
            }
            // Approved in writing: by `--approval auto`, an allowlist in the
            // config, or a job's own list of tools.
            None => defaults.approve_everything(),
        };
        if let Some(names) = tools {
            defaults = defaults.builtin_tools(names.iter().copied());
        }
        tracing::info!(
            workspace = %trust.workspace.display(),
            approval = %trust.approval,
            sandbox_default = sandboxed_by_default,
            "trust settings",
        );
        // One call, the same one an application makes: the config, the
        // workspace, the sandbox, approval, then the built-in tools.
        builder = builder.with_safe_defaults(config, defaults)?;
        if let Some(path) = config_path {
            builder = builder.config_file(path);
        }
        // With a desk, a shell command can always be put to a person; the
        // desk is told below whether this run has to.
        builder = builder.shell_asked_each_time(approvals.is_some());
        // Whatever model this run uses, and whether or not anyone is
        // signed in now: a sign-in made once, or made in another terminal
        // while this run goes on, is not for its tools to read.
        if let Some(folder) = crate::cli::chatgpt_dir() {
            builder = builder.keep_tools_out_of(folder);
        }

        if let Some(provider) = provider_override {
            builder = builder.default_provider(provider);
        }

        // Unconditional, and not something the config file can switch off: the
        // alternative to draining on SIGTERM is dying mid-turn, and a turn that
        // has already run a tool has already changed the world. Nothing here
        // needs a socket — the gate is in-process state.
        builder = builder.drain_on_sigterm();
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        if !chatgpt_providers.is_empty() {
            builder = builder.chatgpt(crate::cli::chatgpt_app()?);
        }
        builder = customize(builder);

        let ai = builder.launch().await?;

        // A run that would use a ChatGPT plan with nobody signed in stops
        // here, before any work, and says how to sign in. Nothing but
        // `login` opens a browser: a job or an eval has nobody to finish
        // a sign-in. A chat with a person at the keyboard starts, says so
        // and takes `/login`.
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        if !trust.adjustable
            && chatgpt_providers
                .iter()
                .any(|name| name == ai.default_provider_name())
        {
            if let Some(reason) = chatgpt_not_ready(&ai).await {
                let provider = ai.default_provider_name().to_string();
                ai.shutdown().await?;
                return Err(CliError::sign_in_required(format!(
                    "provider '{provider}' uses your ChatGPT plan, and {reason}"
                )));
            }
        }

        // The hook above reaches a desk that needs the runtime to live on.
        if let Some(approvals) = &approvals {
            approvals.open(&mut ai.runtime().clone()).await;
            if ai.shell_needs_asking() {
                approvals.ask_each_time("bash").await;
            }
        }

        // Skill and MCP tool names are only known after discovery. An
        // unavailable name must never silently widen the job's tool set.
        if let Some(names) = tools {
            let available = ai.injected_tool_names();
            if let Some(name) = names
                .iter()
                .copied()
                .find(|&name| !available.iter().any(|tool| tool == name))
            {
                ai.shutdown().await?;
                return Err(CliError::configuration(format!(
                    "unknown job tool '{name}'"
                )));
            }
        }

        // Only now: with `Type=notify`, systemd holds `systemctl start` open
        // until this arrives, so it has to mean "providers resolved, tools
        // registered, MCP servers connected", not "the process started".
        // A no-op when nothing set $NOTIFY_SOCKET, which is most of the time.
        crate::introspection::sd_notify::notify_ready();
        if let Some(socket) = ai.introspection_socket() {
            tracing::info!(socket = %socket.display(), "introspection socket listening");
        }

        tracing::info!(
            default_provider = %ai.default_provider_name(),
            provider_count = ai.provider_count(),
            max_tool_rounds = ai.default_max_tool_rounds(),
            skills_loaded = ai.skills().map(|r| r.len()).unwrap_or(0),
            context_max_tokens = ai.context_window().map(|c| c.config().max_tokens).unwrap_or(0),
            context_source = %ai
                .context_window_source(ai.default_provider_name())
                .map(|source| source.to_string())
                .unwrap_or_else(|| "disabled".to_string()),
            context_estimator = ai.context_window().map(|c| c.estimator_name()).unwrap_or("disabled"),
            db_path = %db_path,
            "runtime launched",
        );

        Ok(Self {
            ai,
            db_path,
            fact_store,
            instructions: discover_instructions(trust),
            effective,
            approvals,
            secrets,
        })
    }

    /// The run's approvals, for whoever can put a question to a person.
    ///
    /// `None` when the run never refuses or asks.
    #[must_use]
    pub const fn approvals(&self) -> Option<&crate::cli::approval::Approvals> {
        self.approvals.as_ref()
    }

    /// The configuration this runtime was launched from, with every
    /// credential replaced by a marker.
    #[must_use]
    pub fn effective_config(&self) -> &config::ActonAIConfig {
        &self.effective
    }

    /// Adds the workspace's `AGENTS.md` instructions to a system prompt.
    ///
    /// The instructions follow the prompt the operator wrote, so that prompt
    /// stays the frame and the project's files fill it in. Returned
    /// unchanged when the run uses no instruction files.
    #[must_use]
    pub fn system_prompt(&self, base: &str) -> String {
        match self.instructions.as_ref().filter(|found| !found.is_empty()) {
            None => base.to_string(),
            Some(instructions) if base.trim().is_empty() => instructions.context_fragment(),
            Some(instructions) => format!("{base}\n\n{}", instructions.context_fragment()),
        }
    }

    /// Fingerprints of the instruction files in play, for a turn's audit
    /// entry and run record. Paths and hashes, never contents.
    #[must_use]
    pub fn context_sources(&self) -> Vec<crate::audit::ContextSource> {
        self.instructions
            .as_ref()
            .map(crate::instructions::AgentInstructions::context_sources)
            .unwrap_or_default()
    }

    /// One line for the person about each `AGENTS.md` file that is there and
    /// was not used, with the reason.
    ///
    /// A project chooses where its link leads, so the path is made safe to
    /// print.
    #[must_use]
    pub(crate) fn instructions_left_out(&self) -> Vec<String> {
        self.instructions
            .iter()
            .flat_map(crate::instructions::AgentInstructions::left_out)
            .map(|file| {
                let said = format!("{} {}", file.path.display(), why_left_out(&file.reason));
                format!(
                    "Left out of the instructions: {}",
                    crate::cli::chat_ui::printable(&said)
                )
            })
            .collect()
    }

    /// Warns of each `AGENTS.md` file that was left out, for a run with no
    /// screen of its own to say it on.
    pub(crate) fn warn_of_instructions_left_out(&self) {
        for note in self.instructions_left_out() {
            tracing::warn!("{note}");
        }
    }

    /// Everything that must not be written into a record that is started
    /// now: the API keys, and the tokens of a ChatGPT sign-in as they are
    /// at this moment. Those are replaced about once an hour, so this is
    /// asked for each record and not once for the run.
    pub(crate) async fn record_secrets(&self) -> Vec<String> {
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        if let Some(chatgpt) = self.ai.chatgpt() {
            let mut secrets = self.secrets.clone();
            secrets.extend(chatgpt.tokens_to_scrub().await);
            return secrets;
        }
        self.secrets.clone()
    }

    /// A way to ask again, later, for the tokens that must not be written
    /// down. A token renewed while a run goes on is not in the list read
    /// when its record was started.
    pub(crate) fn live_secrets(&self) -> LiveSecrets {
        LiveSecrets {
            #[cfg(any(feature = "tls-ring", feature = "fips"))]
            chatgpt: self.ai.chatgpt().cloned(),
        }
    }

    /// Where the records of a conversation's chat turns are kept: a
    /// directory of its own beside the session database.
    #[must_use]
    pub(crate) fn turns_directory(&self, conversation: &crate::types::ConversationId) -> PathBuf {
        let beside = std::path::Path::new(&self.db_path)
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        beside.join("turns").join(conversation.to_string())
    }

    /// Where a session of this run's database is taken for one process.
    #[must_use]
    pub(crate) fn session_locks(&self) -> crate::cli::session_lock::SessionLocks {
        crate::cli::session_lock::SessionLocks::beside(std::path::Path::new(&self.db_path))
    }

    /// Opens a database connection and ensures the schema is initialized.
    ///
    /// Each call opens a fresh connection — callers should hold the
    /// connection for the duration of their transaction, then drop it.
    pub async fn connection(&self) -> Result<Connection, CliError> {
        let config = PersistenceConfig::new(&self.db_path);
        let (_db, conn) = persistence::connect(&config).await?;
        Ok(conn)
    }

    /// Starts the actor that owns the session database for this run, and
    /// answers once it is ready.
    ///
    /// The store is a root actor on the runtime, so
    /// [`shutdown`](Self::shutdown) stops it with everything else. Started on
    /// request and not at launch: a command that keeps no session, as most
    /// runs of an eval do not, never opens the database.
    ///
    /// # Errors
    ///
    /// When the database cannot be opened, or another process kept it busy
    /// for longer than the store waits.
    pub async fn open_store(&self) -> Result<acton_reactive::prelude::ActorHandle, CliError> {
        use acton_reactive::prelude::ActorHandleInterface as _;

        let mut runtime = self.ai.runtime().clone();
        let store = crate::memory::MemoryStore::spawn_with_time_source(
            &mut runtime,
            self.ai.time_source().clone(),
        )
        .await;
        store
            .ask_with_timeout(
                crate::memory::InitMemoryStore {
                    config: PersistenceConfig::new(&self.db_path),
                },
                crate::cli::chat_session::STORE_REPLY,
            )
            .await
            .map_err(|error| {
                CliError::request(format!(
                    "the session store did not come up for '{}': {error}",
                    self.db_path
                ))
            })?
            .result?;
        Ok(store)
    }

    /// Starts the actor that keeps project facts for this run. It is ready
    /// when this returns, and stops with the runtime.
    ///
    /// # Errors
    ///
    /// When the file of facts cannot be opened, or a newer acton-ai set it
    /// up in a way this one may not write to.
    pub(crate) async fn open_facts(
        &self,
    ) -> Result<acton_reactive::prelude::ActorHandle, CliError> {
        let mut runtime = self.ai.runtime().clone();
        let time = self.ai.time_source().clone();
        FactStore::start_with_time_source(&mut runtime, &self.fact_store, time)
            .await
            .map_err(|error| CliError::request(format!("project memory: {error}")))
    }

    /// Starts the actor that owns what one run's model is told of its
    /// project's memory, and gives that.
    ///
    /// # Errors
    ///
    /// When the store does not answer or cannot read the facts.
    pub(crate) async fn open_memory(
        &self,
        config: ProjectMemoryConfig,
    ) -> Result<(acton_reactive::prelude::ActorHandle, MemoryTold), CliError> {
        use acton_reactive::prelude::ActorHandleInterface as _;
        let failed = |error: String| CliError::request(format!("project memory: {error}"));
        let mut runtime = self.ai.runtime().clone();
        let memory = ProjectMemory::start(&mut runtime, config)
            .await
            .map_err(|error| failed(error.to_string()))?;
        let told = memory
            .ask(WhatWasTold)
            .await
            .map_err(|error| failed(error.to_string()))?;
        Ok((memory, told))
    }

    /// Gracefully shut down the runtime.
    pub async fn shutdown(self) -> Result<(), CliError> {
        self.ai.shutdown().await?;
        Ok(())
    }

    /// Shuts the runtime down through a shared reference, for a command
    /// whose tasks each held the runtime and have all finished.
    pub async fn shutdown_shared(&self) -> Result<(), CliError> {
        self.ai.clone().shutdown().await?;
        Ok(())
    }
}

/// Why an instruction file was not used, as the end of a sentence that
/// begins with its path.
fn why_left_out(reason: &crate::instructions::LeftOutReason) -> String {
    use crate::instructions::LeftOutReason;

    match reason {
        LeftOutReason::OutsideWorkspace { target } => {
            format!(
                "links to {}, which is outside the project",
                target.display()
            )
        }
        LeftOutReason::NotAFile => "is not a regular file".to_string(),
        LeftOutReason::TooLarge { limit } => format!("is larger than {} KiB", limit / 1024),
        LeftOutReason::NotText => "is not UTF-8 text".to_string(),
        LeftOutReason::Unreadable { error } => format!("could not be read: {error}"),
    }
}

/// Finds the `AGENTS.md` files that apply to the workspace.
///
/// A file that cannot be used is kept with its reason, for the command to
/// tell the person, and does not fail the run: instructions are advice to the
/// model, and a run that refuses to start over an unreadable advice file
/// helps nobody.
fn discover_instructions(trust: &Trust) -> Option<crate::instructions::AgentInstructions> {
    if !trust.agents_md {
        return None;
    }
    match crate::instructions::AgentInstructions::discover(&trust.workspace) {
        Ok(instructions) if instructions.is_empty() && instructions.left_out().is_empty() => None,
        Ok(instructions) => {
            for layer in instructions.layers() {
                tracing::info!(path = %layer.path.display(), "loaded AGENTS.md");
            }
            Some(instructions)
        }
        Err(error) => {
            tracing::warn!("skipping AGENTS.md instructions: {error}");
            None
        }
    }
}

/// Why the ChatGPT plan cannot be used right now, or `None` when it can.
#[cfg(any(feature = "tls-ring", feature = "fips"))]
pub(crate) async fn chatgpt_not_ready(ai: &ActonAI) -> Option<String> {
    let status = ai.chatgpt()?.status().await.ok()?;
    if status.can_use_plan() {
        return None;
    }
    Some(
        match status.account {
            None => "nobody is signed in",
            Some(account) if !account.signed_in => "the sign-in has ended or was signed out",
            Some(_) => "the sign-in does not include permission to use the plan",
        }
        .to_string(),
    )
}

/// Resolve the database path from config or XDG data directory.
pub(crate) fn resolve_db_path(
    config_path: Option<&PathBuf>,
    config: &config::ActonAIConfig,
) -> String {
    let path = config::session_database(config, config_path.map(PathBuf::as_path));
    // The folder in the person's data directory may not be there yet.
    if let Some(folder) = dirs::data_dir().map(|data| data.join("acton-ai")) {
        if std::path::Path::new(&path).parent() == Some(folder.as_path()) {
            let _ = crate::owner_only::create_dir_all(&folder);
        }
    }
    path
}

/// Where log lines go once the chat screen owns the terminal. Set once, by
/// [`divert_logs`]; `None` inside means there is nowhere to write them.
static DIVERTED: std::sync::OnceLock<Option<std::fs::File>> = std::sync::OnceLock::new();

/// How many writes have gone to the diverted log.
static DIVERTED_WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The file log lines are diverted to.
#[must_use]
pub fn diverted_log_path() -> Option<PathBuf> {
    Some(
        dirs::data_dir()?
            .join("acton-ai")
            .join("logs")
            .join("chat.log"),
    )
}

/// Sends log lines to a file from now on, for the rest of the process.
///
/// The interactive chat keeps a few rows at the bottom of the terminal up to
/// date, and a warning written to stderr lands in the middle of them. The
/// lines are kept, in [`diverted_log_path`], and the chat says on its way
/// out if there were any.
pub fn divert_logs() {
    DIVERTED.get_or_init(|| {
        let path = diverted_log_path()?;
        // A log can quote a chat, so it is the owner's alone, like the
        // database.
        crate::owner_only::create_dir_all(path.parent()?).ok()?;
        let _ = crate::owner_only::keep(&path);
        crate::owner_only::options()
            .create(true)
            .append(true)
            .open(path)
            .ok()
    });
}

/// How many log lines were diverted, when any were.
#[must_use]
pub fn diverted_log_lines() -> u64 {
    DIVERTED_WRITES.load(std::sync::atomic::Ordering::Relaxed)
}

/// A log line without the colour codes it was formatted with for a
/// terminal, which a file has no use for.
fn without_colors(line: &[u8]) -> Vec<u8> {
    let mut plain = Vec::with_capacity(line.len());
    let mut bytes = line.iter().copied().peekable();
    while let Some(byte) = bytes.next() {
        if byte == 0x1b && bytes.peek() == Some(&b'[') {
            // Up to and including the letter that ends the sequence.
            for code in bytes.by_ref() {
                if code.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            plain.push(byte);
        }
    }
    plain
}

/// Writes a log line to stderr, or to the diverted log once there is one.
#[derive(Default)]
struct LogSink;

impl std::io::Write for LogSink {
    fn write(&mut self, line: &[u8]) -> std::io::Result<usize> {
        match DIVERTED.get() {
            None => std::io::stderr().write(line),
            Some(Some(file)) => {
                DIVERTED_WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (&mut &*file).write_all(&without_colors(line))?;
                Ok(line.len())
            }
            // Nowhere to keep it, and the terminal is not ours to write on.
            Some(None) => Ok(line.len()),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match DIVERTED.get() {
            None => std::io::stderr().flush(),
            Some(Some(file)) => (&mut &*file).flush(),
            Some(None) => Ok(()),
        }
    }
}

/// Initialize tracing with the given verbosity.
///
/// Composes two layers into a single subscriber:
/// - stderr (human-readable, colorized when attached to a TTY)
/// - journald (on Linux hosts with a running systemd-journald socket)
///
/// After installation, marks the logging sentinel so the facade's launch-time
/// auto-init does not race to install its own subscriber.
///
/// - quiet: suppress all output
/// - verbosity 0: warn only
/// - verbosity 1: info for acton_ai
/// - verbosity 2: debug for acton_ai
/// - verbosity 3+: trace for acton_ai
pub fn init_tracing(verbosity: u8, quiet: bool) {
    let filter = match (quiet, verbosity) {
        (true, _) => "off".to_string(),
        (_, 0) => "warn".to_string(),
        (_, 1) => "acton_ai=info".to_string(),
        (_, 2) => "acton_ai=debug".to_string(),
        (_, _) => "acton_ai=trace".to_string(),
    };

    let use_ansi = std::io::stderr().is_terminal() && OutputWriter::use_colors();

    let env_filter =
        tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| filter.into());

    let stderr_layer = tracing_subscriber::fmt::layer()
        .with_writer(LogSink::default)
        .with_ansi(use_ansi);

    let journald_cfg = crate::logging::LoggingConfig::default();
    let journald = crate::logging::journald_layer(&journald_cfg);

    let result = tracing_subscriber::registry()
        .with(env_filter)
        .with(stderr_layer)
        .with(journald)
        .try_init();

    if result.is_ok() {
        crate::logging::mark_subscriber_installed();
    }
}

/// Asks the ChatGPT sign-in, when a run has one, for its tokens as they
/// are now.
#[derive(Debug, Clone, Default)]
pub(crate) struct LiveSecrets {
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    chatgpt: Option<crate::chatgpt::ChatGpt>,
}

impl LiveSecrets {
    /// The tokens on disk at this moment. Empty without a sign-in.
    pub(crate) async fn now(&self) -> Vec<String> {
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        if let Some(chatgpt) = &self.chatgpt {
            return chatgpt.tokens_to_scrub().await;
        }
        Vec::new()
    }
}
