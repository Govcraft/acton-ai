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
//! The interactive chat is the exception: a `SIGTERM` ends it as a closed
//! terminal does. The turn is stopped, what it did and wrote so far is saved,
//! and the program ends within 5 seconds.

use crate::cli::chat_ui::ansi::plain;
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
use crate::safe_defaults::SafeStart;
use libsql::Connection;
use std::collections::VecDeque;
use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::PoisonError;
use tracing_subscriber::filter::dynamic_filter_fn;
use tracing_subscriber::layer::{Layer as _, SubscriberExt};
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
    /// The provider the person named for this run.
    named_provider: Option<String>,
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

    /// Launch from a configuration that was read before.
    pub(super) async fn from_config(
        config: config::ActonAIConfig,
        config_path: Option<&PathBuf>,
        provider_override: Option<&str>,
        skill_paths: &[PathBuf],
        trust: &Trust,
    ) -> Result<Self, CliError> {
        Self::from_config_with(
            config,
            config_path,
            provider_override,
            skill_paths,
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
                .provider_named(default)
                .map_or_else(|| "?".to_string(), |p| p.model);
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
        // own default is off, and so is a job's.
        config
            .defaults
            .get_or_insert_with(Default::default)
            .date_in_prompt
            .get_or_insert(true);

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
            .sampling_stays()
            // A command is what it was started as. A chat with a person
            // to tell asks for the opposite.
            .follow_config_file(false);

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
        let has_allowlist = config
            .tool_policy
            .as_ref()
            .is_some_and(|policy| policy.allow.is_some());
        let approvals = trust.approvals(has_allowlist);
        // The command does what `approval = "auto"` says.
        let mut start = SafeStart::new(&trust.workspace).follow_auto();
        start = match &approvals {
            Some(approvals) => start.ask_through(approvals),
            // Approved in writing: by `--approval auto` or an allowlist in
            // the config.
            None => start.approve_everything(),
        };
        if !trust.adjustable {
            start = start.unattended();
        }
        // The chats and what is kept of them. Every sign-in of our own
        // applications is closed by the safe start itself.
        for path in super::own_files::of(&db_path, fact_store.file()) {
            start = start.own_files(path);
        }
        if let Some(path) = config_path {
            start = start.settings_file(path);
        }
        tracing::info!(
            workspace = %trust.workspace.display(),
            approval = %trust.approval,
            sandbox_default = sandboxed_by_default,
            "trust settings",
        );
        // One call, the same one an application makes.
        builder = builder.safe_start(config, start)?;
        if let Some(path) = config_path {
            builder = builder.config_file(path);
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
        // `login` opens a browser. A chat with a person at the keyboard
        // starts, says so and takes `/login`.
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
            named_provider: provider_override.map(ToString::to_string),
        })
    }

    /// The provider the person named for this run, with `--provider` or in
    /// the environment. `None` when the configuration's default answers.
    #[must_use]
    pub(crate) fn named_provider(&self) -> Option<&str> {
        self.named_provider.as_deref()
    }

    /// The run's approvals, for whoever can put a question to a person.
    ///
    /// `None` when the run never refuses or asks.
    #[must_use]
    pub fn approvals(&self) -> Option<&crate::approval::desk::Approvals> {
        self.ai.approvals()
    }

    /// Adds the workspace's `AGENTS.md` instructions to a system prompt.
    ///
    /// The instructions follow the prompt the operator wrote, so that prompt
    /// stays the frame and the project's files fill it in. Returned
    /// unchanged when the run uses no instruction files.
    #[must_use]
    pub fn system_prompt(&self, base: &str) -> String {
        self.instructions
            .as_ref()
            .map_or_else(|| base.to_string(), |found| found.after(base))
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

    /// Warns of each `AGENTS.md` file that was left out, for a run with no
    /// screen of its own to say it on.
    pub(crate) fn warn_of_instructions_left_out(&self) {
        if let Some(found) = &self.instructions {
            warn_of_left_out(found.left_out());
        }
    }

    /// Where what is kept of the chats lies.
    pub(crate) fn chat_files(&self) -> crate::record::ChatFiles {
        crate::record::ChatFiles::beside(&self.db_path)
    }

    /// The file the sessions are in.
    pub(crate) fn session_database(&self) -> &std::path::Path {
        std::path::Path::new(&self.db_path)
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
        let mut runtime = self.ai.runtime().clone();
        let time = self.ai.time_source().clone();
        crate::cli::chat_session::start_store(&mut runtime, time, &self.db_path).await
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
        let secrets = self.ai.secret_source();
        FactStore::start_with_time_source(&mut runtime, &self.fact_store, secrets, time)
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
        let _stopping = Stopping::begins();
        self.ai.shutdown().await?;
        Ok(())
    }
}

/// Warns of each of these `AGENTS.md` files, which are there and were not
/// used, with the reason.
pub(crate) fn warn_of_left_out(files: &[crate::instructions::LeftOutInstructions]) {
    for file in files {
        tracing::warn!("{}", crate::cli::chat_ui::left_out(file));
    }
}

/// Why an instruction file was not used, as the end of a sentence that
/// begins with its path.
pub(crate) fn why_left_out(reason: &crate::instructions::LeftOutReason) -> String {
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
    ai.plan_unavailable().await.map(|why| why.to_string())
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

/// How many ends are under way in which actors stop one another.
static STOPPING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Actors are being stopped, as they should be, while this is kept.
///
/// acton-reactive 12.0.1 logs an error for each child that ends after the
/// actor that supervises it closed its mailbox, which is what every stop of a
/// supervisor looks like, and for a broadcast to an actor that is stopping.
/// Nothing went wrong and there is nothing for a person to look at, so those
/// lines, and no others, are left out meanwhile. This can go once a release
/// of acton-reactive no longer logs them.
#[must_use = "the lines are left out while this is kept"]
pub(crate) struct Stopping;

impl Stopping {
    pub(crate) fn begins() -> Self {
        STOPPING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self
    }

    fn is_under_way() -> bool {
        STOPPING.load(std::sync::atomic::Ordering::Relaxed) > 0
    }
}

impl Drop for Stopping {
    fn drop(&mut self) {
        STOPPING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether `line` is acton-reactive's own word to an actor that has stopped.
///
/// What acton-ai sends in an envelope is logged from another module, and
/// stays.
fn is_word_to_a_stopped_actor(line: &[u8]) -> bool {
    let line = without_colors(line);
    let line = String::from_utf8_lossy(&line);
    ["actor_handle", "broker"].into_iter().any(|by| {
        let logged = format!(" acton_reactive::common::{by}: Message delivery failed ");
        line.contains(&logged)
    }) && line.trim_end().ends_with("Recipient channel is closed")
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
        if Stopping::is_under_way() && is_word_to_a_stopped_actor(line) {
            return Ok(line.len());
        }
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

/// Where the log's lines about requests that failed go, of a command that
/// was not asked for a log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailedRequests {
    /// Where the rest of the log goes.
    WithTheRest,
    /// Not on the screen, where the command tells its person what they have
    /// to know, unless it asks for them with [`show_failed_requests`]. A log
    /// file and the system's journal have them.
    NotOnScreen,
    /// Nowhere, and neither do those about spending caps that come near.
    /// The command tells of both.
    Nowhere,
}

/// The last lines about failed requests that were kept from the screen.
static KEPT_BACK: std::sync::Mutex<VecDeque<Vec<u8>>> = std::sync::Mutex::new(VecDeque::new());

/// How many of them there can be. A chat can be open for days.
const KEPT_BACK_MAX: usize = 20;

/// Keeps a line of the log instead of writing it.
#[derive(Default)]
struct KeepBack;

impl std::io::Write for KeepBack {
    fn write(&mut self, line: &[u8]) -> std::io::Result<usize> {
        let mut kept = KEPT_BACK.lock().unwrap_or_else(PoisonError::into_inner);
        if kept.len() == KEPT_BACK_MAX {
            kept.pop_front();
        }
        kept.push_back(line.to_vec());
        Ok(line.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Forgets the log's lines about failed requests: their turn was answered.
pub(crate) fn forget_failed_requests() {
    let mut kept = KEPT_BACK.lock().unwrap_or_else(PoisonError::into_inner);
    kept.clear();
}

/// Writes the log's lines about failed requests after all, which hold what
/// the provider itself said. For a turn that failed because of them.
///
/// A request goes out several times before its turn fails. Of the lines that
/// say the same, only the last is written.
pub(crate) fn show_failed_requests() {
    let mut kept = KEPT_BACK.lock().unwrap_or_else(PoisonError::into_inner);
    let mut sink = LogSink;
    for line in without_repeats(kept.drain(..).collect()) {
        // As with every line of the log, one that can't be written is lost.
        let _ = std::io::Write::write_all(&mut sink, &line);
    }
}

/// `lines` without those that a later one says again.
fn without_repeats(lines: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    let said: Vec<_> = lines.iter().map(|line| what_it_says(line)).collect();
    let is_last = |at: usize| !said[at + 1..].contains(&said[at]);
    let last = lines.iter().enumerate().filter(|(at, _)| is_last(*at));
    last.map(|(_, line)| line.clone()).collect()
}

/// What a line of the log says of a failed request: the provider it is about
/// and why it failed. For a line that gives no reason, all of it but what is
/// another number each time.
fn what_it_says(line: &[u8]) -> (String, String) {
    const NUMBERS: [&str; 5] = [
        "correlation_id=",
        "attempt=",
        "attempts=",
        "queue_size=",
        "remaining_secs=",
    ];
    let line = plain(&String::from_utf8_lossy(line));
    let reason = [" error=", " reason=", " message="]
        .into_iter()
        .filter_map(|field| Some((line.find(field)?, field.len())))
        .min();
    let before = reason.map_or(&line[..], |(at, _)| &line[..at]);
    let mut words = before.split_whitespace();
    let provider = words.clone().find(|word| word.starts_with("provider="));
    let why = match reason {
        Some((at, field)) => line[at + field..].trim_end().to_string(),
        None => {
            // The time comes first.
            words.next();
            let same = words.filter(|word| !NUMBERS.iter().any(|it| word.starts_with(it)));
            same.collect::<Vec<_>>().join(" ")
        }
    };
    (provider.unwrap_or_default().to_string(), why)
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
///
/// `failed_requests` says where the log's lines about them go. All of this
/// holds only while nothing else was asked for with `RUST_LOG`.
pub fn init_tracing(verbosity: u8, quiet: bool, failed_requests: FailedRequests) {
    let asked = tracing_subscriber::EnvFilter::try_from_default_env().ok();
    let says_them_itself = asked.is_none()
        && !quiet
        && verbosity == 0
        && failed_requests == FailedRequests::NotOnScreen;
    let filter = match (quiet, verbosity) {
        (true, _) => "off".to_string(),
        (_, 0) if failed_requests == FailedRequests::Nowhere => format!(
            "warn,{}=off,{}=off",
            crate::accounting::BUDGET_EVENTS,
            crate::llm::PROVIDER_LOG
        ),
        (_, 0) => "warn".to_string(),
        (_, 1) => "acton_ai=info".to_string(),
        (_, 2) => "acton_ai=debug".to_string(),
        (_, _) => "acton_ai=trace".to_string(),
    };
    let env_filter = asked.unwrap_or_else(|| filter.into());

    let use_ansi = std::io::stderr().is_terminal() && OutputWriter::use_colors();

    // Asked for each line, since the log moves to a file once there is an
    // input box.
    let is_kept_back = move |metadata: &tracing::Metadata<'_>| {
        says_them_itself && metadata.target() == crate::llm::REQUEST_LOG && DIVERTED.get().is_none()
    };
    let stderr_layer = tracing_subscriber::fmt::layer()
        .with_writer(LogSink::default)
        .with_ansi(use_ansi)
        .with_filter(dynamic_filter_fn(move |line, _| !is_kept_back(line)));
    let kept_back = tracing_subscriber::fmt::layer()
        .with_writer(KeepBack::default)
        .with_ansi(use_ansi)
        .with_filter(dynamic_filter_fn(move |line, _| is_kept_back(line)));

    let journald_cfg = crate::logging::LoggingConfig::default();
    let journald = crate::logging::journald_layer(&journald_cfg);

    let result = tracing_subscriber::registry()
        .with(env_filter)
        .with(stderr_layer)
        .with(kept_back)
        .with(journald)
        .try_init();

    if result.is_ok() {
        crate::logging::mark_subscriber_installed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TO_A_STOPPED_ACTOR: &str = "2026-12-28T13:43:32.753802Z \x1b[31mERROR\x1b[0m \
        \x1b[2macton_reactive::common::actor_handle\x1b[0m\x1b[2m:\x1b[0m Message delivery failed \
        \x1b[3msender\x1b[0m\x1b[2m=\x1b[0mern:acton:reactive:component:supervisor_01 \
        \x1b[3merror\x1b[0m\x1b[2m=\x1b[0mRecipient channel is closed\n";

    #[test]
    fn of_log_lines_that_say_the_same_the_last_one_stays() {
        let line = |at: usize, rest: &str| {
            let head = format!("2026-12-29T07:21:4{at}Z \x1b[31mERROR\x1b[0m a::requests: ");
            format!("{head}{rest}\n").into_bytes()
        };
        let broke = |id: &str, by: &str| {
            format!("Stream error \x1b[3mprovider\x1b[0m\x1b[2m=\x1b[0m{by} correlation_id={id} error=it ended")
        };
        let again = |attempt: usize| {
            format!(
                "dispatching it again provider=a attempt={attempt} max_attempts=3 reason=it ended"
            )
        };
        let lines = vec![
            line(1, &broke("c1", "a")),
            line(2, &again(1)),
            line(3, &broke("c2", "a")),
            line(4, &again(2)),
            line(5, &broke("c3", "a")),
            line(
                6,
                "circuit is open correlation_id=c4 provider=b remaining_secs=29.5",
            ),
            line(
                7,
                "circuit is open correlation_id=c5 provider=b remaining_secs=28.1",
            ),
            line(8, &broke("c6", "b")),
        ];
        let kept = without_repeats(lines.clone());
        assert_eq!(kept, [&lines[4..5], &lines[6..]].concat());
    }

    /// Only the framework's own word is left out. What acton-ai sends in an
    /// envelope and what else goes wrong as actors stop is there to be seen.
    #[test]
    fn only_the_frameworks_word_to_a_stopped_actor_is_left_out() {
        let is_left_out = |line: &str| is_word_to_a_stopped_actor(line.as_bytes());
        assert!(is_left_out(TO_A_STOPPED_ACTOR));
        assert!(is_left_out(
            &TO_A_STOPPED_ACTOR.replace("actor_handle", "broker")
        ));
        for (this, that) in [
            ("common::actor_handle", "message::outbound_envelope"),
            ("acton_reactive", "acton_ai"),
            ("Message delivery failed", "Panic in a handler"),
            ("Recipient channel is closed", "Operation cancelled"),
        ] {
            let other = TO_A_STOPPED_ACTOR.replace(this, that);
            assert!(!is_left_out(&other), "{other}");
        }
    }
}
