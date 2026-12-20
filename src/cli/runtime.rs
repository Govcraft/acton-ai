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
use crate::config;
use crate::facade::ActonAI;
use crate::memory::persistence::{initialize_schema, open_database};
use crate::memory::PersistenceConfig;
use crate::tools::builtins::BuiltinTools;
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
    pub async fn new(
        config_path: Option<&PathBuf>,
        provider_override: Option<&str>,
        skill_paths: &[PathBuf],
    ) -> Result<Self, CliError> {
        let (config, _) = Self::load_config(config_path)?;
        Self::from_config(config, config_path, provider_override, skill_paths, None).await
    }

    /// Return the config and its directory so job files resolve relative to
    /// the same source, including when the config was discovered automatically.
    pub(super) fn load_config(
        config_path: Option<&PathBuf>,
    ) -> Result<(config::ActonAIConfig, PathBuf), CliError> {
        let resolved = config_path.cloned().or_else(|| {
            config::search_paths()
                .into_iter()
                .find(|path| path.exists())
        });
        let Some(path) = resolved else {
            tracing::info!("no config file found; using defaults");
            return Ok((config::ActonAIConfig::default(), PathBuf::new()));
        };
        let config = config::from_path(&path).map_err(|e| {
            CliError::configuration(format!(
                "failed to load config from {}: {e}",
                path.display()
            ))
        })?;
        tracing::info!(path = %path.display(), "loaded config");
        let config_dir = path.parent().map(PathBuf::from).unwrap_or_default();
        Ok((config, config_dir))
    }

    /// Launch with an optional list of the exact tool names a job requested.
    pub(super) async fn from_config(
        config: config::ActonAIConfig,
        config_path: Option<&PathBuf>,
        provider_override: Option<&str>,
        skill_paths: &[PathBuf],
        tools: Option<&[&str]>,
    ) -> Result<Self, CliError> {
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

        let mut builder = ActonAI::builder().app_name("acton-ai");

        // Stage CLI-supplied skill paths before apply_config so they appear
        // first in the resulting list; config-supplied paths append.
        if !skill_paths.is_empty() {
            builder = builder.with_skill_paths(skill_paths);
        }

        builder = builder.apply_config(config)?;

        if let Some(provider) = provider_override {
            builder = builder.default_provider(provider);
        }

        builder = if let Some(names) = tools {
            let mut builtins = BuiltinTools::available();
            builtins.retain(|name| names.contains(name));
            if builtins.is_empty() {
                builder
            } else {
                builder.with_builtin_tools(&builtins)
            }
        } else {
            builder.with_builtins()
        };

        // Unconditional, and not something the config file can switch off: the
        // alternative to draining on SIGTERM is dying mid-turn, and a turn that
        // has already run a tool has already changed the world. Nothing here
        // needs a socket — the gate is in-process state.
        builder = builder.drain_on_sigterm();

        let ai = builder.launch().await?;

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

        let db_path = resolve_db_path(config_path);
        tracing::info!(
            default_provider = %ai.default_provider_name(),
            provider_count = ai.provider_count(),
            max_tool_rounds = ai.default_max_tool_rounds(),
            skills_loaded = ai.skills().map(|r| r.len()).unwrap_or(0),
            context_max_tokens = ai.context_window().map(|c| c.config().max_tokens).unwrap_or(0),
            context_estimator = ai.context_window().map(|c| c.estimator_name()).unwrap_or("disabled"),
            db_path = %db_path,
            "runtime launched",
        );

        Ok(Self { ai, db_path })
    }

    /// Opens a database connection and ensures the schema is initialized.
    ///
    /// Each call opens a fresh connection — callers should hold the
    /// connection for the duration of their transaction, then drop it.
    pub async fn connection(&self) -> Result<Connection, CliError> {
        let config = PersistenceConfig::new(&self.db_path);
        let db = open_database(&config).await?;
        let conn = db
            .connect()
            .map_err(|e| CliError::configuration(format!("failed to connect to database: {e}")))?;
        initialize_schema(&conn).await?;
        Ok(conn)
    }

    /// Gracefully shut down the runtime.
    pub async fn shutdown(self) -> Result<(), CliError> {
        self.ai.shutdown().await?;
        Ok(())
    }
}

/// Resolve the database path from config or XDG data directory.
pub(crate) fn resolve_db_path(config_path: Option<&PathBuf>) -> String {
    // If a config path is given, put the DB next to it
    if let Some(path) = config_path {
        if let Some(parent) = path.parent() {
            return parent.join("acton-ai.db").to_string_lossy().to_string();
        }
    }

    // Use XDG data directory
    if let Some(data_dir) = dirs::data_dir() {
        let acton_dir = data_dir.join("acton-ai");
        // Ensure directory exists
        let _ = std::fs::create_dir_all(&acton_dir);
        return acton_dir.join("acton-ai.db").to_string_lossy().to_string();
    }

    // Fallback
    "acton-ai.db".to_string()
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
        .with_writer(std::io::stderr)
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
