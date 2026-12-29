//! Configuration management for acton-ai.
//!
//! This module provides types and functions for loading and managing
//! acton-ai configuration, including support for multiple named LLM providers
//! and sandbox settings.
//!
//! # Configuration File Format
//!
//! Configuration is stored in TOML format. The search order is:
//! 1. `./acton-ai.toml` (project-local)
//! 2. `~/.config/acton-ai/config.toml` (XDG config)
//!
//! # Example Configuration
//!
//! ```toml
//! default_provider = "ollama"
//!
//! # Define multiple providers by name
//! [providers.claude]
//! type = "anthropic"
//! model = "claude-sonnet-4-20250514"
//! api_key_env = "ANTHROPIC_API_KEY"
//!
//! [providers.ollama]
//! type = "ollama"
//! model = "qwen2.5:7b"
//! base_url = "http://localhost:11434"
//! timeout_secs = 300
//!
//! # Optional. Ollama and OpenAI-compatible providers have no client-side cap by default.
//! # [providers.ollama.rate_limit]
//! # requests_per_minute = 100
//! # tokens_per_minute = 0
//!
//! [providers.fast]
//! type = "openai"
//! model = "gpt-4o-mini"
//! api_key_env = "OPENAI_API_KEY"
//!
//! # Sandbox configuration (optional). Tool calls that write run in a
//! # re-exec'd child of this binary, hardened with landlock and seccomp
//! # where the kernel offers them.
//! [sandbox]
//! hardening = "best-effort"   # "off" | "best-effort" | "enforce"
//! # Replaces the default list; name every variable the child still needs.
//! env_allowlist = ["PATH", "LANG", "LC_ALL", "HOME", "TMPDIR", "UV_CACHE_DIR"]
//!
//! [sandbox.limits]
//! max_execution_ms = 30000
//! max_memory_mb = 64
//!
//! # Directories the hardened child may reach beyond the system paths,
//! # `$TMPDIR` and the session root. User-installed toolchains live here:
//! # without an entry, a binary the shell finds on PATH is refused by the
//! # kernel as a bare "Permission denied".
//! [sandbox.paths]
//! read_exec = ["~/.local/bin", "~/.local/share/uv"]
//! read_write = ["~/.cache/uv"]
//!
//! # External MCP servers. Use `command` (stdio) or `url` (streamable HTTP),
//! # never both. Their tools reach the LLM as `mcp__{server}__{tool}`.
//! [mcp_servers.filesystem]
//! command = "npx"
//! args = ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
//!
//! [mcp_servers.linear]
//! url = "https://mcp.linear.app/mcp"
//! auth_token_env = "LINEAR_MCP_TOKEN"
//! ```
//!
//! # Usage
//!
//! ```rust,ignore
//! use acton_ai::config;
//!
//! // Load from default search paths
//! let config = config::load()?;
//!
//! // Load from a specific path
//! let config = config::from_path(Path::new("/etc/acton-ai/config.toml"))?;
//!
//! // Parse from a string
//! let config = config::from_str(toml_content)?;
//! ```

pub(crate) mod config_file;
pub mod conversation;
pub(crate) mod effort_proposal;
mod file;
pub(crate) mod keeper;
pub(crate) mod list;
mod loosening;
pub(crate) mod loosening_words;
pub(crate) mod models;
pub(crate) mod project_config;
pub(crate) mod records;
mod reload;
/// Where the `acton-ai` command keeps its chats: `[persistence] db_path`
/// where it is set, otherwise beside a configuration file chosen by name,
/// otherwise in the person's data folder.
///
/// Makes nothing. `config` has its paths resolved already, as a loaded
/// configuration does.
#[must_use]
pub fn session_database(config: &ActonAIConfig, named_file: Option<&std::path::Path>) -> String {
    const FILE_NAME: &str = "acton-ai.db";

    let set = config.persistence.as_ref().and_then(|p| p.db_path.as_ref());
    if let Some(path) = set {
        return path.clone();
    }
    let folder = named_file
        .and_then(std::path::Path::parent)
        .map(std::path::Path::to_path_buf)
        .or_else(|| dirs::data_dir().map(|data| data.join("acton-ai")))
        .unwrap_or_default();
    folder.join(FILE_NAME).to_string_lossy().into_owned()
}

#[cfg(test)]
mod project_config_probe;
pub(crate) mod redact;
pub(crate) mod scrub;
pub mod tool;
mod types;
mod written;

// Re-export file loading functions
pub use file::{from_path, from_str, load, search_paths, xdg_config_dir};

pub use list::{
    CompareWithFile, FileDifferences, ListSettings, NextValue, SettingChoice, SettingEntry,
    SettingGroup, SettingKind, SettingProvider, SettingSource, SettingWhen, SettingsList,
};

pub use reload::{ConfigFileInvalid, ConfigReloaded, HeldInFile};
pub(crate) use reload::{Stamp, LOOK_EVERY};

pub use keeper::{
    Caller, ChangeSettings, ConfigChanged, ConfirmChange, EndForThisRun, KeepSetting, ReadSettings,
    Setting, SettingChange, Settings, SettingsOutcome, WithdrawChange,
};

pub use models::{model_name, ModelFileConfig};
pub use written::written_key;

// Re-export types
pub use types::{
    parse_truncation_strategy, ActonAIConfig, ActonAIDefaults, ApprovalMode, AuditFileConfig,
    BudgetFileConfig, CheckpointFileConfig, CircuitBreakerFileConfig, CliFileConfig,
    ContextFileConfig, IntrospectionFileConfig, JobConfig, McpServerConfig, NamedProviderConfig,
    PersistenceFileConfig, PricingFileConfig, RateLimitFileConfig, SandboxFileConfig,
    SandboxLimitsConfig, SandboxPathsConfig, SkillsFileConfig, TelemetryFileConfig,
    ToolPolicyFileConfig, WebSearchFileConfig, DEFAULT_MCP_TOOL_TIMEOUT_SECS,
};
